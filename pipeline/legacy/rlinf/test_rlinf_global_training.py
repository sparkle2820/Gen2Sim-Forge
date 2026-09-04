from __future__ import annotations

import math
import pickle

import pytest
import torch

from rlinf_global_training import (
    BenchmarkAdapter,
    CheckpointContract,
    ParameterRoleManifest,
    RLinfGlobalTraining,
    TaskDescriptor,
    TrainingContractError,
    TrainingSpec,
    compute_taskwise_gae,
    resolve_wrapped_parameter_role,
    task_balanced_mean,
)


class _Adapter(BenchmarkAdapter):
    adapter_id = "fake-mjwarp-v1"

    def discover_tasks(self):
        # Deliberately unsorted: plan identity must not depend on discovery order.
        return [
            TaskDescriptor("fake", "task-c", "gamma"),
            TaskDescriptor("fake", "task-a", "alpha"),
            TaskDescriptor("fake", "task-b", "beta"),
        ]

    def compile_task(self, task):
        return {"locator": task.task_key, "language": task.language}


def test_prepare_defaults_to_all_registered_and_balances_worlds():
    trainer = RLinfGlobalTraining({"fake": _Adapter()})
    plan = trainer.prepare(TrainingSpec(benchmarks=("fake",), total_envs=12))

    assert [t.descriptor.task_key for t in plan.tasks] == [
        "task-a", "task-b", "task-c"
    ]
    assert [t.slot for t in plan.tasks] == [0, 1, 2]
    assert [t.num_envs for t in plan.tasks] == [4, 4, 4]
    assert len(plan.registry_sha256) == 64
    assert plan.plan_sha256 == trainer.prepare(
        TrainingSpec(benchmarks=("fake",), total_envs=12)
    ).plan_sha256


def test_prepare_refuses_an_unbalanced_global_batch():
    with pytest.raises(TrainingContractError, match="E_TASK_BALANCE"):
        RLinfGlobalTraining({"fake": _Adapter()}).prepare(
            TrainingSpec(benchmarks=("fake",), total_envs=10)
        )


def test_global_physics_solver_is_part_of_plan_identity_not_registry_identity():
    trainer = RLinfGlobalTraining({"fake": _Adapter()})
    benchmark = trainer.prepare(
        TrainingSpec(
            benchmarks=("fake",), total_envs=12, physics_solver="benchmark"
        )
    )
    cg = trainer.prepare(
        TrainingSpec(benchmarks=("fake",), total_envs=12, physics_solver="cg")
    )
    assert benchmark.registry_sha256 == cg.registry_sha256
    assert benchmark.plan_sha256 != cg.plan_sha256

    with pytest.raises(TrainingContractError, match="E_PHYSICS_SOLVER"):
        trainer.prepare(
            TrainingSpec(
                benchmarks=("fake",),
                total_envs=12,
                physics_solver="basket-special",
            )
        )


def test_scoped_checkpoint_cannot_silently_seed_a_global_plan():
    trainer = RLinfGlobalTraining({"fake": _Adapter()})
    spec = TrainingSpec(
        benchmarks=("fake",),
        total_envs=12,
        checkpoint=CheckpointContract(
            scope="selected_tasks",
            task_keys=("fake/task-a",),
            unknown_task_behavior="reject",
        ),
    )
    with pytest.raises(TrainingContractError, match="E_CHECKPOINT_SCOPE"):
        trainer.prepare(spec)


def test_taskwise_gae_masks_invalid_nan_and_normalizes_per_task():
    rewards = torch.tensor([
        [1.0, 2.0, 100.0, 200.0],
        [0.5, 1.0, float("nan"), float("nan")],
    ])
    values = torch.zeros(3, 4)
    dones = torch.zeros(3, 4, dtype=torch.bool)
    valid = torch.tensor([
        [True, True, True, True],
        [True, True, False, False],
    ])
    slots = torch.tensor([0, 0, 1, 1])

    advantages, returns = compute_taskwise_gae(
        rewards, values, dones, valid, slots,
        gamma=0.9, gae_lambda=0.95, normalize_advantages=True,
    )
    assert torch.isfinite(advantages).all()
    assert torch.isfinite(returns).all()
    assert torch.equal(advantages[1, 2:], torch.zeros(2))
    for slot in (0, 1):
        mask = valid & (slots.unsqueeze(0) == slot)
        assert abs(float(advantages[mask].mean())) < 1e-6


def test_taskwise_gae_refuses_nonfinite_valid_reward():
    rewards = torch.tensor([[float("nan")]])
    values = torch.zeros(2, 1)
    dones = torch.zeros(2, 1, dtype=torch.bool)
    valid = torch.ones(1, 1, dtype=torch.bool)
    with pytest.raises(TrainingContractError, match="E_NONFINITE_REWARD"):
        compute_taskwise_gae(rewards, values, dones, valid, torch.tensor([0]))


def test_taskwise_gae_refuses_poisoned_required_bootstrap():
    rewards = torch.zeros(1, 1)
    values = torch.tensor([[0.0], [float("nan")]])
    dones = torch.zeros(2, 1, dtype=torch.bool)
    valid = torch.ones(1, 1, dtype=torch.bool)
    with pytest.raises(TrainingContractError, match="E_NONFINITE_BOOTSTRAP"):
        compute_taskwise_gae(rewards, values, dones, valid, torch.tensor([0]))


def test_single_valid_sample_normalizes_to_zero_not_nan():
    advantages, _ = compute_taskwise_gae(
        torch.tensor([[1.0]]),
        torch.zeros(2, 1),
        torch.tensor([[False], [True]]),
        torch.ones(1, 1, dtype=torch.bool),
        torch.tensor([7]),
    )
    assert advantages.item() == 0.0
    assert math.isfinite(advantages.item())


def test_task_balanced_mean_does_not_let_large_task_dominate():
    losses = torch.tensor([1.0, 1.0, 1.0, 1.0, 9.0])
    valid = torch.ones(5, dtype=torch.bool)
    slots = torch.tensor([0, 0, 0, 0, 1])
    assert task_balanced_mean(losses, valid, slots).item() == pytest.approx(5.0)


def test_parameter_roles_require_disjoint_complete_coverage():
    manifest = ParameterRoleManifest(
        actor=("actor.weight",), critic=("critic.weight",)
    )
    manifest.validate(("actor.weight", "critic.weight"))

    with pytest.raises(TrainingContractError, match="E_PARAMETER_ROLE_COVERAGE"):
        manifest.validate(("actor.weight", "critic.weight", "renamed.weight"))
    with pytest.raises(TrainingContractError, match="E_PARAMETER_ROLE_OVERLAP"):
        ParameterRoleManifest(
            actor=("shared.weight",), critic=("shared.weight",)
        ).validate(("shared.weight",))


def test_wrapped_parameter_role_resolution_is_explicit_and_fail_closed():
    roles = {
        "actor": ("actor.residual.weight",),
        "critic": ("actor.renamed_critic.weight",),
    }
    assert resolve_wrapped_parameter_role(
        "_fsdp_wrapped_module.actor.renamed_critic.weight", roles
    ) == "critic"
    with pytest.raises(TrainingContractError, match="E_PARAMETER_ROLE_RESOLUTION"):
        resolve_wrapped_parameter_role("actor.new_unclassified.weight", roles)


def test_contract_error_survives_ray_style_pickle_round_trip():
    error = TrainingContractError("E_TRANSPORT", "metadata was dropped")
    restored = pickle.loads(pickle.dumps(error))
    assert restored.code == "E_TRANSPORT"
    assert str(restored) == "E_TRANSPORT: metadata was dropped"
