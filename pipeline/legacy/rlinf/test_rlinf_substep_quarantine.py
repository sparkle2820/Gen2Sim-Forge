from __future__ import annotations

import torch
import mujoco
import pytest
from types import SimpleNamespace

from mjwarp_libero_env import MJWarpLiberoEnv, apply_solver_override


class _FakeTaskWorlds:
    def __init__(self, task_id: int, result: tuple[int, ...]):
        self.task_id = task_id
        self.result = result
        self.received = None

    def step(self, actions):
        self.received = actions.copy()
        return self.result


def _bare_env(*results: tuple[int, ...]) -> MJWarpLiberoEnv:
    env = MJWarpLiberoEnv.__new__(MJWarpLiberoEnv)
    env.slices = [slice(2 * i, 2 * i + 2) for i in range(len(results))]
    env.subs = [_FakeTaskWorlds(i + 10, result) for i, result in enumerate(results)]
    env._nonfinite_guard = True
    env._osc_substep_aborts = 0
    env._osc_quarantined_worlds = 0
    env._osc_quarantine_reported = 0
    return env


def test_mid_substep_failure_maps_local_world_and_quarantines_shared_block(capsys):
    env = _bare_env((1,), ())
    actions = torch.arange(28, dtype=torch.float32).reshape(4, 7)

    physical_bad, incomplete = env._step_task_blocks(actions)

    assert physical_bad == {1}
    assert incomplete == {0, 1}
    assert env._osc_substep_aborts == 1
    assert env._osc_quarantined_worlds == 2
    assert env.subs[0].received.tolist() == actions[:2].tolist()
    assert "physical_bad=[1]" in capsys.readouterr().out


def test_healthy_blocks_do_not_increment_abort_or_quarantine_counters(capsys):
    env = _bare_env((), ())

    physical_bad, incomplete = env._step_task_blocks(torch.zeros(4, 7))

    assert physical_bad == set()
    assert incomplete == set()
    assert env._osc_substep_aborts == 0
    assert env._osc_quarantined_worlds == 0
    assert capsys.readouterr().out == ""


def test_nonfinite_rate_denominator_is_world_control_steps(capsys):
    env = MJWarpLiberoEnv.__new__(MJWarpLiberoEnv)
    env.num_envs = 10
    env._nonfinite_guard = True
    env._nonfinite_detect_only = False
    env._nonfinite_hits = 2
    env._nonfinite_onsets = 1
    env._nonfinite_worlds = {3, 7}
    env._control_steps = 100
    env._nonfinite_obs_only = 0
    env._osc_substep_aborts = 1
    env._osc_quarantined_worlds = 1

    env._emit_nonfinite_summary("test")

    out = capsys.readouterr().out
    assert "world_control_steps=1000" in out
    assert "hits_per_1k_world_steps=2.0000" in out
    assert "onsets_per_1k_world_steps=1.0000" in out


def test_solver_override_is_global_explicit_and_refuses_unknown_modes():
    model = SimpleNamespace(opt=SimpleNamespace(solver=mujoco.mjtSolver.mjSOL_NEWTON))
    original, effective = apply_solver_override(model, "benchmark")
    assert original == effective == int(mujoco.mjtSolver.mjSOL_NEWTON)

    original, effective = apply_solver_override(model, "cg")
    assert original == int(mujoco.mjtSolver.mjSOL_NEWTON)
    assert effective == int(mujoco.mjtSolver.mjSOL_CG)
    assert int(model.opt.solver) == int(mujoco.mjtSolver.mjSOL_CG)

    with pytest.raises(ValueError, match="physics_solver"):
        apply_solver_override(model, "basket-special")
