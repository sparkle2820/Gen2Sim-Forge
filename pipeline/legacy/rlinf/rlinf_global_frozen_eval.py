#!/usr/bin/env python3
"""Actor-free, checkpoint-audited frozen evaluation for the global RLinf lane.

This is intentionally a separate entry point.  RLinf's current
``EmbodiedRunner.run`` has no ``only_eval`` branch, so toggling that config key
on the training entry does not produce a valid frozen evaluation.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from pathlib import Path

import hydra
import torch
from omegaconf import OmegaConf, open_dict


for _path in ("/root/openvla-oft/scripts", "/root/TurboVLA"):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import mjwarp_libero_env as mjwarp_env  # noqa: E402
import rlinf_turbovla_policy as turbovla_policy  # noqa: E402

turbovla_policy.register_with_rlinf("turbovla", force=True)
mjwarp_env.register_with_rlinf("libero")

from rlinf.config import validate_cfg  # noqa: E402
from rlinf.scheduler import Channel, Cluster  # noqa: E402
from rlinf.utils.placement import HybridComponentPlacement  # noqa: E402
from rlinf.workers.env.env_worker import EnvWorker  # noqa: E402
from rlinf.workers.rollout.hf.huggingface_worker import (  # noqa: E402
    MultiStepRolloutWorker,
)


PLAN_SHA = "37d884b536d6f3ecdea26d660ec0fc936d49270c9c69260253fe494fcdc26061"
TASK_IDS = (2, 3, 9, 8, 7, 0, 1, 4, 6, 5)
EVAL_SEED = 20260824
TOTAL_ENVS = 40
EVAL_EPOCHS = 5
EPISODES_PER_TASK = 20


def _tensor_fingerprint(tensor: torch.Tensor) -> str:
    value = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode())
    digest.update(str(tuple(value.shape)).encode())
    digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def _load_state_dict(path: str) -> dict[str, torch.Tensor]:
    kwargs = {"map_location": "cpu"}
    try:
        state = torch.load(path, weights_only=True, mmap=True, **kwargs)
    except TypeError:
        state = torch.load(path, **kwargs)
    if not isinstance(state, dict):
        raise TypeError(f"checkpoint must contain a state dict, got {type(state)!r}")
    return state


def _choose_audit_fingerprints(path: str) -> dict[str, str]:
    state = _load_state_dict(path)
    candidates = sorted(
        key
        for key, value in state.items()
        if isinstance(value, torch.Tensor)
        and any(
            token in key
            for token in ("residual_net", "log_std", "critic_1", "critic_2")
        )
    )
    if not candidates:
        raise ValueError(
            "checkpoint has no residual actor/critic tensors; refusing possible "
            "base-checkpoint fallback"
        )
    picks = sorted({candidates[0], candidates[len(candidates) // 2], candidates[-1]})
    return {key: _tensor_fingerprint(state[key]) for key in picks}


class AuditedRolloutWorker(MultiStepRolloutWorker):
    """Verify loaded in-memory weights against an independently read file."""

    def init_worker(self):
        result = super().init_worker()
        expected = json.loads(os.environ["RLINF_EVAL_EXPECTED_FINGERPRINT"])
        actual_state = self.hf_model.state_dict()
        actual = {}
        for key, wanted in expected.items():
            if key not in actual_state:
                raise RuntimeError(f"E_EVAL_LOAD_KEY_MISSING: {key}")
            got = _tensor_fingerprint(actual_state[key])
            if got != wanted:
                raise RuntimeError(
                    f"E_EVAL_LOAD_FINGERPRINT: {key} got={got} expected={wanted}"
                )
            actual[key] = got
        print(
            "[frozen-eval-load] verified checkpoint tensors="
            + json.dumps(actual, sort_keys=True),
            flush=True,
        )
        return result


def _file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _wilson(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total <= 0:
        raise ValueError("Wilson interval requires a positive denominator")
    p = successes / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    margin = z * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total)) / denom
    return center - margin, center + margin


def _as_flat_tensor(value) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.detach().reshape(-1).cpu()
    if isinstance(value, (list, tuple)):
        return torch.cat([_as_flat_tensor(part) for part in value])
    return torch.as_tensor(value).reshape(-1).cpu()


def _per_task_results(env_results: list[dict]) -> dict[int, dict[str, object]]:
    output = {
        task_id: {"successes": 0, "episodes": 0, "returns": []}
        for task_id in TASK_IDS
    }
    for rank, result in enumerate(env_results):
        if result is None:
            continue
        if "success_once" not in result or "return" not in result:
            raise KeyError(
                f"rank {rank} lacks raw success_once/return: {sorted(result)}"
            )
        success = _as_flat_tensor(result["success_once"]).to(torch.bool)
        returns = _as_flat_tensor(result["return"]).to(torch.float64)
        if success.numel() != returns.numel():
            raise ValueError(
                f"rank {rank} success/return lengths differ: "
                f"{success.numel()} vs {returns.numel()}"
            )
        if success.numel() % EVAL_EPOCHS:
            raise ValueError(
                f"rank {rank} produced {success.numel()} rows, not divisible by "
                f"eval epochs {EVAL_EPOCHS}"
            )
        local_envs = success.numel() // EVAL_EPOCHS
        if local_envs % len(TASK_IDS):
            raise ValueError(
                f"rank {rank} local_envs={local_envs} does not divide across "
                f"{len(TASK_IDS)} tasks"
            )
        per_task = local_envs // len(TASK_IDS)
        success = success.reshape(EVAL_EPOCHS, local_envs)
        returns = returns.reshape(EVAL_EPOCHS, local_envs)
        for task_index, task_id in enumerate(TASK_IDS):
            sl = slice(task_index * per_task, (task_index + 1) * per_task)
            task_success = success[:, sl].reshape(-1)
            task_returns = returns[:, sl].reshape(-1)
            output[task_id]["successes"] += int(task_success.sum().item())
            output[task_id]["episodes"] += int(task_success.numel())
            output[task_id]["returns"].extend(float(x) for x in task_returns.tolist())

    for task_id, row in output.items():
        episodes = int(row["episodes"])
        successes = int(row["successes"])
        if episodes != EPISODES_PER_TASK:
            raise ValueError(
                f"task {task_id}: got denominator {episodes}, expected "
                f"{EPISODES_PER_TASK}; refusing incomplete evaluation"
            )
        low, high = _wilson(successes, episodes)
        returns = row.pop("returns")
        row.update(
            {
                "success_rate": successes / episodes,
                "wilson95": [low, high],
                "return_mean": sum(returns) / len(returns),
            }
        )
    return output


@hydra.main(
    version_base="1.1",
    config_path="/root/rlinf_run/config",
    config_name="turbovla_ppo_global",
)
def main(cfg) -> None:
    checkpoint = os.environ["RLINF_FROZEN_CKPT"]
    expected_checkpoint = os.environ.get("RLINF_EVAL_EXPECTED_CKPT", checkpoint)
    output_path = os.environ.get(
        "RLINF_EVAL_OUTPUT", "/root/rlinf_run/global_step_40_frozen_eval.json"
    )
    smoke_only = os.environ.get("RLINF_EVAL_SMOKE_ONLY", "0") == "1"
    do_sample = os.environ.get("RLINF_EVAL_DO_SAMPLE", "0") == "1"
    plan_path = os.environ.get(
        "RLINF_EVAL_PLAN", "/root/rlinf_run/global_online_cg40_20260824_040200.plan.json"
    )

    plan = json.loads(Path(plan_path).read_text())
    if plan.get("plan_sha256") != PLAN_SHA:
        raise RuntimeError(
            f"E_EVAL_PLAN_SHA: got={plan.get('plan_sha256')} expected={PLAN_SHA}"
        )
    plan_task_ids = tuple(
        int(task["runtime"]["task_locator"]["value"]) for task in plan["tasks"]
    )
    if plan_task_ids != TASK_IDS:
        raise RuntimeError(f"E_EVAL_TASK_ORDER: {plan_task_ids} != {TASK_IDS}")
    if plan["training_spec"].get("physics_solver") != "cg":
        raise RuntimeError("E_EVAL_SOLVER: training plan is not CG")

    expected_fingerprints = _choose_audit_fingerprints(expected_checkpoint)
    os.environ["RLINF_EVAL_EXPECTED_FINGERPRINT"] = json.dumps(
        expected_fingerprints, sort_keys=True
    )

    with open_dict(cfg):
        # Copy the complete model contract.  The training config's rollout.model
        # only contains model_path/precision and is intentionally insufficient
        # for RLinf's only_eval validation path.
        cfg.rollout.model = OmegaConf.create(
            OmegaConf.to_container(cfg.actor.model, resolve=True)
        )
        cfg.runner.only_eval = True
        cfg.runner.ckpt_path = checkpoint
        cfg.runner.resume_dir = None
        cfg.runner.val_check_interval = -1
        cfg.actor.seed = EVAL_SEED
        # A frozen capability evaluation uses the policy mean.  Sampling is
        # reserved for data collection during PPO: carrying training's
        # do_sample=True into evaluation injects Gaussian motion noise and
        # Bernoulli gripper flips for all 528 control steps.
        cfg.rollout.sampling_params.do_sample = do_sample
        cfg.env.eval.total_num_envs = TOTAL_ENVS
        cfg.env.eval.rollout_epoch = EVAL_EPOCHS
        cfg.env.eval.auto_reset = False
        cfg.env.eval.ignore_terminations = False
        cfg.env.eval.seed = EVAL_SEED
        cfg.env.eval.is_eval = True
        cfg.env.eval.physics_solver = "cg"
        cfg.env.eval.task_ids = list(TASK_IDS)
        cfg.env.eval.training_task_slots = list(range(len(TASK_IDS)))

    cfg = validate_cfg(cfg)
    cluster = Cluster(
        cluster_cfg=cfg.cluster,
        distributed_log_dir=cfg.runner.per_worker_log_path,
    )
    placement = HybridComponentPlacement(cfg, cluster)
    rollout_group = AuditedRolloutWorker.create_group(cfg).launch(
        cluster,
        name=cfg.rollout.group_name,
        placement_strategy=placement.get_strategy("rollout"),
    )
    rollout_group.init_worker().wait()
    if smoke_only:
        print(
            "FROZEN_EVAL_LOAD_SMOKE=PASS "
            f"checkpoint={checkpoint} expected={expected_checkpoint}",
            flush=True,
        )
        return

    env_group = EnvWorker.create_group(cfg).launch(
        cluster,
        name=cfg.env.group_name,
        placement_strategy=placement.get_strategy("env"),
    )
    env_group.init_worker().wait()
    env_channel = Channel.create("FrozenEvalEnv")
    rollout_channel = Channel.create("FrozenEvalRollout")
    env_handle = env_group.evaluate(
        input_channel=env_channel,
        rollout_channel=rollout_channel,
    )
    rollout_handle = rollout_group.evaluate(
        input_channel=rollout_channel,
        output_channel=env_channel,
    )
    env_results = [row for row in env_handle.wait() if row is not None]
    rollout_handle.wait()
    per_task = _per_task_results(env_results)
    successes = sum(int(row["successes"]) for row in per_task.values())
    episodes = sum(int(row["episodes"]) for row in per_task.values())
    low, high = _wilson(successes, episodes)
    payload = {
        "schema_version": 1,
        "plan_sha256": PLAN_SHA,
        "checkpoint": checkpoint,
        "checkpoint_sha256": _file_sha256(checkpoint),
        "load_expected_checkpoint": expected_checkpoint,
        "load_fingerprints": expected_fingerprints,
        "physics_solver": "cg",
        "seed": EVAL_SEED,
        "total_envs": TOTAL_ENVS,
        "eval_epochs": EVAL_EPOCHS,
        "do_sample": do_sample,
        "successes": successes,
        "episodes": episodes,
        "success_rate": successes / episodes,
        "wilson95": [low, high],
        "task_order": list(TASK_IDS),
        "per_task": {str(key): value for key, value in per_task.items()},
    }
    Path(output_path).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print("FROZEN_EVAL_RESULT=" + json.dumps(payload, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
