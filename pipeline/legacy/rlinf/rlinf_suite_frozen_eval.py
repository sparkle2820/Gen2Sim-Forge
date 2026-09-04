#!/usr/bin/env python3
"""Per-suite frozen evaluation for the four-suite MJWarp pipeline table.

Why this exists next to ``rlinf_global_frozen_eval.py`` rather than replacing it:

1. **40 tasks do not fit on one rank.**  Measured 2026-08-25 on a 24 GiB 3090:
   constructing 40 task models costs only 1.53 GiB, but the first ``reset()``
   builds one MJWarp render context per distinct model at ~0.87 GiB each, and
   40 of them raise ``Warp CUDA error 2: out of memory`` inside
   ``create_render_context``.  Measured points: 8 tasks -> 7.18 GiB,
   20 tasks -> 17.26 GiB, 40 tasks -> OOM.  So the four-suite table is produced
   as four 10-task runs, which is exactly the footprint (~12.6 GiB/rank) that
   the libero_10 evaluation has already run to completion twice.

2. **Task ids collide across suites.**  ``libero_spatial/3`` and ``libero_10/3``
   are different tasks with the same integer locator.  The libero_10 driver keys
   per-task results by that bare integer; doing so across four suites would
   silently sum four different tasks into one row.  Results here are keyed by
   ``suite/task_id``.

3. **The base arm has no residual tensors to fingerprint.**  The libero_10
   driver refuses any checkpoint lacking ``residual_net``/``critic`` tensors,
   which is right for auditing an RL checkpoint but makes the frozen-pipeline
   arm unrunnable.  The pipeline number the four-suite table needs is TurboVLA
   with *no* residual contribution, so the base arm audits that instead: the
   residual output layer must be exactly zero, which combined with
   ``do_sample=0`` makes the emitted action equal the frozen reference action
   (`test_zero_residual_reproduces_the_reference_action`).

Arms are selected by ``RLINF_EVAL_ARM``:

``base``
    ``runner.ckpt_path=None``.  The trunk comes from ``actor.model.ckpt_path``
    and the residual stays at its zero-initialised output layer.  This is the
    MJWarp pipeline's own capability number.
``residual``
    ``runner.ckpt_path`` is an RLinf checkpoint whose residual/critic tensors
    are fingerprinted against an independently read file, as before.

The suite comes from ``RLINF_EVAL_SUITE`` and the plan is compiled from it, so
no task ids and no plan SHA are hardcoded in this file.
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


for _path in ("/root/rlinf_run", "/root/openvla-oft/scripts", "/root/TurboVLA"):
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

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
EVAL_SEED = 20260824
TOTAL_ENVS = 40
EVAL_EPOCHS = 5
EPISODES_PER_TASK = 20
TASKS_PER_SUITE = 10


# --------------------------------------------------------------------------
# result assembly (pure; unit-tested in test_rlinf_suite_frozen_eval.py)
# --------------------------------------------------------------------------
def _wilson(successes: int, total: int, z: float = 1.959963984540054):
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


def per_task_results(
    env_results: list, task_keys: tuple, *,
    eval_epochs: int = EVAL_EPOCHS, episodes_per_task: int = EPISODES_PER_TASK,
) -> dict:
    """Attribute episodes to tasks by the slot each episode carries.

    ⚠ This must NOT be done by slicing contiguous blocks.  `EnvWorker`
    emits episode metrics through a boolean mask
    (`infos["episode"][key][newly_done]`), which keeps only the worlds that
    finished in that chunk and compacts them; the per-chunk pieces are then
    concatenated in COMPLETION order.  A successful episode terminates early and
    a failing one runs to the step limit, so every success lands before every
    failure.  Slicing that array by position yields a monotonically decreasing
    "per-task success rate" that is an artefact of sorting.

    Measured 2026-08-26 on libero_10 (20 worlds, one rank): the env's own
    per-world vector was ``[1,1,1,0,1,1,0,0,0,1,0,0,1,1,1,0,1,1,1,1]`` while the
    driver received ``[1,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0]`` -- identical
    count (13), sorted order.  Totals were always right, which is why the defect
    survived; every per-task number ever reported from this path was not.

    `training_task_slot` is masked alongside the score, so it survives the
    compaction and identifies the owner of each episode regardless of order.
    A missing slot is refused rather than guessed: falling back to position is
    precisely the bug.
    """
    if len(set(task_keys)) != len(task_keys):
        raise ValueError(f"task keys must be unique, got {task_keys}")
    output = {key: {"successes": 0, "episodes": 0, "returns": []} for key in task_keys}
    slot_to_key = {index: key for index, key in enumerate(task_keys)}

    for rank, result in enumerate(env_results):
        if result is None:
            continue
        missing = [k for k in ("success_once", "return", "training_task_slot")
                   if k not in result]
        if missing:
            raise KeyError(
                f"rank {rank} lacks {missing}: {sorted(result)}. "
                f"`training_task_slot` is emitted by `_episode_info`; without it "
                f"episodes cannot be attributed to tasks, and position is NOT a "
                f"valid substitute (the array arrives in completion order)."
            )
        success = _as_flat_tensor(result["success_once"]).to(torch.bool)
        returns = _as_flat_tensor(result["return"]).to(torch.float64)
        slots = _as_flat_tensor(result["training_task_slot"]).to(torch.long)
        if not (success.numel() == returns.numel() == slots.numel()):
            raise ValueError(
                f"rank {rank} length mismatch: success={success.numel()} "
                f"return={returns.numel()} slot={slots.numel()}"
            )
        for ok, ret, slot in zip(success.tolist(), returns.tolist(), slots.tolist()):
            key = slot_to_key.get(int(slot))
            if key is None:
                raise ValueError(
                    f"rank {rank} reported slot {slot}, which is not among the "
                    f"{len(task_keys)} planned slots"
                )
            output[key]["successes"] += int(bool(ok))
            output[key]["episodes"] += 1
            output[key]["returns"].append(float(ret))

    for key, row in output.items():
        episodes = int(row["episodes"])
        successes = int(row["successes"])
        if episodes != episodes_per_task:
            raise ValueError(
                f"task {key}: got denominator {episodes}, expected "
                f"{episodes_per_task}; refusing incomplete evaluation"
            )
        low, high = _wilson(successes, episodes)
        returns = row.pop("returns")
        row.update({
            "success_rate": successes / episodes,
            "wilson95": [low, high],
            "return_mean": sum(returns) / len(returns),
        })
    return output


def resolve_eval_sampling(params: dict, requested_do_sample: bool) -> dict:
    """Force the evaluation's sampling params to match what was requested.

    RLinf's ``setup_sample_params`` never reads ``do_sample`` on the eval branch;
    it derives it from the temperature::

        "do_sample": True if sampling_params.get("temperature_eval", -1) > 0
                     else False

    Our config carries ``temperature_eval: 1.0``, so evaluation SAMPLED while the
    driver set ``do_sample=False``, the launcher exported
    ``RLINF_EVAL_DO_SAMPLE=0`` and the result JSON recorded
    ``"do_sample": false``.  The manifest recorded the intent, not the behaviour.

    Measured on libero_10 task 6 (4 worlds x 5 epochs, random initial states):
    sampling leaves the mean untouched (16/20 either way) but widens the spread
    from ``[3,3,3,4,3]`` to ``[4,1,4,4,3]``.  A reporting-integrity fix, not a
    score fix -- which is why it is pinned by a test rather than argued about.

    Pure so it is testable without Ray or a GPU; the worker method is a wrapper.
    Returns a new dict, leaving the caller's untouched.
    """
    resolved = dict(params)
    resolved["do_sample"] = bool(requested_do_sample)
    if not requested_do_sample:
        # Temperature is meaningless without sampling, and leaving it non-zero is
        # what made RLinf's derivation flip in the first place.
        resolved["temperature"] = 1.0
    if bool(resolved["do_sample"]) != bool(requested_do_sample):
        raise RuntimeError(
            f"E_EVAL_SAMPLING: requested do_sample={requested_do_sample} but "
            f"resolved to {resolved['do_sample']}"
        )
    return resolved


# --------------------------------------------------------------------------
# checkpoint / arm auditing
# --------------------------------------------------------------------------
def _tensor_fingerprint(tensor: torch.Tensor) -> str:
    value = tensor.detach().cpu().contiguous().to(torch.float32)
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode())
    digest.update(str(tuple(value.shape)).encode())
    digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def _load_state_dict(path: str) -> dict:
    kwargs = {"map_location": "cpu"}
    try:
        state = torch.load(path, weights_only=True, mmap=True, **kwargs)
    except TypeError:
        state = torch.load(path, **kwargs)
    if not isinstance(state, dict):
        raise TypeError(f"checkpoint must contain a state dict, got {type(state)!r}")
    return state


def _choose_audit_fingerprints(path: str) -> dict:
    state = _load_state_dict(path)
    candidates = sorted(
        key for key, value in state.items()
        if isinstance(value, torch.Tensor)
        and any(token in key
                for token in ("residual_net", "log_std", "critic_1", "critic_2"))
    )
    if not candidates:
        raise ValueError(
            "checkpoint has no residual actor/critic tensors; refusing possible "
            "base-checkpoint fallback"
        )
    picks = sorted({candidates[0], candidates[len(candidates) // 2], candidates[-1]})
    return {key: _tensor_fingerprint(state[key]) for key in picks}


def residual_output_keys(state: dict) -> tuple:
    """Locate the residual head's final Linear in a loaded model state dict.

    Returned as ``(weight_key, bias_key)``.  Raising when it cannot be found is
    the point: a silently skipped zero-check would let a non-zero residual be
    reported as the frozen pipeline's own score.
    """
    indices = set()
    for key in state:
        parts = key.split(".")
        if "residual_net" in parts:
            position = parts.index("residual_net")
            if position + 2 < len(parts) and parts[position + 1].isdigit():
                indices.add((".".join(parts[:position + 1]), int(parts[position + 1])))
    if not indices:
        raise RuntimeError("E_BASE_AUDIT_NO_RESIDUAL: model exposes no residual_net")
    prefixes = {prefix for prefix, _ in indices}
    if len(prefixes) != 1:
        raise RuntimeError(f"E_BASE_AUDIT_AMBIGUOUS_RESIDUAL: {sorted(prefixes)}")
    prefix = prefixes.pop()
    final = max(index for _, index in indices)
    return f"{prefix}.{final}.weight", f"{prefix}.{final}.bias"


def assert_zero_residual(state: dict) -> dict:
    """The base arm's audit: the residual head must contribute exactly zero.

    ``residual_scale * tanh(0) == 0`` and ``grip_logit == grip_base``, so with
    ``do_sample=0`` the emitted action is the frozen TurboVLA reference action.
    Checked with ``!= 0`` rather than a tolerance: the initialiser writes exact
    zeros, so any non-zero here means weights were loaded from somewhere.
    """
    weight_key, bias_key = residual_output_keys(state)
    report = {}
    for key in (weight_key, bias_key):
        if key not in state:
            raise RuntimeError(f"E_BASE_AUDIT_KEY_MISSING: {key}")
        tensor = state[key].detach()
        nonzero = int((tensor != 0).sum().item())
        if nonzero:
            raise RuntimeError(
                f"E_BASE_AUDIT_NONZERO_RESIDUAL: {key} has {nonzero} non-zero "
                f"entries (max |x| = {tensor.abs().max().item():.3e}); this run "
                f"would report a residual policy as the frozen pipeline"
            )
        report[key] = {"numel": int(tensor.numel()), "nonzero": 0}
    return report


class AuditedRolloutWorker(MultiStepRolloutWorker):
    """Verify what is actually in memory, not what was meant to be loaded."""

    def setup_sample_params(self):
        """Thin wrapper over :func:`resolve_eval_sampling` -- see it for why."""
        super().setup_sample_params()
        want = os.environ.get("RLINF_EVAL_DO_SAMPLE", "0") == "1"
        got = bool(self._eval_sampling_params.get("do_sample", False))
        if got != want:
            print(
                f"[frozen-eval-sampling] overriding do_sample {got} -> {want} "
                f"(RLinf derives it from temperature_eval, ignoring do_sample)",
                flush=True,
            )
        self._eval_sampling_params = resolve_eval_sampling(
            self._eval_sampling_params, want
        )
        print(
            "[frozen-eval-sampling] effective="
            + json.dumps({k: v for k, v in self._eval_sampling_params.items()
                          if k in ("do_sample", "temperature")}, sort_keys=True),
            flush=True,
        )

    def init_worker(self):
        result = super().init_worker()
        arm = os.environ["RLINF_EVAL_ARM"]
        actual_state = self.hf_model.state_dict()
        if arm == "base":
            report = assert_zero_residual(actual_state)
            print("[frozen-eval-load] base arm verified zero residual="
                  + json.dumps(report, sort_keys=True), flush=True)
            return result
        expected = json.loads(os.environ["RLINF_EVAL_EXPECTED_FINGERPRINT"])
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
        print("[frozen-eval-load] verified checkpoint tensors="
              + json.dumps(actual, sort_keys=True), flush=True)
        return result


def _file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# --------------------------------------------------------------------------
def suite_spec(suite: str, *, world_size: int, physics_solver: str = "newton") -> dict:
    """physics_solver 由调用方给定；见 main() 里 RLINF_EVAL_SOLVER 的说明。"""
    if suite not in SUITES:
        raise ValueError(f"unknown suite {suite!r}; expected one of {SUITES}")
    return {
        "schema_version": 1,
        "benchmarks": [suite],
        "adapter_modules": ["rlinf_libero_adapter"],
        "task_scope": "all_registered",
        "total_envs": TOTAL_ENVS,
        "group_size": 1,
        "world_size": world_size,
        "physics_solver": physics_solver,
        "checkpoint": {
            "scope": "all_registered",
            "task_keys": [],
            "unknown_task_behavior": "reject",
        },
    }


@hydra.main(
    version_base="1.1",
    config_path="/root/rlinf_run/config",
    config_name="turbovla_ppo_global",
)
def main(cfg) -> None:
    suite = os.environ["RLINF_EVAL_SUITE"]
    arm = os.environ.get("RLINF_EVAL_ARM", "base")
    if arm not in ("base", "residual"):
        raise ValueError(f"RLINF_EVAL_ARM must be base or residual, got {arm!r}")
    os.environ["RLINF_EVAL_ARM"] = arm
    output_path = os.environ["RLINF_EVAL_OUTPUT"]
    do_sample = os.environ.get("RLINF_EVAL_DO_SAMPLE", "0") == "1"
    smoke_only = os.environ.get("RLINF_EVAL_SMOKE_ONLY", "0") == "1"
    plan_path = os.environ["RLINF_EVAL_PLAN"]

    # The plan was compiled by the launcher into the generated env config that
    # hydra has already composed; re-read it here only to recover task identity
    # and to prove the composed env matches it.
    plan = json.loads(Path(plan_path).read_text())
    # Keys are `suite/<integer locator>`, in PLAN ORDER, because that is the
    # order the env lays tasks out in contiguous world blocks.  The plan is
    # ordered by BDDL filename, so the integer locators are not 0..9 -- for
    # libero_spatial they come out [0,2,4,6,8,1,3,5,7,9].  Deriving the keys
    # from `canonical_id` (the BDDL name) instead would not line up with the
    # env's blocks, and per-task rows would be attributed to the wrong task.
    task_keys = tuple(
        f"{task['runtime']['suite']}/{int(task['runtime']['task_locator']['value'])}"
        for task in plan["tasks"]
    )
    task_names = {
        key: task["canonical_id"]
        for key, task in zip(task_keys, plan["tasks"])
    }
    if len(task_keys) != TASKS_PER_SUITE:
        raise RuntimeError(f"E_EVAL_TASK_COUNT: {len(task_keys)} tasks in plan")
    if any(not key.startswith(f"{suite}/") for key in task_keys):
        raise RuntimeError(f"E_EVAL_SUITE_MISMATCH: {suite} vs {task_keys}")
    # 生产默认回到 LIBERO 的 NEWTON，并由 env 侧安装 pivot floor。CG 只保留
    # 为显式诊断负对照；计划与请求仍必须一致，不能靠默认值偷换物理臂。
    solver = os.environ.get("RLINF_EVAL_SOLVER", "newton")
    if solver not in ("cg", "newton"):
        raise ValueError(f"RLINF_EVAL_SOLVER must be cg or newton, got {solver!r}")
    if plan["training_spec"].get("physics_solver") != solver:
        raise RuntimeError(
            f"E_EVAL_SOLVER: plan says "
            f"{plan['training_spec'].get('physics_solver')!r}, requested {solver!r}"
        )
    composed = [
        f"{row['suite']}/{row['task_id']}" for row in cfg.env.eval.task_specs
    ]
    if tuple(composed) != task_keys:
        raise RuntimeError(
            f"E_EVAL_ENV_PLAN_MISMATCH: composed={composed} plan={list(task_keys)}"
        )

    checkpoint = os.environ.get("RLINF_FROZEN_CKPT") if arm == "residual" else None
    expected_fingerprints = None
    if arm == "residual":
        if not checkpoint:
            raise ValueError("residual arm requires RLINF_FROZEN_CKPT")
        expected_checkpoint = os.environ.get("RLINF_EVAL_EXPECTED_CKPT", checkpoint)
        expected_fingerprints = _choose_audit_fingerprints(expected_checkpoint)
        os.environ["RLINF_EVAL_EXPECTED_FINGERPRINT"] = json.dumps(
            expected_fingerprints, sort_keys=True
        )

    with open_dict(cfg):
        cfg.rollout.model = OmegaConf.create(
            OmegaConf.to_container(cfg.actor.model, resolve=True)
        )
        cfg.runner.only_eval = True
        cfg.runner.ckpt_path = checkpoint
        cfg.runner.resume_dir = None
        cfg.runner.val_check_interval = -1
        cfg.actor.seed = EVAL_SEED
        cfg.rollout.sampling_params.do_sample = do_sample
        cfg.env.eval.total_num_envs = TOTAL_ENVS
        cfg.env.eval.rollout_epoch = EVAL_EPOCHS
        cfg.env.eval.auto_reset = False
        cfg.env.eval.ignore_terminations = False
        cfg.env.eval.seed = EVAL_SEED
        cfg.env.eval.is_eval = True
        cfg.env.eval.physics_solver = solver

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
        print(f"FROZEN_EVAL_LOAD_SMOKE=PASS suite={suite} arm={arm}", flush=True)
        return

    env_group = EnvWorker.create_group(cfg).launch(
        cluster,
        name=cfg.env.group_name,
        placement_strategy=placement.get_strategy("env"),
    )
    env_group.init_worker().wait()
    env_channel = Channel.create("SuiteEvalEnv")
    rollout_channel = Channel.create("SuiteEvalRollout")
    env_handle = env_group.evaluate(
        input_channel=env_channel, rollout_channel=rollout_channel
    )
    rollout_handle = rollout_group.evaluate(
        input_channel=rollout_channel, output_channel=env_channel
    )
    env_results = [row for row in env_handle.wait() if row is not None]
    rollout_handle.wait()

    per_task = per_task_results(env_results, task_keys)
    successes = sum(int(row["successes"]) for row in per_task.values())
    episodes = sum(int(row["episodes"]) for row in per_task.values())
    low, high = _wilson(successes, episodes)
    payload = {
        "schema_version": 1,
        "suite": suite,
        "arm": arm,
        "plan_sha256": plan["plan_sha256"],
        "registry_sha256": plan["registry_sha256"],
        "trunk_checkpoint": str(cfg.actor.model.ckpt_path),
        "trunk_checkpoint_sha256": _file_sha256(str(cfg.actor.model.ckpt_path)),
        "checkpoint": checkpoint,
        "checkpoint_sha256": _file_sha256(checkpoint) if checkpoint else None,
        "load_fingerprints": expected_fingerprints,
        "physics_solver": solver,
        "gl_clamp_order": os.environ.get("MJWARP_GL_CLAMP_ORDER"),
        "seed": EVAL_SEED,
        "total_envs": TOTAL_ENVS,
        "eval_epochs": EVAL_EPOCHS,
        "episodes": episodes,
        "do_sample": do_sample,
        "successes": successes,
        "success_rate": successes / episodes,
        "wilson95": [low, high],
        "task_order": list(task_keys),
        "task_names": task_names,
        "per_task": per_task,
    }
    Path(output_path).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print("SUITE_EVAL_RESULT=" + json.dumps(payload, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
