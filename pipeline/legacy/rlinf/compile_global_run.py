#!/usr/bin/env python3
"""Compile a public benchmark spec into hashed RLinf runtime artifacts."""
from __future__ import annotations

import argparse
import importlib
import json
import os
from dataclasses import asdict
from pathlib import Path

from rlinf_global_training import (
    CheckpointContract,
    PreparedRun,
    RLinfGlobalTraining,
    TrainingSpec,
)


def load_benchmark_adapters(benchmarks, module_names):
    """Resolve exactly one adapter factory per public benchmark name.

    A new benchmark adds a module exposing ``build_adapter(name)`` and names it
    in the public spec.  The compiler, GAE, sampler and PPO remain unchanged.
    """
    names = tuple(str(value) for value in module_names)
    if not names or len(names) != len(set(names)):
        raise ValueError("adapter_modules must be a non-empty unique list")
    modules = []
    for name in names:
        module = importlib.import_module(name)
        factory = getattr(module, "build_adapter", None)
        if not callable(factory):
            raise ValueError(f"adapter module {name!r} has no build_adapter(name)")
        modules.append((name, factory))

    adapters = {}
    for benchmark in benchmarks:
        matches = []
        for module_name, factory in modules:
            candidate = factory(benchmark)
            if candidate is not None:
                matches.append((module_name, candidate))
        if len(matches) != 1:
            raise ValueError(
                f"benchmark {benchmark!r} must match exactly one adapter module; "
                f"matched {[name for name, _ in matches]}"
            )
        adapters[benchmark] = matches[0][1]
    return adapters


def build_libero_env_config(
    plan: PreparedRun, *, physics_solver: str = "benchmark"
) -> dict:
    if physics_solver not in {"benchmark", "cg", "newton"}:
        raise ValueError(
            "physics_solver must be one of benchmark, cg, or newton; "
            f"got {physics_solver!r}"
        )
    suites = {task.runtime.get("suite") for task in plan.tasks}
    task_ids, slots, task_specs = [], [], []
    for task in plan.tasks:
        suite = task.runtime.get("suite")
        if not isinstance(suite, str) or not suite:
            raise ValueError(f"LIBERO task lacks suite identity: {task.runtime}")
        locator = task.runtime.get("task_locator", {})
        if locator.get("kind") != "libero_index":
            raise ValueError(f"non-LIBERO locator in LIBERO env plan: {locator}")
        task_id = int(locator["value"])
        slot = int(task.slot)
        task_ids.append(task_id)
        slots.append(slot)
        task_specs.append(
            {"suite": suite, "task_id": task_id, "training_task_slot": slot}
        )
    output = {
        "env_type": "libero",
        # Suite, locator and global slot are one identity tuple.  Integer
        # LIBERO locators repeat in every suite and must never be flattened
        # without their owner.
        "task_specs": task_specs,
        "total_num_envs": plan.total_envs,
        "auto_reset": False,
        "ignore_terminations": False,
        "max_steps_per_rollout_epoch": 528,
        "max_episode_steps": 528,
        "use_fixed_reset_state_ids": True,
        "use_ordered_reset_state_ids": True,
        "use_rel_reward": True,
        "use_step_penalty": False,
        "reward_coef": 5.0,
        "reward_mode": "predicate_progress",
        "predicate_progress_gamma": 0.99,
        "predicate_progress_coef": 1.0,
        "reset_gripper_open": True,
        "is_eval": False,
        "seed": 0,
        "group_size": 1,
        "mjwarp_compatibility": "zero_box_mesh_margins",
        # Preserve each benchmark MJCF's solver unless a run explicitly asks
        # for a global A/B arm such as `env.train.physics_solver=cg`.
        "physics_solver": physics_solver,
        # MJWarp 3.10.0.2's blocked NEWTON Cholesky has no pivot floor. Keep
        # the repair in the generated, hashed runtime contract rather than a
        # hidden site-package edit.
        "newton_pivot_floor": True,
        # Verified fix (osc_matrix_damping_fix_20260828/FIX_REPORT.md §6):
        # holds a world's physics state the instant success_once fires so
        # passive dynamics can't knock the placed object back out before the
        # episode ends. 4 regression tests confirm sibling worlds are bit-exact
        # unaffected (test_freeze_worlds_on_success_does_not_perturb_sibling_worlds).
        # Off by default in mjwarp_libero_env.py (cfg.get(..., False)); this is
        # the one place that turns it on for both env.train and env.eval,
        # since both defaults consume this same generated block.
        "freeze_worlds_on_success": True,
        "nonfinite_guard": True,
        "nonfinite_detect_only": False,
        # Four liveness/NaN summaries over a 528-step LIBERO rollout. Silence
        # for the whole rollout made a healthy guard indistinguishable from a
        # guard whose reporting path was never executing.
        "nonfinite_summary_every": 120,
        "video_cfg": {
            "save_video": False,
            "info_on_video": False,
            "video_base_dir": "${runner.logger.log_path}/video/train",
        },
        "init_params": {"camera_heights": 256, "camera_widths": 256},
    }
    # Keep the established single-suite contract byte-for-byte available to
    # older environments while multi-suite consumers use task_specs.
    if len(suites) == 1:
        output["task_suite_name"] = next(iter(suites))
        output["task_ids"] = task_ids
        output["training_task_slots"] = slots
    return output


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    os.replace(temporary, path)


def compile_spec(spec_payload: dict, *, world_size: int | None = None):
    benchmarks = tuple(str(value) for value in spec_payload["benchmarks"])
    adapters = load_benchmark_adapters(
        benchmarks, spec_payload.get("adapter_modules", ())
    )
    checkpoint_payload = spec_payload.get("checkpoint")
    checkpoint = (
        CheckpointContract(
            scope=str(checkpoint_payload.get("scope", "all_registered")),
            task_keys=tuple(checkpoint_payload.get("task_keys", ())),
            unknown_task_behavior=str(
                checkpoint_payload.get("unknown_task_behavior", "reject")
            ),
        )
        if checkpoint_payload is not None else None
    )
    spec = TrainingSpec(
        benchmarks=benchmarks,
        total_envs=int(spec_payload["total_envs"]),
        task_scope=str(spec_payload.get("task_scope", "all_registered")),
        group_size=int(spec_payload.get("group_size", 1)),
        world_size=int(
            spec_payload.get("world_size", 1) if world_size is None else world_size
        ),
        physics_solver=str(spec_payload.get("physics_solver", "benchmark")),
        checkpoint=checkpoint,
    )
    return spec, RLinfGlobalTraining(adapters).prepare(spec)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", required=True)
    parser.add_argument("--plan-output", required=True)
    parser.add_argument("--env-output", required=True)
    parser.add_argument("--world-size", type=int)
    args = parser.parse_args()
    payload = json.loads(Path(args.spec).read_text())
    spec, plan = compile_spec(payload, world_size=args.world_size)
    plan_payload = {
        "schema_version": 1,
        "registry_sha256": plan.registry_sha256,
        "plan_sha256": plan.plan_sha256,
        "training_spec": asdict(spec),
        "tasks": [
            {
                "canonical_id": task.descriptor.canonical_id,
                "language": task.descriptor.language,
                "slot": task.slot,
                "num_envs": task.num_envs,
                "runtime": dict(task.runtime),
            }
            for task in plan.tasks
        ],
    }
    _atomic_json(Path(args.plan_output), plan_payload)
    # JSON is a YAML subset; writing generated env config this way avoids a
    # second serializer changing scalar types or key order.
    _atomic_json(
        Path(args.env_output),
        build_libero_env_config(plan, physics_solver=spec.physics_solver),
    )
    print(
        f"GLOBAL_PLAN tasks={len(plan.tasks)} total_envs={plan.total_envs} "
        f"registry={plan.registry_sha256} plan={plan.plan_sha256}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
