#!/usr/bin/env python3
"""Validate and summarize the resumable section-53 evaluation campaign."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Iterable


SUITES = {
    "libero_spatial": {"max_steps": 220, "baseline_rate": 0.894},
    "libero_object": {"max_steps": 280, "baseline_rate": 0.880},
    "libero_goal": {"max_steps": 300, "baseline_rate": 0.914},
    "libero_10": {"max_steps": 520, "baseline_rate": 0.524},
}
BASELINE_OVERALL = 0.803
PHYSICS_FIELDS = (
    "qpos",
    "qvel",
    "ctrl",
    "qacc",
    "qfrc_bias",
    "mass_matrix_sparse",
    "body_position",
    "body_orientation",
    "site_position",
    "proprio",
)


def atomic_json_dump(payload: dict, output: Path) -> None:
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, output)


def load_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def validate_eval_result(
    path: Path,
    *,
    checkpoint_sha256: str,
    suite: str,
    task_id: int,
    trials: int,
    kind: str,
    physics_backend: str | None = None,
    observation_backend: str | None = None,
    controller: str | None = None,
    require_gpu_contract: bool = False,
) -> dict:
    payload = load_json(path)
    errors = []

    def expect(label: str, actual, expected) -> None:
        if actual != expected:
            errors.append(f"{label}: expected {expected!r}, got {actual!r}")

    expect("source_checkpoint_sha256", payload.get("source_checkpoint_sha256"), checkpoint_sha256)
    expect("suite", payload.get("suite"), suite)
    expect("task_id", payload.get("task_id"), task_id)
    expect("init_state_indices", payload.get("init_state_indices"), list(range(trials)))

    successes = payload.get("episode_success")
    if not isinstance(successes, list) or len(successes) != trials:
        errors.append(f"episode_success: expected a list of length {trials}")
        successes = []
    elif any(type(value) is not bool for value in successes):
        errors.append("episode_success: values must be JSON booleans")

    expect("official_trials", payload.get("official_trials"), trials)
    if successes:
        expect("official_successes", payload.get("official_successes"), sum(successes))

    if kind == "official":
        contract = payload.get("official_loop_contract") or {}
        expect("official physics_backend", contract.get("physics_backend"), "cpu")
        expect("official controller", contract.get("controller"), "robosuite_osc_pose")
        expect("official observation_backend", contract.get("observation_backend"), "cpu_mujoco")
        expect("official observation_phase", contract.get("observation_phase"), "stale")
    elif kind == "rung":
        if physics_backend:
            expect("physics_backend", payload.get("physics_backend"), physics_backend)
        if observation_backend:
            expect("observation_backend", payload.get("observation_backend"), observation_backend)
        if controller:
            expect("controller", payload.get("controller"), controller)
    else:
        errors.append(f"unsupported result kind {kind!r}")

    if require_gpu_contract:
        contract = payload.get("gpu_rollout_contract") or {}
        expect("gpu_rollout_contract.required", contract.get("required"), True)
        expect("gpu_rollout_contract.passed", contract.get("passed"), True)
        expect(
            "gpu_rollout_contract.cpu_mujoco_role",
            contract.get("cpu_mujoco_role"),
            "read_only_official_success_checker",
        )
        expect("cpu_observation_image_seconds", payload.get("cpu_observation_image_seconds"), 0.0)

    if errors:
        raise ValueError(f"invalid section-53 result {path}: " + "; ".join(errors))
    return {
        "path": str(Path(path).resolve()),
        "kind": kind,
        "suite": suite,
        "task_id": task_id,
        "trials": trials,
        "successes": sum(successes),
        "success_rate": sum(successes) / trials,
        "source_checkpoint_sha256": checkpoint_sha256,
        "gpu_rollout_contract_required": require_gpu_contract,
        "valid": True,
    }


def noise_is_deterministic(report: dict) -> bool:
    return (
        report.get("num_repeats") == 5
        and report.get("n_trials") == 50
        and report.get("success_span") == 0
        and report.get("unstable_episodes") == 0
        and report.get("mean_discordant") == 0
        and max(report.get("pairwise_discordant") or [-1]) == 0
    )


def n1b_decision(l2: dict, l3: dict, l4: dict) -> dict:
    deterministic = {
        "L2": noise_is_deterministic(l2),
        "L3": noise_is_deterministic(l3),
        "L4": noise_is_deterministic(l4),
    }
    if not deterministic["L2"]:
        direction = "runner_or_policy_contradiction"
        next_action = "audit_cpu_path_contradiction_before_any_gpu_mechanism_claim"
    elif deterministic["L3"]:
        direction = "mjwarp_renderer"
        next_action = "probe_same_state_repeat_render_and_gpu_state"
    else:
        direction = "mjwarp_physics"
        next_action = "probe_gpu_state_divergence_with_cuda_graph_disabled"
    return {
        "format_version": 1,
        "experiment": "section53_N1b",
        "deterministic": deterministic,
        "noise": {"L2": l2, "L3": l3, "L4": l4},
        "localized_direction": direction,
        "next_action": next_action,
        "n2_blocked": True,
        "n3_blocked": True,
        "reason": "N1c must establish the mechanism and N1d must set k first",
    }


def _physics_maximum(probe: dict) -> float:
    maximum = 0.0
    for stage in probe.get("stages", []):
        for field in PHYSICS_FIELDS:
            maximum = max(maximum, float((stage.get(field) or {}).get("max_abs", 0.0)))
    return maximum


def _image_maximum(probe: dict) -> float:
    metrics = probe.get("policy_observation") or {}
    return max(
        float((metrics.get("main_image") or {}).get("max_abs", 0.0)),
        float((metrics.get("wrist_image") or {}).get("max_abs", 0.0)),
    )


def _repeat_render_maximum(probe: dict) -> float:
    metrics = probe.get("repeat_render_same_state") or {}
    return max(
        float((metrics.get("main_image") or {}).get("max_abs", 0.0)),
        float((metrics.get("wrist_image") or {}).get("max_abs", 0.0)),
    )


def analyze_n1c(n1b: dict, probes: dict[str, dict], checkpoint_sha256: str) -> dict:
    probe_summary = {}
    for name, probe in probes.items():
        if probe.get("source_checkpoint_sha256") != checkpoint_sha256:
            raise ValueError(f"probe {name} checkpoint SHA256 mismatch")
        if probe.get("cuda_graph_requested") is not False:
            raise ValueError(f"probe {name} must run with CUDA Graph disabled")
        probe_summary[name] = {
            "first_divergence": probe.get("first_divergence"),
            "physics_max_abs": _physics_maximum(probe),
            "duplicate_world_image_max_abs": _image_maximum(probe),
            "same_state_repeat_render_max_abs": _repeat_render_maximum(probe),
        }

    direction = n1b["localized_direction"]
    shared = probe_summary.get("osc_shared_by_init", {})
    raw = probe_summary.get("raw_zero", {})
    physics_max = max(
        float(shared.get("physics_max_abs", 0.0)),
        float(raw.get("physics_max_abs", 0.0)),
    )
    render_max = max(
        float(shared.get("same_state_repeat_render_max_abs", 0.0)),
        float(shared.get("duplicate_world_image_max_abs", 0.0)),
    )

    if direction == "mjwarp_renderer" and physics_max == 0.0 and render_max > 0.0:
        mechanism = "mjwarp_renderer_same_state_nondeterminism"
        conclusive = True
    elif direction == "mjwarp_physics" and physics_max > 0.0:
        mechanism = "mjwarp_physics_state_divergence"
        conclusive = True
    elif direction == "runner_or_policy_contradiction":
        mechanism = "cpu_path_contradiction_unresolved"
        conclusive = False
    elif direction == "mjwarp_renderer" and physics_max > 0.0:
        mechanism = "within_batch_physics_divergence_contradicts_L3_repeat_result"
        conclusive = False
    else:
        mechanism = f"{direction}_not_reproduced_by_within_batch_probe"
        conclusive = False

    return {
        "format_version": 1,
        "experiment": "section53_N1c",
        "localized_direction": direction,
        "mechanism": mechanism,
        "mechanism_conclusive": conclusive,
        "cuda_graph_already_excluded": True,
        "probes": probe_summary,
        "n1d_eligible": conclusive,
        "recommended_repetitions_k": 5 if conclusive else None,
        "n2_blocked": True,
        "n3_blocked": True,
        "reason": (
            "Apply the N1d acceptance-spec change before unblocking N2/N3"
            if conclusive
            else "The minimum probe did not support an acceptance-standard change"
        ),
    }


def aggregate_n4(root: Path, checkpoint_sha256: str) -> dict:
    suite_rows = []
    overall_successes = 0
    overall_trials = 0
    for suite, config in SUITES.items():
        tasks = []
        for task_id in range(10):
            path = root / suite / f"task{task_id}" / "result.json"
            validation = validate_eval_result(
                path,
                checkpoint_sha256=checkpoint_sha256,
                suite=suite,
                task_id=task_id,
                trials=50,
                kind="official",
            )
            tasks.append(validation)
        successes = sum(row["successes"] for row in tasks)
        trials = sum(row["trials"] for row in tasks)
        rate = successes / trials
        suite_rows.append(
            {
                "suite": suite,
                "successes": successes,
                "trials": trials,
                "success_rate": rate,
                "baseline_rate": config["baseline_rate"],
                "delta_pp": (rate - config["baseline_rate"]) * 100.0,
                "tasks": tasks,
            }
        )
        overall_successes += successes
        overall_trials += trials
    overall_rate = overall_successes / overall_trials
    return {
        "format_version": 1,
        "experiment": "section53_N4_cpu_strict",
        "source_checkpoint_sha256": checkpoint_sha256,
        "suites": suite_rows,
        "overall_successes": overall_successes,
        "overall_trials": overall_trials,
        "overall_rate": overall_rate,
        "baseline_overall_rate": BASELINE_OVERALL,
        "overall_delta_pp": (overall_rate - BASELINE_OVERALL) * 100.0,
        "acceptance_threshold": "overall_rate >= 0.803",
        "acceptance_passed": overall_rate >= BASELINE_OVERALL,
    }


def parse_probe_items(items: Iterable[str]) -> dict[str, dict]:
    probes = {}
    for item in items:
        name, separator, path = item.partition("=")
        if not separator or not name or name in probes:
            raise ValueError(f"probe must be a unique NAME=PATH item, got {item!r}")
        probes[name] = load_json(Path(path))
    return probes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate-eval")
    validate.add_argument("--input", required=True)
    validate.add_argument("--checkpoint-sha256", required=True)
    validate.add_argument("--suite", required=True, choices=SUITES)
    validate.add_argument("--task-id", required=True, type=int)
    validate.add_argument("--trials", type=int, default=50)
    validate.add_argument("--kind", required=True, choices=("rung", "official"))
    validate.add_argument("--physics-backend")
    validate.add_argument("--observation-backend")
    validate.add_argument("--controller")
    validate.add_argument("--require-gpu-contract", action="store_true")
    validate.add_argument("--output")

    n1b = subparsers.add_parser("n1b-decision")
    n1b.add_argument("--noise-l2", required=True)
    n1b.add_argument("--noise-l3", required=True)
    n1b.add_argument("--noise-l4", required=True)
    n1b.add_argument("--output", required=True)

    n1c = subparsers.add_parser("n1c-analysis")
    n1c.add_argument("--n1b", required=True)
    n1c.add_argument("--probe", nargs="*", default=[], metavar="NAME=PATH")
    n1c.add_argument("--checkpoint-sha256", required=True)
    n1c.add_argument("--output", required=True)

    n4 = subparsers.add_parser("aggregate-n4")
    n4.add_argument("--root", required=True)
    n4.add_argument("--checkpoint-sha256", required=True)
    n4.add_argument("--output", required=True)

    status = subparsers.add_parser("status")
    status.add_argument("--output", required=True)
    status.add_argument("--stage", required=True)
    status.add_argument("--detail", default="")

    args = parser.parse_args()
    if args.command == "validate-eval":
        report = validate_eval_result(
            Path(args.input),
            checkpoint_sha256=args.checkpoint_sha256,
            suite=args.suite,
            task_id=args.task_id,
            trials=args.trials,
            kind=args.kind,
            physics_backend=args.physics_backend,
            observation_backend=args.observation_backend,
            controller=args.controller,
            require_gpu_contract=args.require_gpu_contract,
        )
        if args.output:
            atomic_json_dump(report, Path(args.output))
    elif args.command == "n1b-decision":
        report = n1b_decision(
            load_json(Path(args.noise_l2)),
            load_json(Path(args.noise_l3)),
            load_json(Path(args.noise_l4)),
        )
        atomic_json_dump(report, Path(args.output))
    elif args.command == "n1c-analysis":
        report = analyze_n1c(
            load_json(Path(args.n1b)),
            parse_probe_items(args.probe),
            args.checkpoint_sha256,
        )
        atomic_json_dump(report, Path(args.output))
    elif args.command == "aggregate-n4":
        report = aggregate_n4(Path(args.root), args.checkpoint_sha256)
        atomic_json_dump(report, Path(args.output))
    else:
        report = {
            "format_version": 1,
            "stage": args.stage,
            "detail": args.detail,
            "supervisor_pid": os.getppid(),
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        atomic_json_dump(report, Path(args.output))
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
