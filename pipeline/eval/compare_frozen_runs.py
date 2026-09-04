#!/usr/bin/env python3
"""Compare two frozen Flow+MJWarp runs after enforcing protocol parity."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from flow_mjwarp_frozen_eval import atomic_json_dump


CONTRACT_FIELDS = (
    "suite",
    "task_id",
    "task_language",
    "model_xml_sha256",
    "collision_contract",
    "seed",
    "model_seed",
    "num_worlds",
    "init_state_indices",
    "shared_policy_noise_by_init",
    "settle_steps",
    "max_episode_steps",
    "action_horizon",
    "inference_steps",
    "flow_integration_dtype",
    "observation_backend",
    "requested_image_transform",
    "observation_image_gain",
    "observation_image_bias",
    "mjwarp_render_use_shadows",
    "control_freq",
    "physics_substeps_per_control",
    "osc_matrix_damping",
    "nullspace_reference",
    "initial_pose_reference",
    "solver_iterations",
    "line_search_iterations",
    "cuda_graph_requested",
    "official_check_interval",
    "official_check_semantics",
    "mjwarp_compatibility",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def exact_mcnemar_p(candidate_only: int, baseline_only: int) -> float:
    discordant = candidate_only + baseline_only
    if discordant == 0:
        return 1.0
    tail = sum(
        math.comb(discordant, value)
        for value in range(min(candidate_only, baseline_only) + 1)
    ) / (2**discordant)
    return min(1.0, 2.0 * tail)


def require_contract_parity(baseline: dict, candidate: dict) -> dict:
    mismatches = {}
    for field in CONTRACT_FIELDS:
        if field not in baseline or field not in candidate:
            raise ValueError(f"missing required contract field: {field}")
        if baseline[field] != candidate[field]:
            mismatches[field] = {
                "baseline": baseline[field],
                "candidate": candidate[field],
            }
    if mismatches:
        fields = ", ".join(sorted(mismatches))
        raise ValueError(f"frozen run contract mismatch: {fields}")
    return {field: baseline[field] for field in CONTRACT_FIELDS}


def main() -> None:
    args = parse_args()
    baseline_path = Path(args.baseline).expanduser().resolve()
    candidate_path = Path(args.candidate).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    for path in (baseline_path, candidate_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
    contract = require_contract_parity(baseline, candidate)

    baseline_outcomes = baseline["official_success_by_world"]
    candidate_outcomes = candidate["official_success_by_world"]
    if len(baseline_outcomes) != contract["num_worlds"]:
        raise ValueError("baseline outcome count does not match num_worlds")
    if len(candidate_outcomes) != contract["num_worlds"]:
        raise ValueError("candidate outcome count does not match num_worlds")
    both = sum(left and right for left, right in zip(baseline_outcomes, candidate_outcomes))
    candidate_only = sum(
        not left and right for left, right in zip(baseline_outcomes, candidate_outcomes)
    )
    baseline_only = sum(
        left and not right for left, right in zip(baseline_outcomes, candidate_outcomes)
    )
    neither = contract["num_worlds"] - both - candidate_only - baseline_only

    baseline_rate = baseline["official_success_rate"]
    candidate_rate = candidate["official_success_rate"]
    payload = {
        "format_version": 1,
        "purpose": "paired_frozen_run_comparison",
        "baseline_artifact": str(baseline_path),
        "candidate_artifact": str(candidate_path),
        "contract_parity": True,
        "contract": contract,
        "baseline": {
            "checkpoint": baseline["source_checkpoint"],
            "checkpoint_sha256": baseline["source_checkpoint_sha256"],
            "source_epoch": baseline["source_epoch"],
            "successes": baseline["official_successes"],
            "trials": baseline["official_trials"],
            "success_rate": baseline_rate,
            "wilson95": baseline["official_success_wilson95"],
            "unstable_worlds": baseline["unstable_worlds"],
            "end_to_end_steps_per_second": baseline[
                "end_to_end_allocated_control_world_steps_per_second"
            ],
        },
        "candidate": {
            "checkpoint": candidate["source_checkpoint"],
            "checkpoint_sha256": candidate["source_checkpoint_sha256"],
            "source_epoch": candidate["source_epoch"],
            "successes": candidate["official_successes"],
            "trials": candidate["official_trials"],
            "success_rate": candidate_rate,
            "wilson95": candidate["official_success_wilson95"],
            "unstable_worlds": candidate["unstable_worlds"],
            "end_to_end_steps_per_second": candidate[
                "end_to_end_allocated_control_world_steps_per_second"
            ],
        },
        "difference": {
            "successes": candidate["official_successes"]
            - baseline["official_successes"],
            "success_rate": candidate_rate - baseline_rate,
            "success_rate_percentage_points": 100.0
            * (candidate_rate - baseline_rate),
            "success_rate_ratio": (
                candidate_rate / baseline_rate if baseline_rate else None
            ),
            "end_to_end_throughput_ratio": candidate[
                "end_to_end_allocated_control_world_steps_per_second"
            ]
            / baseline["end_to_end_allocated_control_world_steps_per_second"],
        },
        "paired_outcomes": {
            "both_success": both,
            "candidate_only_success": candidate_only,
            "baseline_only_success": baseline_only,
            "neither_success": neither,
            "agreement_rate": (both + neither) / contract["num_worlds"],
            "exact_mcnemar_two_sided_p": exact_mcnemar_p(
                candidate_only, baseline_only
            ),
            "independence_caveat": (
                "Worlds repeat a finite init bank and MJWarp GPU contact solving "
                "is not bitwise deterministic; use this p-value as a paired "
                "diagnostic, not as an IID-trial guarantee."
            ),
        },
    }
    atomic_json_dump(payload, output_path)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
