#!/usr/bin/env python3
"""Aggregate repeated frozen Flow+MJWarp evaluations without hiding variance."""

from __future__ import annotations

import argparse
import glob
import json
import statistics
from collections import defaultdict
from pathlib import Path

from flow_mjwarp_frozen_eval import atomic_json_dump


GROUP_FIELDS = (
    "source_checkpoint_sha256",
    "source_epoch",
    "suite",
    "task_id",
    "num_worlds",
    "official_check_interval",
    "official_check_semantics",
    "solver_iterations",
    "line_search_iterations",
    "observation_backend",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = []
    for value in args.inputs:
        matches = (
            [Path(match) for match in sorted(glob.glob(value))]
            if any(char in value for char in "*?[")
            else [Path(value)]
        )
        paths.extend(path for path in matches if path.is_file())
    paths = sorted(set(path.expanduser().resolve() for path in paths))
    if not paths:
        raise FileNotFoundError("no frozen JSON inputs matched")
    grouped = defaultdict(list)
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        missing = [field for field in GROUP_FIELDS if field not in payload]
        if missing:
            raise ValueError(f"{path} lacks grouping fields: {missing}")
        key = tuple(json.dumps(payload[field], sort_keys=True) for field in GROUP_FIELDS)
        grouped[key].append((path, payload))

    groups = []
    for runs in grouped.values():
        first = runs[0][1]
        rates = [run["official_success_rate"] for _, run in runs]
        successes = [run["official_successes"] for _, run in runs]
        throughputs = [
            run["allocated_control_world_steps_per_second"] for _, run in runs
        ]
        outcomes = [run["official_success_by_world"] for _, run in runs]
        agreements = []
        for left_index in range(len(outcomes)):
            for right_index in range(left_index + 1, len(outcomes)):
                agreements.append(
                    sum(
                        left == right
                        for left, right in zip(
                            outcomes[left_index], outcomes[right_index]
                        )
                    )
                    / len(outcomes[left_index])
                )
        groups.append(
            {
                "configuration": {field: first[field] for field in GROUP_FIELDS},
                "runs": len(runs),
                "artifacts": [str(path) for path, _ in runs],
                "successes": successes,
                "success_rate_mean": statistics.mean(rates),
                "success_rate_stdev": statistics.stdev(rates) if len(rates) > 1 else 0.0,
                "success_rate_min": min(rates),
                "success_rate_max": max(rates),
                "throughput_mean": statistics.mean(throughputs),
                "throughput_stdev": (
                    statistics.stdev(throughputs) if len(throughputs) > 1 else 0.0
                ),
                "mean_pairwise_world_outcome_agreement": (
                    statistics.mean(agreements) if agreements else 1.0
                ),
            }
        )
    groups.sort(
        key=lambda group: (
            -group["success_rate_mean"],
            -group["throughput_mean"],
        )
    )
    output = {
        "format_version": 1,
        "input_count": len(paths),
        "group_count": len(groups),
        "groups": groups,
    }
    atomic_json_dump(output, args.output)
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
