#!/usr/bin/env python3
"""Fail-closed summary for paired Newton/CG LIBERO replay logs."""
from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class TaskResult:
    task_id: int
    solver: str
    demos_success: int
    demos_total: int
    worlds_success: int
    worlds_total: int
    solver_original: int
    solver_effective: int


_START = re.compile(r"^### FIDELITY_START solver=(\w+) .* tasks=(\d+) ")
_TASK_START = re.compile(r"^### TASK_START task=(\d+) solver=(\w+) ")
_TASK_DONE = re.compile(r"^### TASK_DONE task=(\d+) solver=(\w+) ")
_DEMOS = re.compile(r"^CPU LIBERO _check_success: (\d+)/(\d+)$")
_WORLDS = re.compile(r"^CPU LIBERO _check_success worlds: (\d+)/(\d+)$")
_SOLVER = re.compile(
    r"physics_solver=(\w+) solver_original=(\d+) solver_effective=(\d+)"
)


def parse_log(text: str) -> tuple[str, dict[int, TaskResult]]:
    if any(
        marker in text
        for marker in (
            "Traceback (most recent call last)",
            "AssertionError:",
            "non-finite qpos",
            "non-finite qvel",
        )
    ):
        raise ValueError("fidelity log contains a runtime failure marker")

    solver = None
    task_count = None
    active = None
    fields: dict[str, int | str] = {}
    results: dict[int, TaskResult] = {}
    saw_done = False
    for line in text.splitlines():
        if match := _START.match(line):
            if solver is not None:
                raise ValueError("duplicate FIDELITY_START")
            solver, task_count = match.group(1), int(match.group(2))
        elif match := _TASK_START.match(line):
            task_id, task_solver = int(match.group(1)), match.group(2)
            if active is not None or solver is None or task_solver != solver:
                raise ValueError("invalid or overlapping TASK_START")
            active, fields = task_id, {}
        elif active is not None and (match := _DEMOS.match(line)):
            fields["demos_success"] = int(match.group(1))
            fields["demos_total"] = int(match.group(2))
        elif active is not None and (match := _WORLDS.match(line)):
            fields["worlds_success"] = int(match.group(1))
            fields["worlds_total"] = int(match.group(2))
        elif active is not None and (match := _SOLVER.search(line)):
            fields["solver"] = match.group(1)
            fields["solver_original"] = int(match.group(2))
            fields["solver_effective"] = int(match.group(3))
        elif match := _TASK_DONE.match(line):
            task_id, task_solver = int(match.group(1)), match.group(2)
            required = {
                "demos_success",
                "demos_total",
                "worlds_success",
                "worlds_total",
                "solver",
                "solver_original",
                "solver_effective",
            }
            if active != task_id or task_solver != solver or set(fields) != required:
                raise ValueError(f"task {task_id} ended without a complete verdict")
            if fields["solver"] != solver or task_id in results:
                raise ValueError(f"task {task_id} solver identity/uniqueness failed")
            results[task_id] = TaskResult(task_id=task_id, **fields)
            active, fields = None, {}
        elif line.startswith("### FIDELITY_DONE "):
            saw_done = True

    if solver is None or task_count is None or active is not None or not saw_done:
        raise ValueError("fidelity log is incomplete")
    expected = set(range(task_count))
    if set(results) != expected:
        raise ValueError(
            f"fidelity task coverage mismatch: expected={sorted(expected)} "
            f"observed={sorted(results)}"
        )
    return solver, results


def compare_logs(newton_text: str, cg_text: str) -> dict:
    newton_solver, newton = parse_log(newton_text)
    cg_solver, cg = parse_log(cg_text)
    if newton_solver != "newton" or cg_solver != "cg" or set(newton) != set(cg):
        raise ValueError("paired logs must be complete newton/cg runs on the same tasks")
    rows = []
    for task_id in sorted(newton):
        left, right = newton[task_id], cg[task_id]
        if (left.demos_total, left.worlds_total) != (
            right.demos_total,
            right.worlds_total,
        ):
            raise ValueError(f"task {task_id} has unpaired denominators")
        if left.solver_original != right.solver_original:
            raise ValueError(f"task {task_id} paired source solvers differ")
        if left.solver_effective == right.solver_effective:
            raise ValueError(
                f"task {task_id} Newton/CG labels resolved to the same solver"
            )
        rows.append(
            {
                "task_id": task_id,
                "newton": asdict(left),
                "cg": asdict(right),
                "world_success_delta": right.worlds_success - left.worlds_success,
            }
        )
    return {
        "tasks": rows,
        "aggregate": {
            "newton_worlds_success": sum(x.worlds_success for x in newton.values()),
            "cg_worlds_success": sum(x.worlds_success for x in cg.values()),
            "worlds_total": sum(x.worlds_total for x in newton.values()),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--newton", required=True)
    parser.add_argument("--cg", required=True)
    parser.add_argument("--output")
    args = parser.parse_args()
    result = compare_logs(Path(args.newton).read_text(), Path(args.cg).read_text())
    rendered = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        Path(args.output).write_text(rendered)
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
