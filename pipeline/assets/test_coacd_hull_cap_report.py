#!/usr/bin/env python3
"""Regression checks for measured CoACD hull-cap curve construction."""

from __future__ import annotations

from pathlib import Path

from coacd_hull_cap_report import (
    best_by_actual_count,
    pareto_front,
    relocated_record_paths,
)


def main() -> None:
    points = [
        {"part_count": 10, "error": 0.40, "id": "10a"},
        {"part_count": 10, "error": 0.35, "id": "10b"},
        {"part_count": 12, "error": 0.37, "id": "12"},
        {"part_count": 15, "error": 0.20, "id": "15"},
        {"part_count": 18, "error": 0.21, "id": "18"},
        {"part_count": 20, "error": 0.10, "id": "20"},
    ]
    exact = best_by_actual_count(points, "error")
    assert [point["id"] for point in exact] == ["10b", "12", "15", "18", "20"]
    frontier = pareto_front(points, "error")
    assert [point["id"] for point in frontier] == ["10b", "15", "20"]
    artifact, log = relocated_record_paths(
        Path("/portable/cap_012"), {"asset": "plate"}, "t0.005"
    )
    assert artifact == Path("/portable/cap_012/coacd/plate/t0.005")
    assert log == Path("/portable/cap_012/logs/plate/t0.005.log")
    print("CoACD hull-cap report PASS")


if __name__ == "__main__":
    main()
