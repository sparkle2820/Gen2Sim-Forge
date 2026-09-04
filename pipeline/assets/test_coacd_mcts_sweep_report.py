#!/usr/bin/env python3
"""Fast regression checks for expanded MCTS static Pareto construction."""

from __future__ import annotations

from coacd_mcts_sweep_report import deduplicate, dominates, pareto_front


def point(
    name: str,
    *,
    parts: int,
    faces: int,
    error: float,
    fingerprint: str | None = None,
    elapsed: float = 1.0,
) -> dict:
    return {
        "asset": "asset",
        "id": name,
        "part_count": parts,
        "output_faces": faces,
        "sampled_symmetric_hausdorff_normalized": error,
        "geometry_fingerprint": fingerprint or name,
        "elapsed_seconds": elapsed,
        "configured_mcts_nodes": 50,
        "configured_mcts_iterations": 250,
        "configured_max_convex_hull": parts,
        "mcts_config": name,
    }


def main() -> None:
    small = point("small", parts=10, faces=900, error=0.08)
    accurate = point("accurate", parts=20, faces=1800, error=0.02)
    dominated = point("dominated", parts=20, faces=1900, error=0.09)
    assert dominates(small, dominated)
    assert not dominates(small, accurate)
    frontier = pareto_front([small, accurate, dominated])
    assert {item["id"] for item in frontier} == {"small", "accurate"}

    slower = point(
        "slower",
        parts=12,
        faces=1000,
        error=0.04,
        fingerprint="same",
        elapsed=5.0,
    )
    faster = point(
        "faster",
        parts=12,
        faces=1000,
        error=0.04,
        fingerprint="same",
        elapsed=2.0,
    )
    unique, duplicates = deduplicate([slower, faster])
    assert [item["id"] for item in unique] == ["faster"]
    assert len(duplicates) == 1
    print("CoACD expanded MCTS report PASS")


if __name__ == "__main__":
    main()
