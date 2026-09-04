#!/usr/bin/env python3
"""Fast pure-function checks for the CoACD qualification autopilot."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from coacd_hull_cap_autopilot import (
    asset_xml,
    bddl_instances,
    bench_command,
    collision_body_names,
    dynamic_dominates,
    expert_command,
    graph_command,
)


def candidate(name: str, parts: int, faces: int, error: float, speed: float) -> dict:
    return {
        "candidate_slug": name,
        "part_count": parts,
        "output_faces": faces,
        "sampled_symmetric_hausdorff_normalized": error,
        "throughput_ratio": speed,
    }


def main() -> None:
    text = """
    (:objects
      akita_black_bowl_1 akita_black_bowl_2 - akita_black_bowl
      plate_1 - plate
    )
    """
    assert bddl_instances(text, "akita_black_bowl") == [
        "akita_black_bowl_1",
        "akita_black_bowl_2",
    ]
    assert bddl_instances(text, "plate") == ["plate_1"]
    region_only = "(:target bowl_drainer_1)"
    assert bddl_instances(region_only, "bowl_drainer") == ["bowl_drainer_1"]
    assert collision_body_names(
        {
            1: "akita_black_bowl_1_main",
            2: "akita_black_bowl_2_main",
            3: "plate_1_main",
            4: "akita_black_bowl_1_visual",
        },
        {1, 2, 3},
        ["akita_black_bowl_1", "akita_black_bowl_2"],
    ) == ["akita_black_bowl_1_main", "akita_black_bowl_2_main"]
    first = candidate("first", 10, 900, 0.04, 1.2)
    second = candidate("second", 12, 1000, 0.05, 1.1)
    quality = candidate("quality", 20, 1800, 0.01, 1.0)
    assert dynamic_dominates(first, second)
    assert not dynamic_dominates(first, quality)

    args = SimpleNamespace(
        runtime_python=Path("/runtime/bin/python"),
        repo_root=Path("/repo"),
        demo_ids="0,1,2,3,4",
        worlds=8,
        bench_worlds=1024,
        bench_steps=100,
        bench_repeats=5,
        con=1024,
        jac=1600,
        mjwarp_compatibility="strict",
    )
    assignment = {
        "suite": "libero_object",
        "task_id": 0,
        "dataset": "/data/demo.hdf5",
        "runtime_collision_bodies": ["simple_rack_1_main"],
    }
    record = {
        "asset": "simple_rack",
        "artifact": "/artifacts/simple_rack/t0.005",
    }
    commands = (
        expert_command(args, assignment, record, (0.0, 0.0, 0.0)),
        bench_command(args, assignment, record, (0.0, 0.0, 0.0)),
        graph_command(args, assignment, record, (0.0, 0.0, 0.0)),
    )
    for command in commands:
        assert "--coacd_output" in command
        assert "--coacd_bodies" in command
        assert "--coacd_asset" not in command

    repo_root = Path(__file__).resolve().parents[1]
    selected = asset_xml(
        repo_root,
        "black_book",
        {
            "category": "turbosquid_objects",
            "xml_sha256": "dd50260bf3fe93abd3d4694403082b4025409ab0ee1590d8a73bd00c8a804b83",
        },
    )
    assert "turbosquid_objects" in selected.parts
    print("CoACD qualification autopilot PASS")


if __name__ == "__main__":
    main()
