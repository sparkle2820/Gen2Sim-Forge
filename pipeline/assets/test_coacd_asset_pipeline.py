#!/usr/bin/env python3
"""Fast functional checks for the non-destructive CoACD asset pipeline."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import trimesh


def main() -> None:
    script = Path(__file__).with_name("coacd_asset_pipeline.py")
    sys.path.insert(0, str(script.parent))
    from coacd_asset_pipeline import numerical_convexity_repair

    box = trimesh.creation.box(extents=(0.1, 0.08, 0.04))
    repaired, metrics = numerical_convexity_repair(box)
    assert repaired.is_watertight and repaired.is_convex
    assert metrics["accepted"] and not metrics["violations"]

    concave = trimesh.creation.icosphere(subdivisions=1, radius=0.05)
    concave.vertices[0] *= 0.35
    assert concave.is_watertight and not concave.is_convex
    try:
        numerical_convexity_repair(concave)
    except RuntimeError as exc:
        assert "exceeds limits" in str(exc)
    else:
        raise AssertionError("grossly concave mesh unexpectedly passed repair limits")

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        source = root / "box.obj"
        output = root / "processed"
        trimesh.creation.box(extents=(0.1, 0.08, 0.04)).export(source)

        command = [
            sys.executable,
            str(script),
            "--input",
            str(source),
            "--output-root",
            str(output),
            "--threshold",
            "0.01",
            "--real-metric",
            "--max-convex-hull",
            "8",
            "--seed",
            "0",
        ]
        subprocess.run(command, check=True)
        index = json.loads((output / "index.json").read_text(encoding="utf-8"))
        assert index["schema_version"] == 1
        assert index["coacd_version"]
        assert len(index["assets"]) == 1
        record = index["assets"][0]
        assert record["parameters"]["real_metric"] is True
        assert record["parameters"]["threshold"] == 0.01
        assert record["part_count"] >= 1
        assert record["source_sha256"]
        assert all(part["watertight"] for part in record["parts"])
        assert all(part["convex"] for part in record["parts"])
        asset_dir = output / "assets" / record["asset"]
        assert (asset_dir / "manifest.json").is_file()
        assert len(list(asset_dir.glob("part_*.obj"))) == record["part_count"]

        duplicate = subprocess.run(command, capture_output=True, text=True)
        assert duplicate.returncode != 0
        assert "refusing to overwrite" in (duplicate.stdout + duplicate.stderr)

        invalid_nodes_command = command.copy()
        output_index = invalid_nodes_command.index("--output-root") + 1
        invalid_nodes_command[output_index] = str(root / "invalid_nodes")
        invalid_nodes_command.extend(["--mcts-nodes", "50"])
        undocumented_nodes = subprocess.run(
            invalid_nodes_command,
            capture_output=True,
            text=True,
        )
        assert undocumented_nodes.returncode != 0
        assert "--allow-experimental-mcts-nodes" in (
            undocumented_nodes.stdout + undocumented_nodes.stderr
        )

        experimental_output = root / "experimental_nodes"
        experimental_command = command.copy()
        experimental_command[output_index] = str(experimental_output)
        experimental_command.extend(
            [
                "--mcts-nodes",
                "50",
                "--allow-experimental-mcts-nodes",
            ]
        )
        experimental = subprocess.run(
            experimental_command, capture_output=True, text=True, check=True
        )
        assert "treat this as an experimental parameter" in experimental.stderr
        experimental_index = json.loads(
            (experimental_output / "index.json").read_text(encoding="utf-8")
        )
        assert experimental_index["assets"][0]["parameters"]["mcts_nodes"] == 50
    print("coacd asset pipeline PASS")


if __name__ == "__main__":
    main()
