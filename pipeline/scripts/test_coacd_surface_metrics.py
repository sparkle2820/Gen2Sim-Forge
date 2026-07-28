#!/usr/bin/env python3
"""Synthetic regression checks for CoACD surface Hausdorff metrics."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import trimesh

from coacd_surface_metrics import measure_surface_hausdorff


def main() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        source = trimesh.creation.box(extents=(2.0, 2.0, 2.0))
        source_path = root / "source.obj"
        source.export(source_path)

        artifact = root / "artifact"
        asset = artifact / "assets" / "split_box"
        asset.mkdir(parents=True)
        parts = []
        for index, x in enumerate((-0.5, 0.5)):
            transform = np.eye(4)
            transform[0, 3] = x
            part = trimesh.creation.box(
                extents=(1.0, 2.0, 2.0), transform=transform
            )
            filename = f"part_{index:03d}.obj"
            part.export(asset / filename)
            parts.append({"file": filename})
        (artifact / "index.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "assets": [
                        {
                            "asset": "split_box",
                            "part_count": 2,
                            "parts": parts,
                        }
                    ],
                }
            )
        )

        result = measure_surface_hausdorff(
            source_path,
            artifact,
            scale=(1.0, 1.0, 1.0),
            surface_samples=1000,
            vertex_samples=100,
            seed=7,
        )
        assert result["candidate_exterior"]["internal_or_shared_faces_removed"] == 4
        assert result["sampled_symmetric_hausdorff"] < 1e-10, result
        print("CoACD sampled surface Hausdorff metrics PASS")


if __name__ == "__main__":
    main()
