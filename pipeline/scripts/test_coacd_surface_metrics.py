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

    known_answer_gap()


def known_answer_gap() -> None:
    """A distance the test can compute by hand, not just "should be zero".

    Every assertion above is a zero-check: the candidate exactly tiles the
    source, so the answer is 0 no matter what the metric does. A uniform scale
    error, a metre/millimetre mixup, or a function that always returns 0 all
    pass. This case pins an actual magnitude.

    Geometry: source is a cube of half-extent 1.0; the candidate is a concentric
    cube of half-extent 0.8. Both directions are analytic --

      gap   (source surface -> candidate surface): worst at a source corner
             (1,1,1); nearest candidate point is its corner (0.8,0.8,0.8)
             => sqrt(3) * 0.2 = 0.34641
      bulge (candidate surface -> source surface): worst is a flat 0.2 --
             from any candidate point the nearest source face is 0.2 away
             (e.g. (0.8,0.8,0.8) -> (1,0.8,0.8))

    so the symmetric Hausdorff is 0.34641. Box corners are included in the
    sample set (vertex_samples), so the extremum is actually hit; the tolerance
    only covers surface-sampling discreteness, not a wrong scale.
    """
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        source = trimesh.creation.box(extents=(2.0, 2.0, 2.0))
        source_path = root / "source.obj"
        source.export(source_path)

        artifact = root / "artifact"
        asset = artifact / "assets" / "shrunk_box"
        asset.mkdir(parents=True)
        trimesh.creation.box(extents=(1.6, 1.6, 1.6)).export(asset / "part_000.obj")
        (artifact / "index.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "assets": [
                        {
                            "asset": "shrunk_box",
                            "part_count": 1,
                            "parts": [{"file": "part_000.obj"}],
                        }
                    ],
                }
            )
        )

        result = measure_surface_hausdorff(
            source_path,
            artifact,
            scale=(1.0, 1.0, 1.0),
            surface_samples=20000,
            vertex_samples=2000,
            seed=7,
        )
        expected = float(np.sqrt(3.0) * 0.2)
        got = result["sampled_symmetric_hausdorff"]
        assert abs(got - expected) < 0.02 * expected, (
            f"symmetric Hausdorff should be {expected:.5f} for a half-extent 1.0 cube "
            f"against a concentric half-extent 0.8 cube, got {got:.5f}. A value near "
            f"0 means distances are not being computed; a value off by a round factor "
            f"means a unit or scale bug."
        )
        print(f"CoACD known-answer Hausdorff PASS (expected {expected:.5f}, got {got:.5f})")


if __name__ == "__main__":
    main()
