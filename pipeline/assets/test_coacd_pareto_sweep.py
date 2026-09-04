#!/usr/bin/env python3
"""Focused checks for CoACD qualification helpers."""

from __future__ import annotations

import tempfile
from pathlib import Path

from coacd_pareto_sweep import (
    collision_support_z,
    expanded_plan,
    expert_record_passes,
    geometry_fingerprint,
)


def main() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        mjcf = root / "missing_visual_assets.xml"
        mjcf.write_text(
            """<mujoco model="support-fallback">
  <asset>
    <texture name="missing_texture" type="2d" file="missing.png"/>
    <material name="visual_material" texture="missing_texture"/>
    <mesh name="missing_mesh" file="missing.obj"/>
  </asset>
  <worldbody>
    <body name="object">
      <geom type="mesh" mesh="missing_mesh" material="visual_material"
            group="1" contype="0" conaffinity="0"/>
      <geom type="box" group="0" pos="0 0 0.3" size="0.1 0.2 0.25"/>
    </body>
  </worldbody>
</mujoco>
"""
        )
        support = collision_support_z(mjcf, "object", 0)
        assert abs(support - 0.05) < 1e-12, support

        first = root / "first"
        second = root / "second"
        different = root / "different"
        for artifact, hashes in (
            (first, ["a" * 64, "b" * 64]),
            (second, ["b" * 64, "a" * 64]),
            (different, ["a" * 64, "c" * 64]),
        ):
            artifact.mkdir()
            (artifact / "index.json").write_text(
                '{"assets":[{"parts":['
                + ",".join(f'{{"sha256":"{value}"}}' for value in hashes)
                + "]}]}\n"
            )
        assert geometry_fingerprint({"artifact": str(first)}) == geometry_fingerprint(
            {"artifact": str(second)}
        )
        assert geometry_fingerprint({"artifact": str(first)}) != geometry_fingerprint(
            {"artifact": str(different)}
        )

        plan = expanded_plan()
        assert plan
        assert max(record["nodes"] for record in plan) <= 50
        assert {record["depth"] for record in plan} == {5}
        assert {record["iterations"] for record in plan} == {250}

        assert expert_record_passes(
            {"success_worlds": 35, "world_trials": 40}, 0.875
        )
        assert not expert_record_passes(
            {"success_worlds": 34, "world_trials": 40}, 0.875
        )

    print("coacd pareto sweep helpers PASS")


if __name__ == "__main__":
    main()
