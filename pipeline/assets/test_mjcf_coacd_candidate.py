#!/usr/bin/env python3
"""Functional check for non-destructive CoACD-to-MJCF candidate generation."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import trimesh

from coacd_asset_pipeline import sha256_file
from mjcf_coacd_candidate import apply_coacd_to_model_xml


def main() -> None:
    scripts = Path(__file__).parent
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        source_dir = root / "source"
        source_dir.mkdir()
        visual = source_dir / "visual.obj"
        trimesh.creation.box(extents=(0.1, 0.08, 0.04)).export(visual)
        source_mjcf = source_dir / "object.xml"
        source_mjcf.write_text(
            """<mujoco model="candidate_test">
  <asset><mesh name="visual" file="visual.obj"/></asset>
  <worldbody><body name="object">
    <geom name="visual" type="mesh" mesh="visual" group="1"
          contype="0" conaffinity="0"/>
    <geom name="collision_a" type="box" size=".05 .04 .02"
          group="0" density="100" friction=".9 .3 .1"/>
    <geom name="collision_b" type="box" size=".01 .01 .01"
          pos=".02 0 0" group="0" density="100" friction=".9 .3 .1"/>
  </body></worldbody>
</mujoco>
""",
            encoding="utf-8",
        )
        source_hash = sha256_file(source_mjcf)
        source_model = mujoco.MjModel.from_xml_path(str(source_mjcf))
        source_body = mujoco.mj_name2id(
            source_model, mujoco.mjtObj.mjOBJ_BODY, "object"
        )
        coacd_output = root / "coacd"
        subprocess.run(
            [
                sys.executable,
                str(scripts / "coacd_asset_pipeline.py"),
                "--input",
                str(visual),
                "--output-root",
                str(coacd_output),
                "--real-metric",
                "--threshold",
                "0.01",
                "--seed",
                "0",
            ],
            check=True,
        )

        candidate_root = root / "candidate"
        command = [
            sys.executable,
            str(scripts / "mjcf_coacd_candidate.py"),
            "--mjcf",
            str(source_mjcf),
            "--coacd-output",
            str(coacd_output),
            "--output-root",
            str(candidate_root),
            "--body",
            "object",
        ]
        subprocess.run(command, check=True)
        assert sha256_file(source_mjcf) == source_hash

        manifest = json.loads(
            (candidate_root / "candidate_manifest.json").read_text(encoding="utf-8")
        )
        assert manifest["removed_collision_geoms"] == 2
        assert manifest["added_collision_mesh_geoms"] >= 1
        candidate_mjcf = candidate_root / "object.xml"
        model = mujoco.MjModel.from_xml_path(str(candidate_mjcf))
        candidate_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "object")
        assert model.ngeom == 1 + manifest["added_collision_mesh_geoms"]
        assert manifest["compiled_inertia_frozen"] is True
        np.testing.assert_allclose(
            model.body_mass[candidate_body], source_model.body_mass[source_body]
        )
        np.testing.assert_allclose(
            model.body_inertia[candidate_body], source_model.body_inertia[source_body]
        )

        runtime_model, runtime_xml, runtime_stats = apply_coacd_to_model_xml(
            source_model,
            source_mjcf.read_text(encoding="utf-8"),
            coacd_output,
            ["object"],
            source_base_dir=source_dir,
            part_translation=(0.0, 0.0, 0.001),
        )
        runtime_body = mujoco.mj_name2id(
            runtime_model, mujoco.mjtObj.mjOBJ_BODY, "object"
        )
        assert runtime_xml.startswith("<mujoco")
        assert runtime_stats["removed_collision_geoms"] == 2
        assert runtime_stats["added_collision_mesh_geoms"] >= 1
        assert runtime_stats["body_inertial_max_delta"] == 0
        assert runtime_stats["part_translation"] == [0.0, 0.0, 0.001]
        np.testing.assert_allclose(
            runtime_model.body_mass[runtime_body], source_model.body_mass[source_body]
        )
        np.testing.assert_allclose(
            runtime_model.body_inertia[runtime_body], source_model.body_inertia[source_body]
        )

        tree = ET.parse(candidate_mjcf)
        geoms = tree.getroot().findall(".//body[@name='object']/geom")
        assert sum(geom.get("group", "0") == "0" for geom in geoms) == manifest[
            "added_collision_mesh_geoms"
        ]
        duplicate = subprocess.run(command, capture_output=True, text=True)
        assert duplicate.returncode != 0
        assert "refusing to overwrite" in (duplicate.stdout + duplicate.stderr)
    print("MJCF CoACD candidate PASS")


if __name__ == "__main__":
    main()
