#!/usr/bin/env python3
"""Unit checks for MJCF visual/collision group accounting."""

from __future__ import annotations

import mujoco
import numpy as np

from mjcf_collision_audit import (
    audit_model,
    geomgroup_mask,
    set_data_from_flattened_state,
)


XML = """
<mujoco model="audit_test">
  <worldbody>
    <body name="object">
      <geom name="collision_box" type="box" size=".1 .1 .1"
            group="0" contype="1" conaffinity="1"/>
      <geom name="visual_sphere" type="sphere" size=".1"
            group="1" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
</mujoco>
"""


def main() -> None:
    model = mujoco.MjModel.from_xml_string(XML)
    report = audit_model(model)
    assert report["summary"]["ngeom"] == 2
    assert report["summary"]["collision_geoms"] == 1
    assert report["groups"]["0"]["geoms"] == 1
    assert report["groups"]["1"]["geoms"] == 1
    object_record = next(item for item in report["bodies"] if item["body"] == "object")
    assert object_record["collision_geoms"] == 1
    assert object_record["visual_geoms"] == 1
    assert not report["warnings"]

    data = mujoco.MjData(model)
    state = np.concatenate(
        ([0.25], np.linspace(0.01, 0.01 * model.nq, model.nq), np.zeros(model.nv))
    )
    set_data_from_flattened_state(model, data, state)
    assert data.time == 0.25
    np.testing.assert_allclose(data.qpos, state[1 : 1 + model.nq])
    np.testing.assert_allclose(data.qvel, state[1 + model.nq :])

    try:
        set_data_from_flattened_state(model, data, state[:-1])
    except ValueError as error:
        assert "too short" in str(error)
    else:
        raise AssertionError("short flattened state should fail")

    assert geomgroup_mask("collision", (0, 2), (1, 3)) == (1, 0, 1, 0, 0, 0)
    assert geomgroup_mask("visual", (0, 2), (1, 3)) == (0, 1, 0, 1, 0, 0)
    assert geomgroup_mask("overlay", (0, 2), (1, 3)) == (1, 1, 1, 1, 0, 0)
    print("MJCF collision audit PASS")


if __name__ == "__main__":
    main()
