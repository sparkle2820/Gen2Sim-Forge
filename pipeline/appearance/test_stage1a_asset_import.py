#!/usr/bin/env python3
"""Stage1 A import/camera/conditioning contracts, CPU-only and fast.

These pin the three defects that the first A_CPU run actually hit, so a
regression fails here instead of in a render session:

1. the toaster wrapper must compile standalone and reproduce the inventory's
   candidate geometry_hash (the identity bridge),
2. camera-plan c2w matrices must be genuine MuJoCo/OpenGL look-at poses -- the
   look-at target projects to the image centre, columns are camera axes (the
   row-vs-column bug rendered an empty scene),
3. condition XMLs keep only their defining surface, so the segmentation buffer
   cannot be occluded by hidden geoms.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

# Walk up to `pipeline/` by name, not by a fixed dirname() count: the
# 2026-09-04 split moved modules a level deeper and broke every hardcoded-depth
# bootstrap silently.  Pinned by `meta/test_modpath_bootstrap.py`.
_p = os.path.abspath(__file__)
while os.path.basename(_p) != "pipeline" and _p != "/":
    _p = os.path.dirname(_p)
sys.path.insert(0, _p)
from _modpath import setup as _modpath_setup  # noqa: E402

_modpath_setup()

import mujoco  # noqa: E402

INVENTORY = Path(
    "/home/sparkle1128/Desktop/notes/GEN2SIM2REAL_STAGE1_PLAN_2026-09-05/asset-inventory.json"
)


@pytest.mark.skipif(
    not INVENTORY.is_file(), reason="planning inventory not on this machine"
)
def test_toaster_wrapper_compiles_and_bridges_inventory(tmp_path):
    """The A06 wrapper stands alone, compiles, and keeps the source geometry.

    The wrapper is the only new MJCF in the A batch: kitchen.xml cannot be the
    unit of import (it is a whole room), and the plan requires a single-object
    wrapper with the original placement recorded as provenance.
    """
    import stage1a_asset_import as imp

    wrapper = imp.build_toaster_wrapper(tmp_path)
    model = mujoco.MjModel.from_xml_path(str(wrapper))
    assert model.ngeom == 2, "wrapper carries exactly visual mesh + collision box"
    assert model.nsite == 1 and model.njnt == 0

    canon = imp.canonical_mesh_body_local(model)
    inventory = json.loads(INVENTORY.read_text(encoding="utf-8"))
    a06 = next(a for a in inventory["assets"] if a["id"] == "A06")
    assert canon["provenance"]["face_count"] == a06["source_triangles"] == 4331
    # pose/scale-invariant hash must equal the planning candidate: the wrapper
    # did not move, rescale or retessellate the source geometry
    from asset_registry import geometry_hash

    assert geometry_hash(canon["vertices"]) == a06["candidate_geometry_hash"]


def test_camera_plan_lookat_reprojection_is_centred():
    """Every planned camera is a real MuJoCo look-at pose.

    The first implementation stored camera axes as matrix ROWS; the compiled
    cameras then pointed away from the object and every render came back empty.
    Column convention is pinned here by reprojecting the orbit target: it must
    land exactly on the principal point for all cameras, poles included.
    """
    import stage1a_camera_plan as plan

    bbox_min, bbox_max = np.array([-0.05, -0.02, -0.04]), np.array([0.05, 0.02, 0.04])
    camera_plan = plan.build_camera_plan(bbox_min, bbox_max)
    assert camera_plan["counts"] == {"train": 72, "dev": 12, "test": 32}

    centre = np.array(camera_plan["bbox_center_m"])
    for cam in camera_plan["cameras"]:
        c2w = np.array(cam["T_world_camera"])
        R = c2w[:3, :3]
        # columns are unit camera axes: right, up, -forward (right-handed)
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-9)
        assert abs(np.linalg.det(R) - 1.0) < 1e-9
        t_cam = R.T @ (centre - c2w[:3, 3])
        assert t_cam[2] < 0, "target must lie along the camera's -Z view axis"
        f = cam["focal_px"]
        px = cam["width"] / 2 + f * (t_cam[0] / -t_cam[2])
        py = cam["height"] / 2 - f * (t_cam[1] / -t_cam[2])
        assert abs(px - cam["width"] / 2) < 0.5 and abs(py - cam["height"] / 2) < 0.5


def test_condition_xml_keeps_only_its_defining_surface(tmp_path):
    """gref/coll XMLs carry no hidden opposite-surface geoms.

    Transparent-but-present geoms still claim pixels in MuJoCo's segmentation
    buffer, which would corrupt the masks; each condition XML therefore keeps
    only the geoms that define its surface, and this pins that.
    """
    import stage1a_conditioning as cond

    mjcf = Path(
        "/home/sparkle1128/openvla-oft/LIBERO/libero/libero/assets/"
        "stable_hope_objects/cream_cheese/cream_cheese.xml"
    )
    if not mjcf.is_file():
        pytest.skip("LIBERO asset tree not on this machine")
    cameras = [{
        "camera_index": 0, "width": 512, "height": 512,
        "vertical_fov_degrees": 45.0, "near_m": 0.005, "far_m": 10.0,
        "T_world_camera": [
            [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.3],
            [0.0, 0.0, 0.0, 1.0],
        ],
        "focal_px": 618.4052766895942,
    }]
    for condition, expect_mesh_geoms in (("gref", 1), ("coll", 0)):
        out = tmp_path / condition / "model.xml"
        cond.make_condition_xml(mjcf, condition, cameras, out)
        model = mujoco.MjModel.from_xml_path(str(out))
        n_mesh = sum(
            1 for g in range(model.ngeom)
            if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
        )
        assert n_mesh == expect_mesh_geoms, condition
        assert model.ncam == 1
    # camera injection must reproduce the plan pose exactly
    out = tmp_path / "gref" / "model.xml"
    model = mujoco.MjModel.from_xml_path(str(out))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    c2w = np.eye(4)
    c2w[:3, :3] = data.cam_xmat[0].reshape(3, 3)
    c2w[:3, 3] = data.cam_xpos[0]
    assert np.allclose(c2w, np.array(cameras[0]["T_world_camera"]), atol=1e-9)
