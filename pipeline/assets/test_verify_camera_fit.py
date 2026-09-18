#!/usr/bin/env python3
"""H1a-3 B1: the probe camera scales with the object, and K=0 is a no-op."""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from _modpath import setup as _modpath_setup; _modpath_setup()

import mujoco

import verify_ycb_mjwarp as V


def _model(half_size: float):
    xml = f"""<mujoco>
  <worldbody>
    <geom name="_floor" type="plane" size="2 2 0.1"/>
    <camera name="probe" pos="0.45 -0.45 0.35"/>
    <body name="obj" pos="0 0 0.1">
      <freejoint/>
      <geom name="obj_vis" type="box" size="{half_size} {half_size} {half_size}"
            group="1"/>
    </body>
  </worldbody>
</mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def test_k_zero_leaves_the_camera_bit_identical():
    model, data = _model(0.02)
    before = np.array(model.cam_pos[0], dtype=float).copy()
    info = V.fit_probe_camera(model, data, "obj", 0.0)
    assert info == {}
    assert np.array_equal(before, np.array(model.cam_pos[0], dtype=float))


def _centre_and_diag(model, data):
    """The same AABB the implementation should be using, computed independently."""
    lo = np.full(3, np.inf)
    hi = np.full(3, -np.inf)
    for gid in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid)
        if name == "_floor":
            continue
        pos = np.asarray(data.geom_xpos[gid], dtype=float)
        r = float(model.geom_rbound[gid])
        lo = np.minimum(lo, pos - r)
        hi = np.maximum(hi, pos + r)
    return 0.5 * (lo + hi), float(np.linalg.norm(hi - lo))


def test_distance_ratio_tracks_the_diagonal_ratio():
    small, small_data = _model(0.02)
    large, large_data = _model(0.2)
    info_small = V.fit_probe_camera(small, small_data, "obj", 4.0)
    info_large = V.fit_probe_camera(large, large_data, "obj", 4.0)
    centre_small, diag_small = _centre_and_diag(small, small_data)
    centre_large, diag_large = _centre_and_diag(large, large_data)
    dist_small = np.linalg.norm(np.array(info_small["camera_fit_p_new"]) - centre_small)
    dist_large = np.linalg.norm(np.array(info_large["camera_fit_p_new"]) - centre_large)
    assert np.isclose(info_small["camera_fit_diag"], diag_small, rtol=1e-9)
    assert np.isclose(info_large["camera_fit_diag"], diag_large, rtol=1e-9)
    assert np.isclose(diag_large / diag_small, 10.0, rtol=1e-3)
    assert np.isclose(dist_large / dist_small, 10.0, rtol=1e-3)


def test_direction_is_unchanged_and_it_did_move():
    model, data = _model(0.02)
    info = V.fit_probe_camera(model, data, "obj", 4.0)
    centre, diag = _centre_and_diag(model, data)
    p0 = np.array(info["camera_fit_p0"])
    p_new = np.array(info["camera_fit_p_new"])
    u0 = (p0 - centre) / np.linalg.norm(p0 - centre)
    u1 = (p_new - centre) / np.linalg.norm(p_new - centre)
    assert np.allclose(u0, u1, atol=1e-9)
    assert np.isclose(np.linalg.norm(p_new - centre), 4.0 * diag, rtol=1e-9)
    assert not np.allclose(p0, p_new)
