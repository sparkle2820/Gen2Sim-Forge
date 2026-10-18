#!/usr/bin/env python3
"""Pose rules for generated meshes, on shapes whose correct answer is known.

The rules replaced a bbox-sorting heuristic that turned a plate upside down and laid
a mug on its side (decision.md §52).  Each test builds the ground truth first --
a mesh rotated by a known yaw, a shape with no yaw at all -- so a pass means the
rule recovered it, not that it agreed with itself.  Real trimesh/scipy are used:
the registration is a numerical search whose failure modes live in those libraries.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _modpath import setup as _setup  # noqa: E402

_setup()

trimesh = pytest.importorskip("trimesh")
pytest.importorskip("scipy")

import gen_asset_pose as P  # noqa: E402


def _mug(z_up=True):
    body = trimesh.creation.cylinder(radius=0.3, height=1.0, sections=32)
    tab = trimesh.creation.box(extents=(0.25, 0.1, 0.4)); tab.apply_translation((0.4, 0, 0.1))
    m = trimesh.util.concatenate([body, tab])
    if not z_up:
        m.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, (1, 0, 0)))
    return m


def test_camera_yaw_matches_the_three_measured_azimuths():
    # §61: az035 -> 270 (15 objects), az125 -> 0 (two mugs), az215 -> 90 (book candidate)
    assert [P.camera_yaw_deg(a) for a in (35, 125, 215)] == [270.0, 0.0, 90.0]


def test_upright_turns_image_up_into_z():
    m = P.upright(_mug(z_up=False), "hunyuan3d-2.1")
    assert int(np.argmax(m.extents)) == 2          # the 1.0-tall axis is z again
    with pytest.raises(KeyError):
        P.upright(_mug(), "unmeasured-generator")


def test_register_pose_recovers_a_known_yaw():
    src = _mug()
    ref = src.copy()
    ref.apply_transform(trimesh.transformations.rotation_matrix(np.radians(90), (0, 0, 1)))
    ref.apply_scale(0.1)                            # reference lives in other units
    reg = P.register_pose(src, ref)
    assert min(abs(reg.yaw - 90), 360 - abs(reg.yaw - 90)) <= 5
    assert not reg.flat and reg.score < reg.worst


def test_symmetric_shape_is_flagged_flat():
    cyl = trimesh.creation.cylinder(radius=0.3, height=1.0, sections=64)
    assert P.register_pose(cyl, cyl.copy()).flat


def test_decimate_refuses_to_drop_uvs():
    m = trimesh.creation.icosphere(subdivisions=3)
    m.visual = trimesh.visual.TextureVisuals(uv=np.random.default_rng(0).random((len(m.vertices), 2)))
    assert P.has_uv(m)
    with pytest.raises(ValueError, match="drops UVs"):
        P.decimate(m, max_faces=100)
    assert P.decimate(m, max_faces=None) is m      # under budget / no budget: untouched


def test_fit_into_box_is_uniform_and_inside():
    m = P.fit_into_box(_mug(), extents=(1.0, 1.0, 1.0), center=(0, 0, 0))
    assert np.all(m.extents <= 1.0 + 1e-9) and np.isclose(m.extents.max(), 1.0)
