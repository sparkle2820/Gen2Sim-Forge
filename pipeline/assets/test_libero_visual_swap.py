#!/usr/bin/env python3
"""Swapping a generated mesh into a two-part, mixed-scale LIBERO object.

Every assertion here is a bug the Gen2Sim2Real round shipped once (decision.md
§48, §58, §61): each visual part getting its own copy of the whole mesh, texcoords
written in OBJ orientation, the texture going onto the wrong material, a flat-colour
material leaving the asset untextured, mass changing with the collision hulls.  The
object is written with the real ``.msh`` writer and loaded by real MuJoCo, because
the failures were in exactly those two places.
"""
from __future__ import annotations

import os
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _modpath import setup as _setup  # noqa: E402

_setup()

trimesh = pytest.importorskip("trimesh")
pytest.importorskip("scipy")
pytest.importorskip("PIL")

import libero_visual_swap as VS  # noqa: E402
from libero_msh import read_msh  # noqa: E402
from synthetic_libero_object import build_object, build_source  # noqa: E402


@pytest.fixture
def swapped(tmp_path):
    xml = build_object(tmp_path)
    ref_before = VS.reference_visual(xml)
    obj, png = build_source(tmp_path)
    rec = VS.replace_object_visual(xml, obj, generator="hunyuan3d-2.1", backup_dir=tmp_path / "bk")
    return xml, obj, png, rec, ref_before


def test_multi_part_object_is_written_once(swapped):
    xml, _, _, rec, _ = swapped
    root = ET.parse(xml).getroot()
    vis = [g for g in root.iter("geom") if g.get("group") == "1"]
    assert rec.n_parts == 2 and rec.removed_geoms == ["label_vis"]
    assert [g.get("mesh") for g in vis] == ["body_vis"]


def test_written_mesh_fits_the_union_of_parts_in_first_part_units(swapped):
    xml, _, _, _, ref = swapped
    V = np.asarray(read_msh(xml.parent / "visual" / "body_vis.msh")["vert"], float)
    lo, hi = ref.bounds
    assert np.all(V.min(0) >= lo - 1e-5) and np.all(V.max(0) <= hi + 1e-5)
    # the label part (scale 0.505, x up to 0.085 in its own units) was converted into
    # the body's 0.5 units: 0.085 * 0.505 / 0.5, not 0.085
    assert np.isclose(ref.bounds[1][0], 0.085 * 1.01, atol=1e-6)


def test_texcoords_are_flipped_to_msh_convention(swapped):
    xml, obj, _, _, _ = swapped
    src = trimesh.load(obj, force="mesh", process=False)
    uv = np.asarray(read_msh(xml.parent / "visual" / "body_vis.msh")["uv"], float)
    assert uv.shape == np.asarray(src.visual.uv).shape
    assert np.allclose(uv[:, 0], src.visual.uv[:, 0], atol=1e-6)
    assert np.allclose(uv[:, 1], 1.0 - src.visual.uv[:, 1], atol=1e-6)


def test_flat_colour_material_borrows_the_freed_texture_slot(swapped):
    from PIL import Image

    xml, _, png, rec, _ = swapped
    rec = VS.swap_texture(xml, png, rec, backup_dir=xml.parent.parent / "bk")
    root = ET.parse(xml).getroot()
    body = next(m for m in root.iter("material") if m.get("name") == "body_mat")
    assert rec.texture_swapped and rec.texture_slot_borrowed == "tex-label"
    assert body.get("texture") == "tex-label" and body.get("rgba") == "1 1 1 1"
    got = np.asarray(Image.open(xml.parent / "label.png").convert("RGB"))
    assert tuple(got[0, 0]) == (200, 30, 30)


def test_textured_source_without_uv_is_refused(tmp_path):
    xml = build_object(tmp_path)
    bare = trimesh.creation.box(extents=(0.3, 1.0, 0.3))
    bare.export(tmp_path / "bare.obj")
    with pytest.raises(ValueError, match="no per-vertex UV"):
        VS.replace_object_visual(xml, tmp_path / "bare.obj", generator="hunyuan3d-2.1")


def test_single_scale_reference_is_bit_identical(tmp_path):
    xml = build_object(tmp_path)
    txt = xml.read_text().replace('scale="0.505 0.505 0.505"', 'scale="0.5 0.5 0.5"')
    xml.write_text(txt)
    ref = VS.reference_visual(xml)
    a = read_msh(xml.parent / "visual" / "body_vis.msh")["vert"]
    b = read_msh(xml.parent / "visual" / "label_vis.msh")["vert"]
    assert np.array_equal(np.asarray(ref.vertices), np.vstack([a, b]).astype(float))


def test_swapped_object_compiles_and_mass_pins(swapped):
    mujoco = pytest.importorskip("mujoco")
    from libero_asset_mass import simulated_mass_kg

    xml, _, png, rec, _ = swapped
    VS.swap_texture(xml, png, rec)
    mujoco.MjModel.from_xml_path(str(xml))
    target = 0.5 * simulated_mass_kg(xml)["mass_kg"]
    assert abs(VS.pin_mass(xml, target) / target - 1) < 1e-3
