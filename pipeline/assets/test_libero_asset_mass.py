#!/usr/bin/env python3
"""The visual-geom mass rule, on models small enough to reason about by hand.

The rule was found because three shipped asset packages recorded a mass 2x to
8x heavier than the benchmark scene simulates, and the grasp harness reads that
mass out of the package MJCF.  These tests pin the rule itself; the agreement
with real LIBERO scenes is measured on the box and recorded in the W6 round,
because it needs LIBERO and a compiled task scene.
"""
from __future__ import annotations

import os
import sys
import xml.etree.ElementTree as ET

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _modpath import setup as _setup  # noqa: E402

_setup()

from libero_asset_mass import (  # noqa: E402
    absolutise_asset_dirs, simulated_mass_kg, strip_visual_mass)

mujoco = pytest.importorskip("mujoco")

# One visual box and one collision box, same size, same density.  The scene
# simulates only the collision one, so the rule must halve this model.
_TWO_BOXES = """<mujoco model="two_boxes">
  <worldbody>
    <body name="object">
      <geom name="vis" type="box" size="0.05 0.05 0.05" density="100"
            contype="0" conaffinity="0" group="1"/>
      <geom name="col" type="box" size="0.05 0.05 0.05" density="100" group="0"/>
    </body>
  </worldbody>
</mujoco>
"""

# A geom that declares nothing collides by MuJoCo's defaults, so it must keep
# its mass -- the rule must not key off `group`, nor off the absence of contype.
_IMPLICIT_COLLIDER = """<mujoco model="implicit">
  <worldbody>
    <body name="object">
      <geom name="plain" type="box" size="0.05 0.05 0.05" density="100"/>
    </body>
  </worldbody>
</mujoco>
"""

# contype=0 alone still collides (it can be an affinity target), so it keeps its
# mass.  This is the case a naive `contype == "0"` check gets wrong.
_HALF_VISUAL = """<mujoco model="half">
  <worldbody>
    <body name="object">
      <geom name="one_sided" type="box" size="0.05 0.05 0.05" density="100"
            contype="0" conaffinity="1"/>
    </body>
  </worldbody>
</mujoco>
"""

_TETRA_OBJ = (
    "v 0 0 0\nv 0.1 0 0\nv 0 0.1 0\nv 0 0 0.1\n"
    "f 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n"
)


def _write(tmp_path, text, name="asset.xml"):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def test_visual_geom_contributes_nothing_to_the_simulated_mass(tmp_path):
    out = simulated_mass_kg(_write(tmp_path, _TWO_BOXES))
    solid = 100.0 * (0.1 ** 3)
    assert out["mass_kg"] == pytest.approx(solid, rel=1e-9)
    assert out["standalone_mass_kg"] == pytest.approx(2 * solid, rel=1e-9)
    assert out["ratio_standalone_over_simulated"] == pytest.approx(2.0, rel=1e-9)
    assert out["visual_geoms_stripped"] == ["vis"]


def test_a_geom_that_declares_nothing_keeps_its_mass(tmp_path):
    out = simulated_mass_kg(_write(tmp_path, _IMPLICIT_COLLIDER))
    assert out["mass_kg"] == pytest.approx(out["standalone_mass_kg"], rel=1e-12)
    assert out["visual_geoms_stripped"] == []


def test_contype_zero_alone_is_not_visual(tmp_path):
    """conaffinity=1 still collides, so the geom keeps its mass."""
    out = simulated_mass_kg(_write(tmp_path, _HALF_VISUAL))
    assert out["mass_kg"] == pytest.approx(out["standalone_mass_kg"], rel=1e-12)
    assert out["visual_geoms_stripped"] == []


def test_inertia_comes_from_the_stripped_model(tmp_path):
    """A visual mesh is distributed differently from the collision primitives,
    so taking inertia from the standalone compile is wrong by its own factor."""
    xml = """<mujoco model="offset">
      <worldbody>
        <body name="object">
          <geom name="vis" type="box" size="0.2 0.01 0.01" density="100"
                contype="0" conaffinity="0"/>
          <geom name="col" type="box" size="0.01 0.01 0.01" density="100"/>
        </body>
      </worldbody>
    </mujoco>
    """
    out = simulated_mass_kg(_write(tmp_path, xml))
    standalone = mujoco.MjModel.from_xml_path(str(_write(tmp_path, xml, "again.xml")))
    assert standalone.body_inertia[1][1] > 5 * out["inertia_diag"][1]


def test_the_source_tree_is_not_written_to(tmp_path):
    """The import stage promises never to write to the source tree; a probe that
    drops a temp XML beside the original quietly breaks that promise."""
    p = _write(tmp_path, _TWO_BOXES)
    simulated_mass_kg(p)
    assert sorted(x.name for x in tmp_path.iterdir()) == ["asset.xml"]


def test_a_referenced_mesh_still_compiles_through_the_bundle(tmp_path):
    (tmp_path / "part.obj").write_text(_TETRA_OBJ, encoding="utf-8")
    xml = """<mujoco model="withmesh">
      <asset><mesh name="m" file="part.obj"/></asset>
      <worldbody><body name="object">
        <geom name="vis" type="mesh" mesh="m" density="100" contype="0" conaffinity="0"/>
        <geom name="col" type="box" size="0.05 0.05 0.05" density="100"/>
      </body></worldbody>
    </mujoco>
    """
    out = simulated_mass_kg(_write(tmp_path, xml))
    assert out["visual_geoms_stripped"] == ["vis"]
    assert out["mass_kg"] == pytest.approx(100.0 * 0.1 ** 3, rel=1e-9)
    assert out["standalone_mass_kg"] > out["mass_kg"]


def test_a_meshdir_prefixed_file_still_resolves(tmp_path):
    """The stripped model compiles from a temp directory, so a relative meshdir
    has to be made absolute or the meshes are looked for beside the temp file."""
    (tmp_path / "meshes").mkdir()
    (tmp_path / "meshes" / "part.obj").write_text(_TETRA_OBJ, encoding="utf-8")
    xml = """<mujoco model="withdir">
      <compiler meshdir="meshes"/>
      <asset><mesh name="m" file="part.obj"/></asset>
      <worldbody><body name="object">
        <geom name="col" type="mesh" mesh="m" density="100"/>
      </body></worldbody>
    </mujoco>
    """
    out = simulated_mass_kg(_write(tmp_path, xml))
    assert out["mass_kg"] == pytest.approx(out["standalone_mass_kg"], rel=1e-12)
    assert "meshdir" in out["compiler_dirs_absolutised"]


def test_two_files_sharing_a_basename_both_survive(tmp_path):
    """bbq_sauce names two different files `bbq_sauce_vis.msh`; MuJoCo's
    in-memory assets dict refuses that, which is why this compiles on disk."""
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "a" / "part.obj").write_text(_TETRA_OBJ, encoding="utf-8")
    (tmp_path / "b" / "part.obj").write_text(
        _TETRA_OBJ.replace("0.1", "0.2"), encoding="utf-8")
    xml = """<mujoco model="dupbase">
      <asset>
        <mesh name="m1" file="a/part.obj"/>
        <mesh name="m2" file="b/part.obj"/>
      </asset>
      <worldbody><body name="object">
        <geom name="col1" type="mesh" mesh="m1" density="100"/>
        <geom name="vis2" type="mesh" mesh="m2" density="100"
              contype="0" conaffinity="0"/>
      </body></worldbody>
    </mujoco>
    """
    out = simulated_mass_kg(_write(tmp_path, xml))
    assert out["visual_geoms_stripped"] == ["vis2"]
    assert 0 < out["mass_kg"] < out["standalone_mass_kg"]


def test_absolutise_adds_a_compiler_when_the_xml_has_none(tmp_path):
    tree = ET.ElementTree(ET.fromstring(_TWO_BOXES))
    touched = absolutise_asset_dirs(tree, tmp_path)
    comp = tree.getroot().find("compiler")
    assert comp is not None and "meshdir" in touched
    assert comp.get("meshdir") == str(tmp_path.resolve())
    assert comp.get("assetdir") is None  # only rewritten when the XML uses it


def test_strip_reports_unnamed_geoms_too():
    tree = ET.ElementTree(ET.fromstring(_TWO_BOXES.replace(' name="vis"', "")))
    _, stripped = strip_visual_mass(tree)
    assert len(stripped) == 1 and "type=box" in stripped[0]
