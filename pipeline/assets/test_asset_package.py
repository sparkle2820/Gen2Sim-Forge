#!/usr/bin/env python3
"""W1 acceptance: a package must reject every corrupted input the plan names.

"一次缺块、错资产、错误缩放必须使加载拒绝" -- a missing part, the wrong asset,
or a rescaled mesh must each make loading fail.  Content hashes give all three
at once, so these tests check the rejections rather than the hashing.
"""
import json
import os
import sys

import pytest

_p = os.path.abspath(__file__)
while os.path.basename(_p) != "pipeline":
    _parent = os.path.dirname(_p)
    if _parent == _p:
        raise RuntimeError("could not locate the pipeline/ root from %s" % __file__)
    _p = _parent
sys.path.insert(0, _p)
sys.path.insert(0, os.path.join(_p, "assets"))

from asset_package import (  # noqa: E402
    PackageError,
    build_package,
    hull_overlap_fraction,
    inertial_consistency,
    load_package,
    write_package,
)

IDENTITY = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
PROPS = {"mass_kg": 0.25, "friction": [1.0, 0.005, 0.0001],
         "source": "YCB measured mass, recorded in import_report.json"}


def make(tmp_path, hulls=2):
    mesh = tmp_path / "canonical.obj"
    mesh.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    mjcf = tmp_path / "asset.xml"
    mjcf.write_text("<mujoco/>\n")
    art = tmp_path / "gs.npz"
    art.write_bytes(b"not really an npz, only its bytes matter here")
    parts = []
    for i in range(hulls):
        p = tmp_path / ("part_%03d.obj" % i)
        p.write_text("v %d 0 0\n" % i)
        parts.append(p)
    manifest = build_package(
        "A01", mesh, mjcf, parts, PROPS, art, "direct_linear_rgb", IDENTITY,
        root=tmp_path)
    path = tmp_path / "package.json"
    write_package(path, manifest)
    return path, {"mesh": mesh, "mjcf": mjcf, "artifact": art, "parts": parts}


def test_a_well_formed_package_loads(tmp_path):
    path, _ = make(tmp_path)
    m = load_package(path, expected_asset_id="A01")
    assert m["physics"]["hull_count"] == 2
    assert m["appearance"]["color_encoding"] == "direct_linear_rgb"


def test_a_missing_hull_part_is_rejected(tmp_path):
    path, files = make(tmp_path)
    files["parts"][1].unlink()
    with pytest.raises(PackageError, match="collision hull 1 is missing"):
        load_package(path)


def test_the_wrong_asset_is_rejected(tmp_path):
    path, _ = make(tmp_path)
    with pytest.raises(PackageError, match="asset id mismatch"):
        load_package(path, expected_asset_id="A04")


def test_a_rescaled_mesh_is_rejected(tmp_path):
    """Same file name, different geometry -- the hash is what notices."""
    path, files = make(tmp_path)
    files["mesh"].write_text("v 0 0 0\nv 2 0 0\nv 0 2 0\nf 1 2 3\n")
    with pytest.raises(PackageError, match="canonical_mesh content changed"):
        load_package(path)


def test_a_swapped_appearance_artifact_is_rejected(tmp_path):
    path, files = make(tmp_path)
    files["artifact"].write_bytes(b"a different rendering face entirely")
    with pytest.raises(PackageError, match="appearance artifact content changed"):
        load_package(path)


def test_an_edited_mjcf_is_rejected(tmp_path):
    path, files = make(tmp_path)
    files["mjcf"].write_text("<mujoco><option gravity='0 0 0'/></mujoco>\n")
    with pytest.raises(PackageError, match="mjcf content changed"):
        load_package(path)


def test_a_package_with_no_hulls_cannot_even_be_built(tmp_path):
    mesh = tmp_path / "canonical.obj"
    mesh.write_text("v 0 0 0\n")
    with pytest.raises(PackageError, match="at least one collision hull"):
        build_package("A01", mesh, mesh, [], PROPS, mesh, "sh_dc", IDENTITY)


def test_unsourced_physical_properties_are_rejected(tmp_path):
    mesh = tmp_path / "canonical.obj"
    mesh.write_text("v 0 0 0\n")
    with pytest.raises(PackageError, match="properties.source"):
        build_package("A01", mesh, mesh, [mesh], {"mass_kg": 0.25}, mesh,
                      "sh_dc", IDENTITY)
    with pytest.raises(PackageError, match="properties.mass_kg"):
        build_package("A01", mesh, mesh, [mesh], {"source": "guessed"}, mesh,
                      "sh_dc", IDENTITY)


def test_an_unknown_schema_is_rejected(tmp_path):
    path, _ = make(tmp_path)
    m = json.loads(path.read_text())
    m["schema"] = "something_else_v9"
    path.write_text(json.dumps(m))
    with pytest.raises(PackageError, match="unknown asset package schema"):
        load_package(path)


def test_referencing_a_missing_file_fails_at_build_not_at_load(tmp_path):
    """Catch it while assembling, when the author can still fix it."""
    mesh = tmp_path / "canonical.obj"
    mesh.write_text("v 0 0 0\n")
    with pytest.raises(ValueError, match="missing file"):
        build_package("A01", mesh, tmp_path / "absent.xml", [mesh], PROPS,
                      mesh, "sh_dc", IDENTITY)


def test_a_non_watertight_reference_cannot_judge_mass():
    """The check that looked obvious and was wrong.

    All three canonical meshes are open surfaces, so trimesh's volume is a
    divergence integral rather than a volume -- 4.6x too small on the bowl.
    Comparing against it produced a confident 4.6x "mass error" that was really
    a broken denominator, so a non-watertight reference must abstain.
    """
    r = inertial_consistency(0.05, 1e-5, 800.0, reference_is_watertight=False)
    assert r["verdict"] == "NOT_APPLICABLE"
    assert "not watertight" in r["reason"]


def test_a_watertight_reference_does_judge_mass():
    good = inertial_consistency(0.80, 1e-3, 800.0, reference_is_watertight=True)
    assert good["verdict"] == "PASS"
    bad = inertial_consistency(1.36, 1e-3, 800.0, reference_is_watertight=True)
    assert bad["verdict"] == "FAIL"
    assert abs(bad["ratio"] - 1.7) < 1e-9


def test_watertightness_must_be_stated_not_defaulted():
    with pytest.raises(TypeError):
        inertial_consistency(0.8, 1e-3, 800.0)


def test_overlap_is_measured_directly_not_inferred_from_volumes():
    """Two unit cubes sharing half their volume, and two that do not touch."""
    trimesh = pytest.importorskip("trimesh")
    a = trimesh.creation.box(extents=(1, 1, 1))
    b = trimesh.creation.box(extents=(1, 1, 1))
    b.apply_translation((0.5, 0, 0))
    overlapped = hull_overlap_fraction([a, b], samples=20000)
    assert overlapped["verdict"] == "FAIL"
    assert 0.2 < overlapped["overlap_fraction"] < 0.45
    assert "double-count" in overlapped["reason"]

    c = trimesh.creation.box(extents=(1, 1, 1))
    c.apply_translation((3.0, 0, 0))
    apart = hull_overlap_fraction([a, c], samples=20000)
    assert apart["verdict"] == "PASS"
    assert apart["overlap_fraction"] == 0.0


def test_t_object_splat_must_be_a_4x4(tmp_path):
    mesh = tmp_path / "canonical.obj"
    mesh.write_text("v 0 0 0\n")
    with pytest.raises(PackageError, match="4x4"):
        build_package("A01", mesh, mesh, [mesh], PROPS, mesh, "sh_dc",
                      [[1, 0, 0], [0, 1, 0], [0, 0, 1]])
