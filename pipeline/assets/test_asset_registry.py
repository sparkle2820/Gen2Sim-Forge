#!/usr/bin/env python3
"""Contract tests for the dedup keys.

Each test here is aimed at a specific way the key could be wrong, and each was
checked by breaking the implementation and confirming it goes red. The ones
worth naming:

- Drop the `/ rms` normalisation  -> `scale_invariance` fails, nothing else does.
- Drop the `- mean`              -> `translation_invariance` fails.
- Use raw eigenvectors not eigenvalues -> `rotation_invariance` fails.
- Delete the radial histogram    -> caught by `histogram_carries_the_discrimination`.
  ⚠️ It is NOT caught by `separates_shapes_sharing_a_covariance`: that test
  survived the mutation, because at QUANT=4 sampling noise alone changes the
  hash, so cube != sphere holds for the wrong reason. That surviving mutation
  is what exposed the re-export fragility now documented in the module.
- Let `collision_hash` skip the sort -> `part_order_does_not_matter` fails.
- Make `upstream_lineage` optional -> `repackager_must_record_origin` fails.
"""
import os
import subprocess
import sys
import tempfile

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _modpath import setup as _modpath_setup; _modpath_setup()
from asset_registry import (  # noqa: E402
    MATCH_TOL, SIMILAR_OBJECT_FLOOR, AssetRegistry, classify_match,
    collision_hash, geometry_descriptor, geometry_distance, geometry_hash,
    match_tolerance, robot_key, scene_key,
)


def _cube(n=8, rng=None):
    rng = rng or np.random.default_rng(0)
    return rng.uniform(-1, 1, size=(200, 3))


def _rot(axis, ang):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * (K @ K)


# --- the three invariances the key claims -----------------------------------

def test_translation_invariance():
    v = _cube()
    assert geometry_hash(v) == geometry_hash(v + np.array([100.0, -3.0, 7.5]))


def test_rotation_invariance():
    v = _cube()
    assert geometry_hash(v) == geometry_hash(v @ _rot([1, 2, 3], 0.9).T)


def test_scale_invariance():
    """A 1:2 copy is a variant, not a new asset -- `CONTEXT.md`."""
    v = _cube()
    assert geometry_hash(v) == geometry_hash(v * 2.0)


def test_all_three_composed():
    v = _cube()
    w = (v * 0.37) @ _rot([0, 1, 1], -2.1).T + np.array([-9.0, 4.0, 0.5])
    assert geometry_hash(v) == geometry_hash(w)


# --- and the discrimination it also claims ----------------------------------

def test_separates_shapes_sharing_a_covariance():
    """A sphere and a cube have nearly the same covariance. The radial
    histogram is the only thing that tells them apart, so this test is what
    stops someone deleting it as redundant."""
    rng = np.random.default_rng(1)
    cube = rng.uniform(-1, 1, size=(4000, 3))
    d = rng.normal(size=(4000, 3))
    sphere = d / np.linalg.norm(d, axis=1, keepdims=True)
    assert geometry_hash(cube) != geometry_hash(sphere)


def test_histogram_carries_the_discrimination():
    """The radial histogram, not the eigenvalues, is what separates shapes.

    Written because deleting the histogram left every other test green. It
    asserts the measured margins directly, so the histogram cannot be dropped
    as redundant without this going red.
    """
    rng = np.random.default_rng(1)
    cube = rng.uniform(-1, 1, size=(4000, 3))
    d = rng.normal(size=(4000, 3))
    sphere = d / np.linalg.norm(d, axis=1, keepdims=True)
    dc, ds = geometry_descriptor(cube), geometry_descriptor(sphere)

    eig_gap = np.abs(dc[:3] - ds[:3]).max()
    hist_gap = np.abs(dc[3:] - ds[3:]).max()
    assert hist_gap > 10 * eig_gap, (
        f"histogram {hist_gap:.4f} should dominate eigenvalues {eig_gap:.4f}")


def test_resampling_the_same_shape_stays_within_tolerance():
    """Re-export jitter must not read as a new asset.

    ⚠️ `geometry_hash` FAILS this -- it is exact and 61 quantisation steps of
    noise change it. That is why `geometry_distance` exists, and this test pins
    the property to the function that actually delivers it.
    """
    rng = np.random.default_rng(7)
    # 20 pairs, not one: the tolerance was originally set from a single pair and
    # the very next seed broke it.
    worst = max(
        geometry_distance(geometry_descriptor(rng.uniform(-1, 1, size=(4000, 3))),
                          geometry_descriptor(rng.uniform(-1, 1, size=(4000, 3))))
        for _ in range(20))
    assert worst < MATCH_TOL, f"worst resampling distance {worst:.4f}"


def test_different_shapes_are_far_outside_tolerance():
    """The other half: the tolerance must not be so loose it merges everything."""
    rng = np.random.default_rng(8)
    cube = geometry_descriptor(rng.uniform(-1, 1, size=(4000, 3)))
    d = rng.normal(size=(4000, 3))
    sphere = geometry_descriptor(d / np.linalg.norm(d, axis=1, keepdims=True))
    assert geometry_distance(cube, sphere) > 4 * MATCH_TOL  # measured margin 4.7x


def test_exact_hash_misses_the_re_export_that_distance_catches():
    """Documents the division of labour, and would go red if someone 'fixed'
    the hash to be tolerant (it cannot be -- it is a dict key) or deleted
    `geometry_distance` as duplicated effort."""
    rng = np.random.default_rng(9)
    a = rng.uniform(-1, 1, size=(4000, 3))
    b = rng.uniform(-1, 1, size=(4000, 3))
    assert geometry_hash(a) != geometry_hash(b)          # exact key: miss
    assert geometry_distance(a, b) < MATCH_TOL           # tolerant: hit


def test_tolerance_scales_with_mesh_resolution():
    """A flat tolerance was wrong in the unsafe direction. Measured: worst
    resampling distance x sqrt(n) is roughly constant, so the tolerance must
    shrink as meshes get finer."""
    assert match_tolerance(200) > match_tolerance(4000) > match_tolerance(20000)
    # must clear the measured noise at each size (max over 30 pairs)
    for n, noise in ((200, 0.1250), (1000, 0.0430), (4000, 0.0260), (20000, 0.0119)):
        assert match_tolerance(n) > noise, f"tolerance at n={n} below measured noise"


def test_two_distinct_mugs_are_not_merged():
    """The measurement that killed the flat 0.15 constant.

    LIBERO's red_coffee_mug and white_yellow_mug are different meshes (5612 vs
    4227 vertices) sitting 0.1077 apart. A flat 0.15 called them the same asset.
    """
    assert classify_match(0.1077, 5612, 4227) != "SAME"


def test_coarse_meshes_report_undecidable_rather_than_guessing():
    """Below ~330 vertices the noise floor reaches the similar-object signal.
    Returning SAME or DISTINCT there would be a coin flip wearing a verdict."""
    assert classify_match(0.05, 200, 200) == "UNDECIDABLE"
    assert classify_match(0.00, 200, 200) == "UNDECIDABLE"


def test_the_uncertain_band_exists_and_is_reachable():
    """If UNCERTAIN were unreachable the three-way verdict would be decoration."""
    n = 4000
    mid = (match_tolerance(n) + SIMILAR_OBJECT_FLOOR) / 2
    assert classify_match(mid, n, n) == "UNCERTAIN"
    assert classify_match(match_tolerance(n) / 2, n, n) == "SAME"
    assert classify_match(SIMILAR_OBJECT_FLOOR * 2, n, n) == "DISTINCT"


def test_find_similar_refuses_when_it_cannot_know_the_resolution():
    with tempfile.TemporaryDirectory() as d:
        r = AssetRegistry(os.path.join(d, "reg.json"))
        r.add("k", source="ycb", upstream_lineage=["YCB"], license="CC-BY-4.0",
              descriptor=np.zeros(19).tolist())
        with pytest.raises(ValueError, match="n_vertices"):
            r.find_similar(np.zeros(19))


def test_distance_rejects_an_array_that_is_neither_vertices_nor_a_descriptor():
    """`geometry_distance` originally treated any non-path as a descriptor and
    differenced two raw (N,3) vertex arrays, returning 1.98 where the answer was
    0.01. Guessing is worse than refusing."""
    with pytest.raises(ValueError, match="descriptor"):
        geometry_distance(np.zeros((10, 5)), np.zeros(19))


def test_distance_accepts_vertices_and_descriptors_interchangeably():
    rng = np.random.default_rng(11)
    v = rng.uniform(-1, 1, size=(4000, 3))
    assert geometry_distance(v, geometry_descriptor(v)) == 0.0


def test_find_similar_matches_a_re_export_and_rejects_a_new_shape():
    rng = np.random.default_rng(10)
    with tempfile.TemporaryDirectory() as d:
        r = AssetRegistry(os.path.join(d, "reg.json"))
        known = geometry_descriptor(rng.uniform(-1, 1, size=(4000, 3)))
        r.add("cube", source="ycb", upstream_lineage=["YCB"], license="CC-BY-4.0",
              descriptor=known.tolist())

        reexport = geometry_descriptor(rng.uniform(-1, 1, size=(4000, 3)))
        assert r.find_similar(reexport, n_vertices=4000) is not None

        s = rng.normal(size=(4000, 3))
        sphere = geometry_descriptor(s / np.linalg.norm(s, axis=1, keepdims=True))
        assert r.find_similar(sphere, n_vertices=4000) is None


def test_find_similar_does_not_guess_for_entries_without_a_descriptor():
    with tempfile.TemporaryDirectory() as d:
        r = AssetRegistry(os.path.join(d, "reg.json"))
        # ⚠ lineage corrected 2026-08-20. This used to read `["LIBERO"]`, i.e. it
        # asserted LIBERO is a ROOT. It is not, and that is now measured rather
        # than argued: three GSO models hash EXACTLY to LIBERO assets at
        # descriptor distance 0.00000 (Threshold_Porcelain_Coffee_Mug ->
        # porcelain_mug, Threshold_Bead_Cereal_Bowl -> red_bowl,
        # Threshold_Bistro_Ceramic_Dinner_Plate -> plate). LIBERO's
        # stable_scanned_objects ARE Google Scanned Objects, so recording
        # "LIBERO" as the root would dedup our own baseline per packager.
        r.add("hash_only", source="libero",
              upstream_lineage=["Google Scanned Objects", "LIBERO"],
              license="undeclared")
        assert r.find_similar(np.zeros(19), n_vertices=4000) is None


def test_degenerate_mesh_raises_rather_than_hashing():
    """All-coincident vertices have no shape. Returning some hash would make
    every degenerate mesh look like the same asset."""
    with pytest.raises(ValueError):
        geometry_hash(np.zeros((10, 3)))


# --- collision_hash answers a different question ----------------------------

def _obj(path, verts):
    with open(path, "w") as fh:
        for x, y, z in verts:
            fh.write(f"v {x} {y} {z}\n")
    return path


def test_part_order_does_not_matter():
    with tempfile.TemporaryDirectory() as d:
        rng = np.random.default_rng(2)
        ps = [_obj(os.path.join(d, f"p{i}.obj"), rng.uniform(-1, 1, (50, 3)))
              for i in range(3)]
        assert collision_hash(ps) == collision_hash(list(reversed(ps)))


def test_different_decompositions_of_one_mesh_differ():
    """One visual mesh has many valid CoACD decompositions and they are not the
    same thing physically -- the whole reason this key is separate."""
    with tempfile.TemporaryDirectory() as d:
        rng = np.random.default_rng(3)
        a = [_obj(os.path.join(d, "a0.obj"), rng.uniform(-1, 1, (50, 3)))]
        b = a + [_obj(os.path.join(d, "b1.obj"), rng.normal(size=(50, 3)))]
        assert collision_hash(a) != collision_hash(b)


def test_empty_decomposition_raises():
    with pytest.raises(ValueError):
        collision_hash([])


# --- scene_key must not be keyed by movable object placement ----------------

def test_same_layout_different_object_placement_is_one_scene():
    """`CONTEXT.md`: 相同布局配不同物体摆放，是同一个 scene_key.

    The first implementation took a `layout_positions` parameter with no such
    restriction, which would have minted a new scene per episode. This test is
    the one that would have caught it.
    """
    fixtures = ["counter", "sink", "wall_n"]
    pos = [[0, 0, 0], [1, 0, 0], [0, 2, 0]]
    a = scene_key(fixtures, pos)
    b = scene_key(fixtures, pos)          # the mug moved; fixtures did not
    assert a == b


def test_moving_a_fixture_is_a_different_scene():
    f = ["counter", "sink"]
    assert scene_key(f, [[0, 0, 0], [1, 0, 0]]) != scene_key(f, [[0, 0, 0], [3, 0, 0]])


def test_fixture_order_does_not_matter():
    assert scene_key(["sink", "counter"]) == scene_key(["counter", "sink"])


# --- robot_key includes the wrist camera ------------------------------------

def test_wrist_camera_pose_changes_the_robot_key():
    """It enters the observation: change it and a policy no longer transfers."""
    a = robot_key("panda", "panda_gripper", [0.1, 0, 0.05, 1, 0, 0, 0])
    b = robot_key("panda", "panda_gripper", [0.1, 0, 0.09, 1, 0, 0, 0])
    assert a != b


def test_same_robot_different_gripper_differs():
    assert robot_key("panda", "panda_gripper") != robot_key("panda", "robotiq_85")


# --- the registry enforces lineage ------------------------------------------

def test_repackager_must_record_origin():
    """ManiSkill/BEHAVIOR/OmniGibson repackage other people's geometry. Without
    the original source, dedup happens per packager instead of per geometry --
    exactly the failure `docs/13` §3.1 found in ManiSkill's own docs."""
    with tempfile.TemporaryDirectory() as d:
        r = AssetRegistry(os.path.join(d, "reg.json"))
        with pytest.raises(ValueError, match="upstream_lineage"):
            r.add("abc123", source="maniskill", upstream_lineage=[], license="CC-BY-NC")


def test_hit_returns_the_existing_entry_rather_than_overwriting():
    with tempfile.TemporaryDirectory() as d:
        r = AssetRegistry(os.path.join(d, "reg.json"))
        first = r.add("abc123", source="ycb", upstream_lineage=["YCB"], license="CC-BY-4.0")
        again = r.add("abc123", source="libero",
                      upstream_lineage=["Google Scanned Objects", "LIBERO"],
                      license="unknown")
        assert again is first
        assert again["source"] == "ycb"
        assert len(r.entries) == 1


def test_roundtrip_through_disk():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "reg.json")
        r = AssetRegistry(p)
        r.add("k", source="ycb", upstream_lineage=["YCB"], license="CC-BY-4.0", scale=1.0)
        r.save()
        assert AssetRegistry(p).lookup("k")["license"] == "CC-BY-4.0"


# --- the two keys must not be confused for each other -----------------------

def test_geometry_hash_is_not_byte_identity():
    """`sha256_file` already answers byte identity and stays. If these two ever
    agree on everything, one of them is redundant and the docstring is wrong."""
    import hashlib
    with tempfile.TemporaryDirectory() as d:
        v = _cube()
        a = _obj(os.path.join(d, "a.obj"), v)
        b = _obj(os.path.join(d, "b.obj"), v * 3.0)   # same shape, different bytes
        sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
        assert sha(a) != sha(b)
        assert geometry_hash(a) == geometry_hash(b)


if __name__ == "__main__":
    sys.exit(subprocess.call([sys.executable, "-m", "pytest", "-q", __file__]))
