#!/usr/bin/env python3
"""Regression tests for the audit's F03 counterexample.

The shipped ball-into-bowl criterion accepted a scene with **no bowl**: a ball
resting on the bare floor sits below any rim and inside any footprint, so it
scored as contained.  Both of the experiment's own sanity checks passed with the
bowl removed, because they only discriminated on horizontal radius.

Each negative the work plan names gets a test here, and each one is rejected by
a *different* condition -- which is what makes the predicate discriminating
rather than merely stricter.
"""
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
sys.path.insert(0, os.path.join(_p, "env"))

from physics_acceptance import (  # noqa: E402
    ERROR,
    FAIL,
    PASS,
    ContainerSpec,
    cavity_depth_error,
    cavity_floor_z,
    contained_and_supported,
    grasp_outcome,
    hull_manifest,
    rotational_stability,
    summarise,
)

# the A07 bowl's measured geometry, as used by the S4 protocol experiment
BOWL = ContainerSpec(rim_z=0.0526, inner_radius=0.0559, inner_floor_z=0.0)
BALL_R = 0.012
SETTLED = 200


def verdict(pos, touching, speed=0.0, samples=SETTLED):
    return contained_and_supported(pos, speed, touching, BOWL, BALL_R, samples)


def test_a_ball_resting_inside_the_bowl_passes():
    r = verdict((0.0, 0.0, 0.013), touching=True)
    assert r["verdict"] == PASS, r["reason"]


def test_the_audits_counterexample_a_ball_on_the_bare_floor_is_rejected():
    """No bowl in the scene: the ball rests on the world floor at z = radius.

    The old criterion said z < rim and r < radius, both true, and called it
    contained.  Nothing is holding it up but the floor.
    """
    r = verdict((0.0, 0.0, BALL_R), touching=False)
    assert r["verdict"] == FAIL
    assert r["conditions"]["supported_by_container"] is False
    # every geometric condition it used to rely on is still satisfied,
    # which is exactly why geometry alone could not decide this
    assert r["conditions"]["within_inner_radius"] is True
    assert r["conditions"]["top_below_rim"] is True


def test_a_ball_perched_on_a_cavity_filled_by_one_convex_hull_is_rejected():
    """The single-hull negative: the cavity is solid, so the ball sits on top."""
    r = verdict((0.0, 0.0, BOWL.rim_z + BALL_R), touching=True)
    assert r["verdict"] == FAIL
    assert r["conditions"]["top_below_rim"] is False
    assert r["conditions"]["supported_by_container"] is True, \
        "it IS touching the container -- contact alone would have passed it"


def test_a_ball_that_tunnelled_through_the_bottom_is_rejected():
    r = verdict((0.0, 0.0, BOWL.inner_floor_z - 0.02), touching=True)
    assert r["verdict"] == FAIL
    assert r["conditions"]["above_inner_floor"] is False


def test_a_ball_momentarily_grazing_the_rim_is_rejected():
    """Still moving: a snapshot inside the volume is not containment."""
    moving = verdict((0.02, 0.0, 0.03), touching=True, speed=0.4)
    assert moving["verdict"] == FAIL
    assert moving["conditions"]["settled"] is False
    brief = verdict((0.02, 0.0, 0.03), touching=True, speed=0.0, samples=3)
    assert brief["verdict"] == FAIL
    assert brief["conditions"]["settled"] is False


def test_a_ball_sitting_on_the_rim_edge_is_rejected_on_radius():
    r = verdict((BOWL.inner_radius, 0.0, 0.04), touching=True)
    assert r["verdict"] == FAIL
    assert r["conditions"]["within_inner_radius"] is False


def test_each_negative_fails_a_different_condition():
    """A predicate that rejected everything for one reason would be useless."""
    which = {
        "no bowl": verdict((0.0, 0.0, BALL_R), touching=False),
        "filled cavity": verdict((0.0, 0.0, BOWL.rim_z + BALL_R), touching=True),
        "tunnelled": verdict((0.0, 0.0, -0.02), touching=True),
        "grazing": verdict((0.0, 0.0, 0.03), touching=True, speed=0.4),
    }
    reasons = set()
    for name, r in which.items():
        assert r["verdict"] == FAIL, name
        failed = [k for k, ok in r["conditions"].items() if not ok]
        reasons.add(failed[0])
    assert len(reasons) == 4, "each negative should trip its own condition: %s" % reasons


def test_non_finite_state_is_an_error_not_a_failure():
    r = contained_and_supported((float("nan"), 0.0, 0.0), 0.0, True, BOWL,
                                BALL_R, SETTLED)
    assert r["verdict"] == ERROR


def test_a_container_with_no_depth_is_rejected_at_construction():
    with pytest.raises(ValueError, match="no depth"):
        ContainerSpec(rim_z=0.0, inner_radius=0.05, inner_floor_z=0.0)


def test_an_empty_hull_manifest_is_an_error():
    """The audit fed PARTS=[]; the MJCF loaded and the scene had no container."""
    r = hull_manifest([])
    assert r["verdict"] == ERROR
    assert "at least 1" in r["reason"]


def test_a_missing_hull_file_is_an_error(tmp_path):
    r = hull_manifest([tmp_path / "part_000.obj"])
    assert r["verdict"] == ERROR
    assert "unreadable" in r["reason"]


def test_an_empty_hull_file_is_an_error(tmp_path):
    p = tmp_path / "part_000.obj"
    p.write_text("   \n")
    r = hull_manifest([p])
    assert r["verdict"] == ERROR


def test_a_valid_manifest_records_content_hashes(tmp_path):
    a, b = tmp_path / "part_000.obj", tmp_path / "part_001.obj"
    a.write_text("v 0 0 0\n")
    b.write_text("v 1 0 0\n")
    r = hull_manifest([a, b], expect_at_least=2)
    assert r["verdict"] == PASS
    assert r["part_count"] == 2
    assert len({p["sha256"] for p in r["parts"]}) == 2


def test_summarise_turns_failures_into_a_non_zero_exit_code():
    """The S2 smoke script printed FAIL and exited 0."""
    assert summarise([{"verdict": PASS}] * 3)["exit_code"] == 0
    assert summarise([{"verdict": PASS}, {"verdict": FAIL}])["exit_code"] == 1
    assert summarise([{"verdict": ERROR}])["exit_code"] == 1
    assert summarise([{"verdict": PASS}, {"verdict": ERROR}])["verdict"] == ERROR


# --- grasp / stability / cavity (W1) ---------------------------------------

LIFT = 0.10


def grasp(rise=LIFT, contacts=2, slip=0.0, penetration=0.0):
    return grasp_outcome(rise, LIFT, contacts, slip, penetration)


def test_a_real_grasp_passes():
    assert grasp()["verdict"] == PASS


def test_an_object_left_behind_is_not_a_grasp():
    """No collision hulls: the fingers close through it and the hand leaves."""
    r = grasp(rise=0.0, contacts=0)
    assert r["verdict"] == FAIL
    assert r["conditions"]["lifted"] is False


def test_resting_on_one_finger_is_not_a_grasp():
    """Riding up on a single finger is being carried, not being held."""
    r = grasp(rise=LIFT, contacts=1)
    assert r["verdict"] == FAIL
    assert r["conditions"]["pinched"] is False
    assert r["conditions"]["lifted"] is True, "it did rise -- only the pinch failed"


def test_an_object_that_squirts_out_is_not_a_grasp():
    """Frictionless contact: it rises a little, then slides free."""
    r = grasp(rise=LIFT, contacts=2, slip=0.05)
    assert r["verdict"] == FAIL
    assert r["conditions"]["held"] is False


def test_fingers_tunnelling_into_the_object_is_not_a_grasp():
    r = grasp(rise=LIFT, contacts=2, penetration=-0.008)
    assert r["verdict"] == FAIL
    assert r["conditions"]["intact"] is False


def test_each_negative_trips_a_different_condition():
    negatives = {
        "left behind": grasp(rise=0.0, contacts=0),
        "one finger": grasp(rise=LIFT, contacts=1),
        "squirted out": grasp(rise=LIFT, contacts=2, slip=0.05),
        "tunnelled": grasp(rise=LIFT, contacts=2, penetration=-0.008),
    }
    first_failed = set()
    for name, r in negatives.items():
        assert r["verdict"] == FAIL, name
        first_failed.add([k for k, ok in r["conditions"].items() if not ok][0])
    assert len(first_failed) == 4, "negatives collapse onto %s" % first_failed


def test_a_partial_lift_below_the_fraction_is_rejected():
    assert grasp(rise=LIFT * 0.3)["verdict"] == FAIL
    assert grasp(rise=LIFT * 0.9)["verdict"] == PASS


def test_a_zero_lift_is_an_error_not_a_verdict():
    """Asking "did it rise with the hand" when the hand never moved."""
    r = grasp_outcome(0.0, 0.0, 2, 0.0, 0.0)
    assert r["verdict"] == ERROR


def test_non_finite_measurements_are_an_error():
    assert grasp_outcome(float("nan"), LIFT, 2, 0.0, 0.0)["verdict"] == ERROR


def test_rotational_stability_needs_every_orientation_to_settle():
    n = 6
    ok = rotational_stability([None] * n, [1e-6] * n, [-1e-5] * n, [True] * n)
    assert ok["verdict"] == PASS
    assert ok["orientations"] == n

    moving = [1e-6] * n
    moving[3] = 0.4
    bad = rotational_stability([None] * n, moving, [-1e-5] * n, [True] * n)
    assert bad["verdict"] == FAIL
    assert "orientation 3" in bad["reason"]


def test_rotational_stability_catches_one_bad_pose_among_many():
    """A hull set fine on its base and degenerate on its rim shows up once."""
    n = 12
    pens = [-1e-5] * n
    pens[7] = -0.02
    r = rotational_stability([None] * n, [1e-6] * n, pens, [True] * n)
    assert r["verdict"] == FAIL
    assert "orientation 7" in r["reason"]


def test_rotational_stability_reports_non_finite_states():
    flags = [True] * 4
    flags[2] = False
    r = rotational_stability([None] * 4, [0.0] * 4, [0.0] * 4, flags)
    assert r["verdict"] == FAIL
    assert "non-finite" in r["reason"]


def test_no_orientations_is_an_error():
    assert rotational_stability([], [], [], [])["verdict"] == ERROR


def test_cavity_depth_error_measures_how_far_off_the_floor_is():
    """Binary containment cannot see a cavity whose bottom is in the wrong place."""
    good = cavity_depth_error(probe_rest_z_m=0.014, probe_radius_m=0.012,
                              expected_inner_floor_z_m=0.002, tolerance_m=0.003)
    assert good["verdict"] == PASS
    assert abs(good["error_m"]) < 1e-9

    shallow = cavity_depth_error(probe_rest_z_m=0.030, probe_radius_m=0.012,
                                 expected_inner_floor_z_m=0.002, tolerance_m=0.003)
    assert shallow["verdict"] == FAIL
    assert shallow["error_m"] > 0
    assert "intrude into the cavity" in shallow["reason"]


def test_cavity_depth_error_rejects_non_finite_input():
    r = cavity_depth_error(float("nan"), 0.012, 0.002, 0.003)
    assert r["verdict"] == ERROR


def _disc(radius, z, n, rings=4, flip=False):
    """A disc as concentric rings, the way a scanned surface is -- not a fan.

    The distinction matters: a fan puts exactly one vertex near the axis, so a
    vertex-percentile rule looks fine on it and the bug this file is about does
    not reproduce.  A07 has 20487 vertices near its axis.
    """
    import numpy as np

    ang = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    radii = np.linspace(0.0, radius, rings + 1)[1:]
    verts = [[0.0, 0.0, z]]
    for rad in radii:
        verts += [[rad * np.cos(t), rad * np.sin(t), z] for t in ang]
    faces = []
    for i in range(n):
        j = (i + 1) % n
        faces.append([0, 1 + i, 1 + j])
        for k in range(rings - 1):
            a0, b0 = 1 + k * n + i, 1 + k * n + j
            a1, b1 = 1 + (k + 1) * n + i, 1 + (k + 1) * n + j
            faces += [[a0, a1, b1], [a0, b1, b0]]
    faces = [f[::-1] for f in faces] if flip else faces
    return np.asarray(verts, dtype=float), np.asarray(faces)


def _bowl_mesh(floor_z=0.008, rim_z=0.05, r_floor=0.02, r_rim=0.05, n=32):
    """An open bowl: a flared inner wall, a cavity floor, and a flat base."""
    import numpy as np

    ang = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    ring = lambda rad, z: np.stack(  # noqa: E731
        [rad * np.cos(ang), rad * np.sin(ang), np.full(n, z)], axis=1)
    fv, ff = _disc(r_floor, floor_z, n)          # cavity floor, faces up
    bv, bf = _disc(r_rim, 0.0, n, flip=True)     # base, faces down
    verts = np.vstack([ring(r_rim, rim_z), ring(r_floor, floor_z),
                       ring(r_rim, 0.0), fv, bv])
    off_f, off_b = 3 * n, 3 * n + len(fv)
    faces = []
    for i in range(n):
        j = (i + 1) % n
        faces += [[i, j, n + j], [i, n + j, n + i]]              # inner wall
        faces += [[2 * n + i, 2 * n + j, j], [2 * n + i, j, i]]  # outer wall
    faces += [[a + off_f for a in f] for f in ff]
    faces += [[a + off_b for a in f] for f in bf]
    return verts, np.asarray(faces)


def test_cavity_floor_z_finds_the_cavity_floor_not_the_underside():
    verts, faces = _bowl_mesh(floor_z=0.008, rim_z=0.05)
    got = cavity_floor_z(verts, faces)
    assert got["verdict"] == PASS
    assert got["inner_floor_z"] == pytest.approx(0.008, abs=1e-9)
    assert got["underside_z"] == pytest.approx(0.0, abs=1e-9)
    assert got["depth"] == pytest.approx(0.042, abs=1e-9)


def test_the_vertex_percentile_rule_this_replaces_picks_the_wrong_surface():
    """The bug that made a perfect decomposition fail the cavity check.

    w1c took the 5th percentile of the z of vertices within 25% of the max xy
    extent of the axis.  A bowl's base is near the axis too, so that lands on
    the underside -- here 8 mm below the cavity floor, the same sign and order
    as the 6.7 mm bias measured on A07.
    """
    import numpy as np

    verts, faces = _bowl_mesh(floor_z=0.008, rim_z=0.05)
    v = np.asarray(verts)
    lo, hi = v.min(axis=0), v.max(axis=0)
    near = v[np.hypot(v[:, 0], v[:, 1]) < 0.25 * float(max(hi[0] - lo[0], hi[1] - lo[1]))]
    old_rule = float(np.sort(near[:, 2])[len(near) // 20])
    assert old_rule == pytest.approx(0.0, abs=1e-9)          # the underside
    assert cavity_floor_z(verts, faces)["inner_floor_z"] == pytest.approx(0.008, abs=1e-9)
    # and the bias is what turns a good decomposition into a FAIL
    good = cavity_depth_error(0.008 + 0.008, 0.008, old_rule, tolerance_m=0.0033)
    assert good["verdict"] == FAIL
    better = cavity_depth_error(0.008 + 0.008, 0.008,
                                cavity_floor_z(verts, faces)["inner_floor_z"],
                                tolerance_m=0.0033)
    assert better["verdict"] == PASS


def test_cavity_floor_z_reports_a_closed_object_as_having_no_depth():
    verts, faces = _bowl_mesh(floor_z=0.05, rim_z=0.05)
    got = cavity_floor_z(verts, faces)
    assert got["verdict"] == PASS
    assert got["depth"] == pytest.approx(0.0, abs=1e-9)


def test_cavity_floor_z_errors_when_the_axis_misses_the_mesh():
    verts, faces = _bowl_mesh()
    got = cavity_floor_z(verts, faces, axis_xy=(10.0, 10.0))
    assert got["verdict"] == ERROR
    assert "misses the mesh" in got["reason"]


def test_cavity_floor_z_rejects_malformed_geometry():
    verts, faces = _bowl_mesh()
    assert cavity_floor_z([], faces)["verdict"] == ERROR
    assert cavity_floor_z(verts, [])["verdict"] == ERROR
    assert cavity_floor_z(verts, [[0, 1, 10 ** 9]])["verdict"] == ERROR
    bad = [list(v) for v in verts]
    bad[0][2] = float("nan")
    assert cavity_floor_z(bad, faces)["verdict"] == ERROR


def _bowl_with_handle(**kw):
    """A bowl plus a slab off to one side, the way a mug carries its handle.

    The appendage does not touch the cavity but it moves the bounding box, and
    with it any axis taken as the box's centre.
    """
    import numpy as np

    verts, faces = _bowl_mesh(**kw)
    n = len(verts)
    # long enough that the bounding box's centre leaves the bowl entirely,
    # which is the condition under which the old default stopped working
    x0, x1 = 0.12, 0.16
    handle = np.array([[x, y, z] for x in (x0, x1) for y in (-0.005, 0.005)
                       for z in (0.02, 0.04)], dtype=float)
    hf = np.array([[0, 1, 2], [1, 3, 2], [4, 6, 5], [5, 6, 7],
                   [0, 4, 1], [1, 4, 5], [2, 3, 6], [3, 7, 6],
                   [0, 2, 4], [2, 6, 4], [1, 5, 3], [3, 5, 7]]) + n
    return np.vstack([verts, handle]), np.vstack([faces, hf])


def test_cavity_floor_z_ignores_an_off_centre_handle():
    """The bounding-box centre is not the cavity's axis once a handle exists."""
    import numpy as np

    verts, faces = _bowl_with_handle(floor_z=0.008, rim_z=0.05)
    v = np.asarray(verts)
    lo, hi = v.min(axis=0), v.max(axis=0)
    box_centre_x = float((lo[0] + hi[0]) / 2.0)
    assert box_centre_x > 0.05           # dragged clean out of the bowl

    got = cavity_floor_z(verts, faces)
    assert got["verdict"] == PASS
    assert got["axis_xy"][0] == pytest.approx(0.0, abs=2e-3)
    assert got["inner_floor_z"] == pytest.approx(0.008, abs=1e-9)

    # and the old default finds a different surface entirely
    off = cavity_floor_z(verts, faces, axis_xy=(box_centre_x, 0.0))
    assert off["verdict"] != PASS or off["inner_floor_z"] != pytest.approx(
        0.008, abs=1e-9)
