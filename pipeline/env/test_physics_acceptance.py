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
