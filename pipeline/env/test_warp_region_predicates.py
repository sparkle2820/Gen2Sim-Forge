#!/usr/bin/env python3
"""Region-site and articulation predicates must reproduce LIBERO's verdict.

LIBERO's CPU `_check_success` is the authority on task success. A GPU-side
reward that disagrees with it is training against a different task than the one
being scored, and the disagreement is silent -- reward goes up, the score does
not. So every test here compares against LIBERO's OWN function on the SAME
inputs and demands exact agreement, rather than checking that our formula
matches itself.

Two hazards these tests exist to catch, both learned the expensive way:

  * A convention error that is self-consistent passes any test that only checks
    our code against our code. `SiteObject.under` maps the world delta with
    `mat @ delta`, not `mat.T @ delta`; on axis-aligned sites the two agree, so a
    suite built only from axis-aligned regions is blind to it. Every geometric
    test below therefore uses RANDOM ROTATIONS and additionally asserts that the
    plausible-but-wrong variant DISAGREES -- i.e. the test carries its own proof
    that it has teeth, instead of relying on someone having once commented out
    the fix.

  * A test can pass because its inputs are degenerate. An earlier probe
    "confirmed" qpos == body_xpos while both were the zero vector. So each test
    asserts its sample set actually contains both outcomes.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _modpath import setup as _modpath_setup; _modpath_setup()
from warp_libero_reward import (          # noqa: E402
    _accepting_interval,
    _interval_gap,
    evaluate_goal_predicates,
    site_in_box,
    site_under,
)

SiteObject = pytest.importorskip(
    "libero.libero.envs.objects.site_object"
).SiteObject


def _random_rotations(rng, n):
    """n proper rotation matrices (det = +1)."""
    mats = []
    while len(mats) < n:
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(q) < 0:
            q[:, 0] = -q[:, 0]
        mats.append(q)
    return np.stack(mats)


def _sample(rng, n=400, rotated=True):
    size = np.array([0.061, 0.061, 0.069])
    site_xpos = rng.normal(0.0, 0.2, size=(n, 3))
    site_xmat = (
        _random_rotations(rng, n) if rotated
        else np.broadcast_to(np.eye(3), (n, 3, 3)).copy()
    )
    # spread the objects across the box boundary so both verdicts occur
    other = site_xpos + rng.uniform(-0.13, 0.13, size=(n, 3))
    return site_xpos, site_xmat, size, other


def _reference(method, site_xpos, site_xmat, size, other):
    so = SiteObject(name="r", size=list(map(float, size)))
    return np.array([
        bool(getattr(so, method)(site_xpos[i], site_xmat[i], other[i]))
        for i in range(len(other))
    ])


def _assert_both_outcomes(flags, what):
    assert flags.any() and not flags.all(), (
        f"{what}: sample set is degenerate ({flags.sum()}/{len(flags)} true) -- "
        "the comparison would pass trivially"
    )


# --------------------------------------------------------------------------
# `in` -- exactly reproducible (a site's check_contact is hardcoded True)
# --------------------------------------------------------------------------

def test_in_box_matches_libero_exactly_under_rotation():
    rng = np.random.default_rng(0)
    site_xpos, site_xmat, size, other = _sample(rng)
    ref = _reference("in_box", site_xpos, site_xmat, size, other)
    _assert_both_outcomes(ref, "in_box")
    got = site_in_box(site_xpos, site_xmat, size, other)
    assert np.array_equal(got, ref), (
        f"{int((got != ref).sum())}/{len(ref)} disagreements with LIBERO"
    )


def test_in_box_test_has_teeth():
    """The two plausible-but-wrong variants must be caught by these samples."""
    rng = np.random.default_rng(1)
    site_xpos, site_xmat, size, other = _sample(rng)
    ref = _reference("in_box", site_xpos, site_xmat, size, other)

    # (a) forgetting that LIBERO rotates the half-extent
    lb = site_xpos - size
    lb[:, 2] -= 0.01
    unrotated = np.all(other > lb, axis=1) & np.all(other < site_xpos + size, axis=1)
    assert not np.array_equal(unrotated, ref), "rotation of the size is untested"

    # (b) forgetting the 1 cm floor widening
    total = np.abs(np.einsum("nij,j->ni", site_xmat, size))
    no_slack = (
        np.all(other > site_xpos - total, axis=1)
        & np.all(other < site_xpos + total, axis=1)
    )
    assert not np.array_equal(no_slack, ref), "the 1 cm floor slack is untested"


# --------------------------------------------------------------------------
# `on` against a region site -- `under()` plus LIBERO's contact term
# --------------------------------------------------------------------------

def test_under_matches_libero_exactly_under_rotation():
    rng = np.random.default_rng(2)
    site_xpos, site_xmat, size, other = _sample(rng)
    ref = _reference("under", site_xpos, site_xmat, size, other)
    _assert_both_outcomes(ref, "under")
    got = site_under(site_xpos, site_xmat, size, other)
    assert np.array_equal(got, ref), (
        f"{int((got != ref).sum())}/{len(ref)} disagreements with LIBERO"
    )


def test_under_test_has_teeth():
    """`under` uses `mat @ delta` and the UNROTATED size -- both differ from the
    'obviously correct' reading, and both must be exercised by these samples."""
    rng = np.random.default_rng(3)
    site_xpos, site_xmat, size, other = _sample(rng)
    ref = _reference("under", site_xpos, site_xmat, size, other)

    delta_t = np.einsum("nji,nj->ni", site_xmat, other - site_xpos)   # mat.T @ d
    transposed = (
        (size[2] - 0.005 < delta_t[:, 2]) & (delta_t[:, 2] < size[2] + 0.10)
        & np.all(np.abs(delta_t[:, :2]) < size[:2], axis=1)
    )
    assert not np.array_equal(transposed, ref), "the mat vs mat.T convention is untested"

    delta = np.einsum("nij,nj->ni", site_xmat, other - site_xpos)
    rot_size = np.abs(np.einsum("nij,j->ni", site_xmat, size))
    rotated_extent = (
        (rot_size[:, 2] - 0.005 < delta[:, 2]) & (delta[:, 2] < rot_size[:, 2] + 0.10)
        & np.all(np.abs(delta[:, :2]) < rot_size[:, :2], axis=1)
    )
    assert not np.array_equal(rotated_extent, ref), (
        "that `under` uses the UNrotated size (unlike `in_box`) is untested"
    )


def test_in_and_under_are_not_the_same_predicate():
    """Guards against wiring `in` and `on` to one implementation: they differ in
    the z window, so a task's goal kind must survive resolution."""
    rng = np.random.default_rng(4)
    site_xpos, site_xmat, size, other = _sample(rng)
    a = site_in_box(site_xpos, site_xmat, size, other)
    b = site_under(site_xpos, site_xmat, size, other)
    assert not np.array_equal(a, b)


# --------------------------------------------------------------------------
# articulation -- thresholds are probed out of LIBERO, never transcribed
# --------------------------------------------------------------------------

ARTICULATED = pytest.importorskip("libero.libero.envs.objects.articulated_objects")


@pytest.mark.parametrize(
    "cls_name,method",
    [
        ("Microwave", "is_open"), ("Microwave", "is_close"),
        ("WoodenCabinet", "is_open"), ("WoodenCabinet", "is_close"),
        ("ShortCabinet", "is_open"), ("ShortCabinet", "is_close"),
        ("FlatStove", "turn_on"),
    ],
)
def test_probed_interval_reproduces_libero(cls_name, method):
    obj = getattr(ARTICULATED, cls_name)()
    fn = getattr(obj, method)
    lo, hi = _accepting_interval(fn, -4.0, 4.0)
    grid = np.linspace(-3.9, 3.9, 2001)
    ref = np.array([bool(fn(float(q))) for q in grid])
    _assert_both_outcomes(ref, f"{cls_name}.{method}")
    got = _interval_gap(grid, (lo, hi)) <= 0.0
    bad = int((got != ref).sum())
    assert bad == 0, f"{cls_name}.{method}: {bad}/{len(grid)} disagreements"


def test_open_thresholds_really_point_opposite_ways():
    """The reason thresholds are probed rather than copied. If this ever fails,
    the classes have converged and the hazard note above is stale -- but do NOT
    replace probing with a table on that basis; probing costs nothing."""
    micro = _accepting_interval(ARTICULATED.Microwave().is_open, -4.0, 4.0)
    short = _accepting_interval(ARTICULATED.ShortCabinet().is_open, -4.0, 4.0)
    assert micro[0] == -np.inf and np.isfinite(micro[1]), micro
    assert short[1] == np.inf and np.isfinite(short[0]), short


def test_non_threshold_predicate_is_rejected_not_summarised():
    with pytest.raises(ValueError, match="non-contiguous"):
        _accepting_interval(lambda q: abs(q) > 1.0, -4.0, 4.0)
    with pytest.raises(ValueError, match="never true"):
        _accepting_interval(lambda q: False, -4.0, 4.0)


# --------------------------------------------------------------------------
# `on` between two bodies -- regression for the invented height ceiling
# --------------------------------------------------------------------------

def _on_spec(contact=True):
    """Minimal object-on-object spec: A at qpos[0:3], B static at the origin."""
    masks = None
    if contact:
        a = np.zeros(4, dtype=bool); a[0] = True
        b = np.zeros(4, dtype=bool); b[1] = True
        masks = (a, b)
    return [{
        "pred": "on", "A": "a", "B": "b",
        "tgtA": {"ref": "body", "adr": 0, "dadr": 0, "bid": 1, "name": "a"},
        "tgtB": {"ref": "body", "adr": None, "dadr": None, "bid": 0, "name": "b"},
        "adrA": 0, "dadrA": 0, "bidA": 1,
        "adrB": None, "dadrB": None, "bidB": 0,
        "xy_tol": 0.03, "contact_masks": masks,
    }]


def _verdict(specs, dz, contact_pair=(0, 1)):
    qpos = np.array([[0.0, 0.0, dz]], dtype=np.float64)
    static_xpos = np.zeros((2, 3))
    cw = np.zeros(1, dtype=np.int32)
    cg = np.array([contact_pair], dtype=np.int32)
    return bool(evaluate_goal_predicates(specs, qpos, static_xpos, None, None, cw, cg)[0][0])


def test_on_has_no_upper_bound_on_height():
    """LIBERO's `On` is `B_z <= A_z`, with NO ceiling. The `dz <= 0.02` band that
    used to be here made libero_goal t6 ("put the cream cheese in the bowl")
    score 0/6 against the checker: the object rests ~40 mm above the bowl origin.
    """
    specs = _on_spec()
    assert _verdict(specs, 0.0402) is True, "an object resting inside a bowl must count"
    assert _verdict(specs, 0.0) is True
    assert _verdict(specs, -0.01) is False, "below the support is not on it"


def test_on_requires_contact():
    """Removing the ceiling without adding contact would let the policy farm
    reward by hovering. Contact is what bounds it, exactly as LIBERO does."""
    specs = _on_spec()
    assert _verdict(specs, 0.0402, contact_pair=(2, 3)) is False   # unrelated pair
    assert _verdict(_on_spec(contact=False), 0.0402) is True       # no partner object


def test_contact_membership_is_symmetric():
    from warp_libero_reward import contact_between
    a = np.array([True, False, False]); b = np.array([False, True, False])
    for pair in ((0, 1), (1, 0)):
        got = contact_between((a, b), 1, np.zeros(1, dtype=np.int32),
                              np.array([pair], dtype=np.int32))
        assert bool(got[0]) is True, f"pair {pair} should match either way round"
    got = contact_between((a, b), 1, np.zeros(1, dtype=np.int32),
                          np.array([[0, 2]], dtype=np.int32))
    assert bool(got[0]) is False


def test_quantifier_any_vs_all():
    """`is_open` is ANY-of-joints, `is_close` is ALL-of-joints. On a one-joint
    object both readings agree, so this uses two joints on purpose."""
    accept = (0.10, np.inf)
    q = np.array([[0.15, 0.00], [0.00, 0.00], [0.15, 0.15]])
    gaps = np.stack([_interval_gap(q[:, i], accept) for i in range(2)], axis=1)
    assert (gaps <= 0).any(axis=1).tolist() == [True, False, True]    # any
    assert (gaps <= 0).all(axis=1).tolist() == [False, False, True]   # all


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
