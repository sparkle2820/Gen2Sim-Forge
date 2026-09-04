#!/usr/bin/env python3
"""Red proofs for the solid-coverage measurement.

Two rules this file exists to honour, both learned the expensive way:

  1. A gate that has never been shown to reject is decoration.
  2. **A red that turns out to be a crash is worse than no red**, because it
     looks like the judgement fired. `check_collision` once "rejected" a bad
     asset via a TypeError on `float(model.geom_size[g])`, and the mutation
     proof is what exposed it. So every rejection here is asserted to be a
     ValueError carrying the expected REASON, and `assert_judgement_not_crash`
     re-raises anything else.

Everything is built from primitives with known answers -- a box whose exact
decomposition we choose ourselves -- so "the measurement is right" is checkable
rather than plausible.
"""
from __future__ import annotations

import os
import sys
import traceback

import numpy as np
import trimesh

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _modpath import setup as _modpath_setup; _modpath_setup()
import coacd_solid_metrics as CSM
from coacd_surface_metrics import exterior_mesh, deterministic_points, directed_distances

CRASH_TYPES = (TypeError, AttributeError, IndexError, KeyError, NameError,
               ZeroDivisionError, ImportError)


class _Reject:
    """Context manager that demands a ValueError whose message names the reason."""

    def __init__(self, must_contain):
        self.must_contain = must_contain
        self.error = None

    def __enter__(self):
        return self

    def __exit__(self, et, ev, tb):
        if et is None:
            raise AssertionError(f"expected a rejection mentioning {self.must_contain!r}, "
                                 f"but nothing was raised")
        if issubclass(et, CRASH_TYPES):
            raise AssertionError(
                f"the 'rejection' was a CRASH ({et.__name__}: {ev}), not a judgement. "
                f"That is the check_collision/TypeError trap.\n"
                + "".join(traceback.format_exception(et, ev, tb)))
        if not issubclass(et, ValueError):
            return False
        if self.must_contain not in str(ev):
            raise AssertionError(
                f"rejected, but for the wrong reason: expected {self.must_contain!r}, "
                f"got {ev}")
        self.error = ev
        return True


def rejects(must_contain):
    return _Reject(must_contain)


# ---------------------------------------------------------------------------
# fixtures with KNOWN answers
# ---------------------------------------------------------------------------

def closed_box(sx=0.10, sy=0.08, sz=0.06):
    return trimesh.creation.box(extents=(sx, sy, sz))


def open_shell(fraction_removed=0.5):
    """A real open mesh: a sphere with a fraction of its faces deleted."""
    m = trimesh.creation.icosphere(subdivisions=3, radius=0.05)
    keep = np.ones(len(m.faces), bool)
    keep[: int(len(m.faces) * fraction_removed)] = False
    m.update_faces(keep)
    m.remove_unreferenced_vertices()
    return m


def split_with_gap(gap):
    """Split a box into two parts separated by `gap` -- a KNOWN internal void.

    This is the exact defect shape: the two facing walls are interface surfaces
    deep inside the object, and the old tool keeps both of them.
    """
    sx, sy, sz = 0.10, 0.08, 0.06
    half = (sx - gap) / 2.0
    a = trimesh.creation.box(extents=(half, sy, sz))
    a.apply_translation((-(half / 2 + gap / 2), 0, 0))
    b = trimesh.creation.box(extents=(half, sy, sz))
    b.apply_translation((+(half / 2 + gap / 2), 0, 0))
    return [a, b]


def inflated_parts(scale):
    p = trimesh.creation.box(extents=(0.10 * scale, 0.08 * scale, 0.06 * scale))
    return [p]


# ---------------------------------------------------------------------------
# 1. the containment guard
# ---------------------------------------------------------------------------

def test_containment_guard_accepts_a_closed_mesh():
    rep = CSM.assert_containment_reliable(closed_box())
    assert rep["agreement"] >= CSM.MIN_CONTAINMENT_AGREEMENT, rep
    return rep


def test_containment_guard_rejects_a_half_open_shell():
    with rejects("too open") as r:
        CSM.assert_containment_reliable(open_shell(0.5))
    return str(r.error)


def test_containment_guard_red_is_a_judgement_not_a_crash():
    """Explicitly: the guard must not be firing because trimesh threw."""
    try:
        CSM.assert_containment_reliable(open_shell(0.5))
    except ValueError as e:
        assert "agrees with known answers" in str(e), str(e)
        return
    except Exception as e:
        raise AssertionError(f"guard raised {type(e).__name__}, not a judgement: {e}")
    raise AssertionError("guard did not fire on a half-open shell")


# ---------------------------------------------------------------------------
# 2. the core claim: interface walls no longer count as the object's surface
# ---------------------------------------------------------------------------

def test_old_tool_reports_a_huge_error_on_a_known_internal_void():
    """Ground truth: the collision solid IS the box, minus a 1 mm slit.
    The true surface error is ~the gap. The old tool must report ~half the box."""
    src = closed_box()
    parts = split_with_gap(0.001)
    cand, ext = exterior_mesh(parts, float(np.linalg.norm(src.extents)) * 1e-8)
    pts = deterministic_points(cand, 4000, 1000, 1)
    d = directed_distances(src, pts)
    diag = float(np.linalg.norm(src.extents))
    assert ext["internal_or_shared_faces_removed"] == 0, ext
    assert d.max() / diag > 0.15, f"expected the old tool to blow up, got {d.max()/diag}"
    return {"normalized": d.max() / diag, "max_mm": d.max() * 1e3, "ext": ext}


def test_new_measure_is_not_fooled_by_the_same_void():
    src = closed_box()
    parts = split_with_gap(0.001)
    r = CSM.measure_solid_coverage(src, parts, surface_samples=3000, vertex_samples=500)
    # true error is bounded by the gap (1 mm) against a 0.1414 m diagonal
    assert r["over_coverage_normalized"] < 0.02, r
    assert r["under_coverage_normalized"] < 0.02, r
    return r


def test_new_measure_still_catches_real_over_coverage():
    """A collision solid 20% too big MUST be refused -- the fix must not be
    'call everything fine'."""
    src = closed_box()
    r = CSM.measure_solid_coverage(src, inflated_parts(1.20),
                                   surface_samples=3000, vertex_samples=500)
    assert r["over_coverage_normalized"] > 0.05, r
    return r


def test_new_measure_still_catches_real_under_coverage():
    src = closed_box()
    r = CSM.measure_solid_coverage(src, inflated_parts(0.80),
                                   surface_samples=3000, vertex_samples=500)
    assert r["under_coverage_normalized"] > 0.05, r
    return r


def test_gap_size_moves_the_new_measure_the_right_way():
    """A 10 mm void is a real defect and must NOT be waved through; a 0.1 mm
    void is manufacturing noise and must be. The measure has to be monotone."""
    src = closed_box()
    out = {}
    for gap in (0.0001, 0.001, 0.010):
        r = CSM.measure_solid_coverage(src, split_with_gap(gap),
                                       surface_samples=3000, vertex_samples=500)
        out[gap] = r["under_coverage_normalized"]
    assert out[0.0001] <= out[0.001] <= out[0.010], out
    return out


# ---------------------------------------------------------------------------
# 3. mutation proof
# ---------------------------------------------------------------------------

def mutate_inside_mask():
    """Neutralise the inside-test (treat every candidate point as outside).

    The known-void case must go back to FAILING. If it still passes, the inside
    mask is not what makes the fix work and this module is decoration.
    """
    import trimesh as _tm
    src = closed_box()
    parts = split_with_gap(0.001)
    real = _tm.Trimesh.contains

    def all_outside(self, points):
        return np.zeros(len(points), dtype=bool)

    try:
        _tm.Trimesh.contains = all_outside
        r = CSM.measure_solid_coverage(src, parts, surface_samples=3000,
                                       vertex_samples=500,
                                       containment_floor=0.0)   # guard needs contains too
        return r["over_coverage_normalized"] > 0.15
    finally:
        _tm.Trimesh.contains = real


def mutate_containment_floor():
    """Drop the reliability floor to 0: the half-open shell must be accepted."""
    try:
        CSM.assert_containment_reliable(open_shell(0.5), minimum=0.0)
        return True
    except ValueError:
        return False


# ---------------------------------------------------------------------------
# runner
# ---------------------------------------------------------------------------

def main():
    results = {}
    npass = nfail = 0
    print("=" * 76)
    print("RED / GREEN  —— solid coverage measurement")
    print("=" * 76)
    for name, fn in sorted(globals().items()):
        if not name.startswith("test_") or not callable(fn):
            continue
        try:
            results[name] = fn()
            print(f"  PASS  {name}")
            if results[name] is not None:
                print(f"          -> {results[name]}")
            npass += 1
        except Exception as exc:
            print(f"  FAIL  {name}: {type(exc).__name__}: {exc}")
            traceback.print_exc()
            nfail += 1
    print(f"\n{npass} passed, {nfail} failed")

    print("\n" + "=" * 76)
    print("MUTATION PROOF —— neutralise the mechanism, the bad case must return")
    print("=" * 76)
    bad = 0
    for label, fn in (("inside-mask", mutate_inside_mask),
                      ("containment-floor", mutate_containment_floor)):
        try:
            got = fn()
        except Exception as exc:
            got = f"ERROR {type(exc).__name__}: {exc}"
        if got is True:
            print(f"  OK    {label:<20} defect returns once the mechanism is removed")
        else:
            print(f"  ⚠ DECORATION? {label:<20} {got}")
            bad += 1
    print(f"\nmutation proof: {bad} mechanism(s) look decorative")
    return 1 if (nfail or bad) else 0


if __name__ == "__main__":
    sys.exit(main())
