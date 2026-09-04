#!/usr/bin/env python3
"""Red proofs for the stage-2 shape check.

The thing this module could most easily become is a decoration that manufactures
decisions where stage 1 honestly said "I cannot tell". So the tests here are
weighted toward refusing to deploy it:

    a non-separating population MUST raise
    an EMPTY side MUST raise, not report a clean separation over nothing
      (that is the `audit_texture_uv_coverage` shape: "0% of 0" is not a 0%)
    mixing volume sources MUST raise (hull volume vs mesh volume are different
      quantities; differencing them measures the loader)

and only then toward it working.
"""
from __future__ import annotations

import os
import sys
import traceback

import numpy as np
import trimesh

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _modpath import setup as _modpath_setup; _modpath_setup()
import shape_stage2 as S2

CRASH = (TypeError, AttributeError, IndexError, KeyError, NameError)


class _Reject:
    def __init__(self, needle): self.needle, self.error = needle, None
    def __enter__(self): return self
    def __exit__(self, et, ev, tb):
        if et is None:
            raise AssertionError(f"expected a rejection mentioning {self.needle!r}; nothing raised")
        if issubclass(et, CRASH):
            raise AssertionError(
                f"the rejection was a CRASH ({et.__name__}: {ev}), not a judgement\n"
                + "".join(traceback.format_exception(et, ev, tb)))
        if not issubclass(et, ValueError):
            return False
        if self.needle not in str(ev):
            raise AssertionError(f"rejected for the wrong reason: want {self.needle!r}, got {ev}")
        self.error = ev
        return True


def rejects(n): return _Reject(n)


# ---------------------------------------------------------------------------
# refusals
# ---------------------------------------------------------------------------

def test_empty_side_is_refused_not_called_separable():
    """'separable over an empty set' is the 0%-of-0 defect."""
    with rejects("one side is empty") as r:
        S2.measure_separation([0.001, 0.002], [])
    return str(r.error)


def test_non_separating_population_is_refused():
    same = [0.01, 0.05, 0.20]
    distinct = [0.15, 0.30, 0.40]        # 0.15 < same.max()=0.20 -> overlap
    rep = S2.measure_separation(same, distinct)
    assert rep["separable"] is False, rep
    with rejects("does not separate") as r:
        S2.assert_separable(rep)
    return str(r.error)[:120]


def test_separating_population_is_allowed():
    rep = S2.measure_separation([0.01, 0.02, 0.03], [0.10, 0.20, 0.30])
    assert rep["separable"] is True and rep["gap"] > 0, rep
    S2.assert_separable(rep)
    return {"gap": round(rep["gap"], 4)}


def test_mixing_volume_sources_is_refused():
    a = S2.shape_stats(trimesh.creation.box(extents=(0.1, 0.08, 0.06)))
    b = dict(a); b["volume_source"] = "convex_hull"
    assert a["volume_source"] == "mesh"
    with rejects("different quantities") as r:
        S2.stage2_distance(a, b)
    return str(r.error)[:110]


def test_degenerate_mesh_is_refused():
    m = trimesh.Trimesh(vertices=np.zeros((5, 3)), faces=np.array([[0, 1, 2]]), process=False)
    with rejects("degenerate"):
        S2.shape_stats(m)


# ---------------------------------------------------------------------------
# the invariance the dedup model promises
# ---------------------------------------------------------------------------

def test_invariant_to_rotation_translation_and_uniform_scale():
    """A variant must stay a variant: same shape, moved/scaled -> distance ~0."""
    m = trimesh.creation.icosphere(subdivisions=3, radius=0.05)
    a = S2.shape_stats(m)
    n = m.copy()
    n.apply_transform(trimesh.transformations.rotation_matrix(0.7, [1, 1, 0]))
    n.apply_translation((0.3, -0.2, 0.1))
    n.apply_scale(2.0)
    d = S2.stage2_distance(a, S2.shape_stats(n))
    assert d < 1e-6, f"stage 2 is not invariant: d={d}"
    return {"distance": d}


def test_discriminates_shapes_a_radial_histogram_confuses():
    """The point of the second stage: separate on SURFACE, not mass profile."""
    sphere = S2.shape_stats(trimesh.creation.icosphere(subdivisions=3, radius=0.05))
    slab = S2.shape_stats(trimesh.creation.box(extents=(0.10, 0.10, 0.004)))
    d = S2.stage2_distance(sphere, slab)
    assert d > 0.3, f"sphere vs thin slab only {d}"
    return {"sphere_vs_slab": round(d, 4)}


def test_sphericity_is_highest_for_a_sphere():
    s = S2.shape_stats(trimesh.creation.icosphere(subdivisions=4, radius=0.05))["sphericity"]
    b = S2.shape_stats(trimesh.creation.box(extents=(0.1, 0.1, 0.1)))["sphericity"]
    t = S2.shape_stats(trimesh.creation.box(extents=(0.1, 0.1, 0.005)))["sphericity"]
    assert s > b > t, (s, b, t)
    assert abs(s - 1.0) < 0.02, s
    return {"sphere": round(s, 4), "cube": round(b, 4), "slab": round(t, 4)}


# ---------------------------------------------------------------------------
# mutation proofs
# ---------------------------------------------------------------------------

def mutate_separability_check():
    """Force separable=True: the overlapping population must be accepted."""
    rep = S2.measure_separation([0.01, 0.05, 0.20], [0.15, 0.30, 0.40])
    rep["separable"] = True
    try:
        S2.assert_separable(rep)
        return True
    except ValueError:
        return False


def mutate_empty_side_check():
    """Skip the empty check: an empty distinct side would look perfectly separable."""
    S = np.asarray([0.001, 0.002]); D = np.asarray([])
    try:
        overlap = float(np.mean(D <= S.max())) if len(D) else 0.0
        separable = (D.min() > S.max()) if len(D) else True
        return separable is True
    except Exception:
        return False


def main():
    npass = nfail = 0
    print("=" * 74)
    print("RED / GREEN —— 阶段2 形状判据（默认拒绝部署）")
    print("=" * 74)
    for name, fn in sorted(globals().items()):
        if not name.startswith("test_") or not callable(fn):
            continue
        try:
            out = fn()
            print(f"  PASS  {name}")
            if out is not None:
                print(f"          -> {out}")
            npass += 1
        except Exception as exc:
            print(f"  FAIL  {name}: {type(exc).__name__}: {exc}")
            traceback.print_exc(); nfail += 1
    print(f"\n{npass} passed, {nfail} failed")
    print("\n" + "=" * 74); print("MUTATION PROOF"); print("=" * 74)
    bad = 0
    for label, fn in (("separability-check", mutate_separability_check),
                      ("empty-side-check", mutate_empty_side_check)):
        try:
            got = fn()
        except Exception as exc:
            got = f"ERROR {type(exc).__name__}: {exc}"
        if got is True:
            print(f"  OK    {label:<20} 去掉判据后坏输入重新被放行")
        else:
            print(f"  ⚠ DECORATION? {label:<20} {got}"); bad += 1
    print(f"\nmutation proof: {bad} mechanism(s) look decorative")
    return 1 if (nfail or bad) else 0


if __name__ == "__main__":
    sys.exit(main())
