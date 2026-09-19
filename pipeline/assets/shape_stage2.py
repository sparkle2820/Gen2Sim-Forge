#!/usr/bin/env python3
"""A second-stage shape check for pairs the descriptor cannot decide.

## Why a second stage rather than a different tolerance

Measured 2026-08-20 on 40 GSO meshes, the two distance distributions OVERLAP:

    KNOWN-SAME      p50 0.00709   p99 0.07300   max 0.07536
    KNOWN-DISTINCT  min 0.05820   p1 0.05956    p5 0.11111   p50 0.29925

There is no gap, so no threshold placement can avoid both false merges and
discarded geometry. Moving `SIMILAR_OBJECT_FLOOR` (itself calibrated from ONE
sample -- LIBERO's two mugs at 0.1077) only chooses which way to be wrong.

So this does not touch any tolerance. It adds a SECOND, statistically
independent measurement, applied only to pairs stage 1 marks UNCERTAIN.

## What makes it independent

`asset_registry.geometry_descriptor` is (3 covariance eigenvalues, 16-bin radial
histogram). Both describe how mass is distributed about the centroid. The
statistics here describe the SURFACE instead:

    sphericity   pi^(1/3) * (6V)^(2/3) / A   -- the isoperimetric quotient.
                 1.0 for a sphere, lower the rougher or more concave the
                 surface. A radial histogram is nearly blind to this: two shapes
                 with the same mass-vs-radius profile can differ hugely in area.
    v_over_r3    V / R^3   (R = rms radius)
    a_over_r2    A / R^2

All three are invariant to rigid transform and uniform scale, which is the same
invariance class `geometry_hash` promises, so a variant stays a variant.

⚠ **This module is a PROPOSAL until `measure_separation` says otherwise.**
Adding a second stage that does not separate is worse than nothing: it converts
"the descriptor could not decide" into a decision with no evidence behind it.
`measure_separation()` is the same experiment that condemned stage 1, applied to
stage 2, and it must be run on the population being ingested -- not once, and
not on a different population.
"""
from __future__ import annotations

import math
from typing import Dict, Sequence

import numpy as np


def shape_stats(mesh) -> Dict[str, float]:
    """Rigid- and scale-invariant surface statistics of one mesh."""
    import trimesh

    m = mesh
    if not isinstance(m, trimesh.Trimesh):
        # weld by position on load: the `is_watertight` test below picks mesh volume or
        # convex-hull volume, and under a plain `merge_vertices()` every UV-seamed export
        # fails it -- 0 of 40 LIBERO meshes read as watertight that way, 26 of 40 under
        # this weld.  Falling back to the hull for a closed mesh is a silent 换分母.
        from mesh_weld import load_welded
        m = load_welded(m, concatenate_scene=True)
    v = np.asarray(m.vertices, dtype=np.float64)
    if len(v) < 4:
        raise ValueError("degenerate mesh: fewer than 4 vertices")
    c = v - v.mean(axis=0)
    R = float(np.sqrt((c ** 2).sum(axis=1).mean()))
    if R <= 0:
        raise ValueError("degenerate mesh: zero rms radius")
    A = float(abs(m.area))
    # A non-watertight scan has no signed volume worth trusting; the convex hull
    # volume is well defined for every mesh and is what MuJoCo would collide
    # anyway. Recording WHICH was used matters -- mixing the two across a
    # comparison would be the 换分母 mistake in miniature.
    if m.is_watertight:
        V, vol_src = float(abs(m.volume)), "mesh"
    else:
        V, vol_src = float(abs(m.convex_hull.volume)), "convex_hull"
    if A <= 0 or V <= 0:
        raise ValueError(f"degenerate mesh: area={A} volume={V}")
    sphericity = (math.pi ** (1.0 / 3.0)) * ((6.0 * V) ** (2.0 / 3.0)) / A
    return {"sphericity": sphericity, "v_over_r3": V / R ** 3,
            "a_over_r2": A / R ** 2, "volume_source": vol_src}


# ⚠ Sorted AABB extents were in this tuple in the first version and are NOT
# here now. `test_invariant_to_rotation_translation_and_uniform_scale` caught
# it: a rotated icosphere scored 1.5e-3 instead of ~0, because an AXIS-ALIGNED
# bounding box is not rotation invariant. That is the same error the frame gate
# already paid for (MuJoCo rotates meshes onto their principal axes, so
# comparing AABBs across the compiler reported a scale error where there was
# none). Dropping them also improves the independence this stage is for: bbox
# extents are close cousins of stage 1's covariance eigenvalues, which ARE
# properly invariant and already carry that information.
STAGE2_KEYS = ("sphericity", "v_over_r3", "a_over_r2")


def stage2_distance(a: Dict[str, float], b: Dict[str, float]) -> float:
    """Max RELATIVE difference across the independent statistics.

    Relative, not absolute: the quantities have different natural magnitudes
    (sphericity ~0.5, a_over_r2 ~10), and an absolute max would be whichever one
    happens to be biggest.
    """
    if a.get("volume_source") != b.get("volume_source"):
        raise ValueError(
            f"volume came from {a.get('volume_source')} on one side and "
            f"{b.get('volume_source')} on the other; those are different "
            f"quantities and differencing them measures the loader, not the shape")
    d = 0.0
    for k in STAGE2_KEYS:
        denom = max(abs(a[k]), abs(b[k]), 1e-12)
        d = max(d, abs(a[k] - b[k]) / denom)
    return float(d)


def measure_separation(same_pairs: Sequence[float],
                       distinct_pairs: Sequence[float]) -> dict:
    """Is there a gap between same-shape and distinct-shape distances?

    Returns the same verdict shape the stage-1 experiment produced, so the two
    are directly comparable. `separable` False means: do not deploy this stage.
    """
    S = np.asarray(list(same_pairs), dtype=np.float64)
    D = np.asarray(list(distinct_pairs), dtype=np.float64)
    if len(S) == 0 or len(D) == 0:
        raise ValueError(
            "separation needs both known-same and known-distinct pairs; "
            "one side is empty, so there is nothing to compare")
    overlap = float(np.mean(D <= S.max()))
    return {
        "n_same": int(len(S)), "n_distinct": int(len(D)),
        "same_max": float(S.max()), "same_p50": float(np.percentile(S, 50)),
        "same_p99": float(np.percentile(S, 99)),
        "distinct_min": float(D.min()), "distinct_p1": float(np.percentile(D, 1)),
        "distinct_p5": float(np.percentile(D, 5)),
        "distinct_p50": float(np.percentile(D, 50)),
        "gap": float(D.min() - S.max()),
        "separable": bool(D.min() > S.max()),
        "distinct_below_same_max_frac": overlap,
    }


def assert_separable(report: dict, *, what: str = "stage 2") -> None:
    """門禁: refuse to deploy a stage that does not separate.

    Raises rather than warns, for the reason in the module docstring: a
    non-separating second stage manufactures decisions out of nothing, which is
    strictly worse than returning UNCERTAIN.
    """
    if not report["separable"]:
        raise ValueError(
            f"{what} does not separate on this population: known-distinct min "
            f"{report['distinct_min']:.5f} <= known-same max "
            f"{report['same_max']:.5f} ({100 * report['distinct_below_same_max_frac']:.1f}% "
            f"of distinct pairs fall at or below the worst same-shape pair). "
            f"Deploying it would convert 'cannot decide' into a decision with no "
            f"evidence behind it.")
