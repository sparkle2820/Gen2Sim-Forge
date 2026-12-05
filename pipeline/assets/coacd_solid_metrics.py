#!/usr/bin/env python3
"""Collision-vs-visual fidelity measured between SOLIDS, not between face soups.

## The defect this replaces

`coacd_surface_metrics.exterior_mesh` builds the "candidate surface" by dropping
every part face whose centroid is inside-or-on ANOTHER part, at
`tolerance = max(bbox_diag * 1e-8, 1e-12)` -- about 2.8 nanometres on a 0.28 m
object. CoACD's parts do not abut to nanometre precision. Measured 2026-08-20
over three YCB decompositions, the signed distance from each face centroid to
the nearest other part:

    003_cracker_box  p1 0.0068 mm  p5 0.0505 mm  p10 0.5926 mm  p25 14.19 mm
    013_apple        p1 0.0042 mm  p5 0.0411 mm  p10 0.3342 mm  p25  2.30 mm
    025_mug          p1 -1.349 mm  p5 -0.2463 mm p10 0.0022 mm  p25  0.267 mm

    faces within 1 um of another part:  cracker_box 0 / 3498

So essentially NO interface face is removed, and the walls where two parts meet
-- which sit deep inside the object -- are measured against the object's OUTER
surface. On the cracker box that turns a 5 mm error into a 31 mm one.

## Why the fix is not a bigger tolerance

The distance distribution above is CONTINUOUS. There is no value that separates
"interface face" from "real surface face": at 1e-5 m it removes 56 of 3498
faces, at 1e-3 m it removes 393, and the measured Hausdorff walks smoothly from
0.11124 to 0.01806 as the knob turns. **Picking the knob setting that makes
assets pass is tuning the pass rate, not measuring the asset.**

## The criterion that has no knob

    A candidate surface point that lies INSIDE the source solid cannot be
    over-coverage. Over-coverage means the collision solid sticks out past the
    visual surface; a point inside the visual solid is not sticking out of it,
    by definition.

Interface walls are inside the source solid -- that is what "interface" means.
Measured on the same three assets, of the far-error candidate points:

    003_cracker_box  100.0% inside the source solid   (n=259)
    013_apple        100.0% inside the source solid   (n=534)
    055_baseball       0.0%                            (n=294, part_count==1,
                                                        so it has no interfaces)

The two errors are then separate quantities with separate meanings, which is
also an improvement over folding them into one symmetric number:

    under_coverage   source surface -> candidate SOLID   (collision recedes:
                     fingers pass through what you can see)
    over_coverage    candidate surface outside the source solid -> source
                     surface (collision protrudes: phantom contacts, failed
                     grasps)

## ⚠ The inside-test is approximate, so it is GUARDED

Winding-number containment on an open scan is an estimate. `assert_containment_
reliable` measures it against known answers -- points pushed off the surface
along their own normals, where the truth is known by construction -- and RAISES
when the agreement is too low. An unreliable containment silently converts
over-coverage into under-coverage, which is the same shape of failure as every
other silent defect in this repo, so it is refused rather than reported.

`coacd_surface_metrics.measure_surface_hausdorff` is left exactly as it is.
Historical numbers were produced by it and must keep reproducing.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh

ALGORITHM = "solid_over_under_coverage_v1"

# Reliability floor for the winding-number containment test. Calibrated below in
# `calibrate_containment` -- NOT chosen. The control points are surface samples
# displaced along their own outward normal by `PROBE_OFFSET_FRAC` of the bbox
# diagonal, so the correct answer is known by construction: outward-displaced is
# outside, inward-displaced is inside.
PROBE_OFFSET_FRAC = 0.01
MIN_CONTAINMENT_AGREEMENT = 0.90


def _as_mesh(m):
    if isinstance(m, trimesh.Trimesh):
        return m
    loaded = trimesh.load(m, force="mesh", process=False)
    if isinstance(loaded, trimesh.Scene):
        loaded = trimesh.util.concatenate(tuple(loaded.geometry.values()))
    return loaded


def containment_agreement(source: trimesh.Trimesh, n_probe: int = 2000,
                          offset_frac: float = PROBE_OFFSET_FRAC,
                          seed: int = 0) -> dict:
    """How often does the inside-test agree with a known answer?

    Control points are built so the truth is not in doubt: take surface samples,
    step OUT along the face normal (must read outside) and IN along it (must
    read inside). On a closed mesh this is exact; on an open scan it degrades,
    and the degradation is what this returns.
    """
    src = _as_mesh(source)
    diag = float(np.linalg.norm(src.extents))
    if diag <= 0:
        raise ValueError("degenerate source: zero extent")
    pts, face_idx = trimesh.sample.sample_surface(src, n_probe, seed=seed)
    n = np.asarray(src.face_normals, dtype=np.float64)[face_idx]
    step = diag * offset_frac
    outward = np.asarray(pts, dtype=np.float64) + n * step
    inward = np.asarray(pts, dtype=np.float64) - n * step
    out_in = src.contains(outward)     # should be all False
    in_in = src.contains(inward)       # should be all True
    agree = (np.count_nonzero(~out_in) + np.count_nonzero(in_in)) / (2.0 * len(pts))
    return {
        "n_probe": int(n_probe),
        "offset_frac": float(offset_frac),
        "offset_m": float(step),
        "outward_correct": float(np.mean(~out_in)),
        "inward_correct": float(np.mean(in_in)),
        "agreement": float(agree),
    }


def assert_containment_reliable(source, *, minimum: float = None,
                                n_probe: int = 2000, seed: int = 0) -> dict:
    """門禁. Refuse to measure over-coverage when the inside-test cannot be trusted.

    Raises rather than returning a flag: a caller handed an unreliable
    containment mask produces an over-coverage number that is quietly a
    different quantity, and `CONTEXT.md` is explicit that a check which reports
    and continues is not a gate.
    """
    minimum = MIN_CONTAINMENT_AGREEMENT if minimum is None else minimum
    rep = containment_agreement(source, n_probe=n_probe, seed=seed)
    if rep["agreement"] < minimum:
        raise ValueError(
            f"containment test agrees with known answers only "
            f"{rep['agreement']:.3f} of the time (floor {minimum}); outward "
            f"{rep['outward_correct']:.3f} inward {rep['inward_correct']:.3f}. "
            f"The source is too open for a winding-number inside-test, so "
            f"over-coverage cannot be separated from under-coverage on it.")
    return rep


def inside_any_convex(parts_planes, points, batch: int = 8192) -> np.ndarray:
    """Exact inside-test for a union of CONVEX parts: max signed plane distance <= 0.

    Exact and cheap because the parts are convex by construction (the watertight
    gate refuses any that are not). No winding number, no tolerance.
    """
    pts = np.asarray(points, dtype=np.float64)
    inside = np.zeros(len(pts), dtype=bool)
    for normals, offsets in parts_planes:
        for s in range(0, len(pts), batch):
            e = min(s + batch, len(pts))
            todo = ~inside[s:e]
            if not todo.any():
                continue
            sub = pts[s:e][todo]
            hit = np.max(sub @ normals.T - offsets[None, :], axis=1) <= 0.0
            idx = np.flatnonzero(todo)
            inside[s + idx[hit]] = True
    return inside


def distance_to_solid(parts, points) -> np.ndarray:
    """Distance from each point to the UNION of convex parts. Zero inside.

    One proximity query against the concatenated part surfaces, plus an exact
    convex inside-test -- for a point OUTSIDE the union, distance-to-solid and
    distance-to-surface are the same number, so nothing is lost. The first
    version ran a separate `ProximityQuery` per part and did not finish a single
    20-part asset in several minutes.

    Computed against the parts directly, so it needs no exterior extraction and
    therefore cannot be polluted by interface faces.
    """
    from coacd_surface_metrics import outward_planes

    pts = np.asarray(points, dtype=np.float64)
    meshes = [_as_mesh(p) for p in parts]
    union = trimesh.util.concatenate(tuple(meshes))
    _, d, _ = trimesh.proximity.closest_point(union, pts)
    d = np.asarray(d, dtype=np.float64)
    inside = inside_any_convex([outward_planes(m) for m in meshes], pts)
    d[inside] = 0.0
    return d


def measure_solid_coverage(source, parts, *, surface_samples: int = 20_000,
                           vertex_samples: int = 10_000, seed: int = 0,
                           containment_floor: float = None) -> dict:
    """Under-coverage and over-coverage, as two separate numbers.

    Both are normalised by the source bbox diagonal, the same denominator
    `coacd_surface_metrics` uses and the same one `docs/06 §3`'s "相对单位"
    column uses (black bowl 3.34 mm / 166.3 mm = 0.0201) -- so the numbers stay
    comparable to the threshold that came from there. Changing the denominator
    while changing the measurement would make the comparison meaningless.
    """
    from coacd_surface_metrics import deterministic_points, directed_distances

    src = _as_mesh(source)
    parts = [_as_mesh(p) for p in parts]
    diag = float(np.linalg.norm(np.asarray(src.extents, dtype=np.float64)))
    if not np.isfinite(diag) or diag <= 0:
        raise ValueError(f"invalid source bbox diagonal: {diag}")

    reliability = assert_containment_reliable(
        src, minimum=containment_floor, seed=seed)

    # --- under-coverage: source surface -> candidate solid
    src_pts = deterministic_points(src, surface_samples, vertex_samples, seed)
    under = distance_to_solid(parts, src_pts)

    # --- over-coverage: candidate surface OUTSIDE the source solid -> source
    cand_pts, keep_frac = [], []
    for i, p in enumerate(parts):
        n = max(200, int(surface_samples / max(len(parts), 1)))
        q = deterministic_points(p, n, min(vertex_samples, len(p.vertices)), seed + 1 + i)
        cand_pts.append(q)
    cand_pts = np.concatenate(cand_pts, axis=0)
    inside_src = src.contains(cand_pts)
    outside = cand_pts[~inside_src]
    if len(outside) == 0:
        over = np.zeros(1)
    else:
        over = directed_distances(src, outside)

    return {
        "format_version": 1,
        "algorithm": ALGORITHM,
        "semantics": (
            "under_coverage: source surface samples to the union of convex "
            "parts (0 inside). over_coverage: part surface samples that lie "
            "OUTSIDE the source solid, to the source surface. Both normalised "
            "by the source bbox diagonal."),
        "source_bbox_diagonal": diag,
        "containment_reliability": reliability,
        "part_count": len(parts),
        "under_coverage_max": float(under.max()),
        "under_coverage_p99": float(np.quantile(under, 0.99)),
        "under_coverage_normalized": float(under.max() / diag),
        "over_coverage_max": float(over.max()),
        "over_coverage_p99": float(np.quantile(over, 0.99)),
        "over_coverage_normalized": float(over.max() / diag),
        "symmetric_normalized": float(max(under.max(), over.max()) / diag),
        "candidate_points": int(len(cand_pts)),
        "candidate_points_inside_source": int(inside_src.sum()),
        "candidate_points_outside_source": int(len(outside)),
    }


def calibrate_containment(sources, n_probe: int = 2000) -> list:
    """Run `containment_agreement` over a real population.

    The floor `MIN_CONTAINMENT_AGREEMENT` must be an observed number, not a
    hoped-for one -- this is how it is observed.
    """
    out = []
    for s in sources:
        try:
            rep = containment_agreement(s, n_probe=n_probe)
            rep["source"] = str(s)
        except Exception as exc:                                   # noqa: BLE001
            rep = {"source": str(s), "error": f"{type(exc).__name__}: {exc}"}
        out.append(rep)
    return out
