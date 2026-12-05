#!/usr/bin/env python3
"""Silhouette / depth-edge / occlusion agreement between the two asset faces.

A Gen2Sim2Real asset has two faces: a physics face (canonical mesh, CoACD hulls,
MJCF) and a rendering face (3DGS), which are supposed to be the same object
expressed twice in one frame.  Every gate in ``gates.json`` today compares a
*mesh* render against another *mesh* render -- same renderer, same geometry --
and is therefore calibrated at IoU exactly 1.0 and edge chamfer exactly 0.0 px.
Nothing yet asks the question those numbers cannot reach:

    does the thing the policy SEES sit where the thing the policy TOUCHES is?

That is what this module measures, and it needs its own thresholds: a soft
volumetric representation compared against a hard rasterised one never reaches
the R0 population's numbers, so reusing the R0 thresholds would reject every
3DGS ever trained.

Three sub-gates, deliberately non-overlapping:

G1 silhouette   Outer contour only, on hole-FILLED masks: IoU and symmetric
                edge chamfer p95.  Catches a rendering face that is the wrong
                size, in the wrong place, or fringed with floaters.

G2 depth-edge   Directed chamfer from mesh interior depth discontinuities to
                the GS ones -- "does every real discontinuity have a rendered
                one near it".  Interior only, ON PURPOSE, so it cannot restate
                G1.  This is what catches a rendering face with the right
                outline and the wrong insides: a bowl whose rim sits too low, a
                mug whose handle opening has been bridged shut.

G3 occlusion    Two questions the first two cannot ask.
                (a) hole_alpha_p95: where the mesh leaves background visible
                    THROUGH the object, the GS must stay transparent.
                (b) occlusion_order_agreement: at interior depth edges, does
                    the GS depth rise in the same direction the mesh depth
                    rises?  This is "does the rendering face agree about which
                    surface is in front", which is what a policy reads when it
                    decides what it can reach.

Five ways an earlier draft of this module measured the wrong thing, each fixed
here and pinned by a test, because each produced plausible-looking numbers:

* ``mask ^ erosion(mask)`` includes the boundary of every through-hole, so the
  "silhouette" chamfer was driven by the mug handle's inner rim -- G1 and G3
  sharing a failure mode, which is exactly what the disjointness above is for.
  G1 now works on ``binary_fill_holes`` output; holes belong to G3 alone.
* p95 of alpha over a whole through-hole reports the blur rim where the
  object's own gaussians bleed inward, not whether the hole is filled.  The
  hole is eroded first, and holes too small to survive erosion are not judged.
* A measurement that FAILED was stored as NaN, dropped by the aggregator and
  reported as "not applicable" -- so a candidate whose interior depth was
  flattened to nothing passed the gate.  Status is now explicit; see the
  status constants below.
* A chamfer over a view carrying a handful of edge pixels is noise, and
  worst-case aggregation promotes that noise to the reported number (one A01
  view produced 414 px).  Views below ``MIN_DEPTH_EDGE_PX`` are not scored.
* Gating the worst view ALONE, with thresholds fitted to a 2 mm offset, looked
  like a tight gate and was a coin flip: on a wider view distribution the
  worst view is the hardest geometry, which a correct face fails about as
  badly as a displaced one, while the offset's real signature -- almost every
  view slightly worse -- never reaches the minimum.  Each metric is now judged
  on two tiers, worst view for gross failure and cross-view mean for the 2 mm
  requirement; see ``TIER_KEYS`` and ``judge``.

Depth-edge sensitivity is a FRACTION of the asset's bounding-box diagonal,
never metres: the pilot assets differ in size by more than 2x, and an absolute
threshold would silently mean something different for each.

Dependencies are numpy and scipy only -- no renderer, no mujoco -- so this can
be applied to any (alpha, depth) pair from any source.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

# Alpha at which a gaussian field is called "surface".  Declared, not tuned:
# 0.5 is the half-coverage point, and letting it float per asset would turn a
# failing silhouette into a threshold search.
ALPHA_TAU = 0.5

# A depth step counts as a discontinuity at this fraction of the bbox diagonal.
DEPTH_EDGE_REL = 0.02

# A view needs at least this many mesh interior edge pixels to be scored by G2.
MIN_DEPTH_EDGE_PX = 200

# A through-hole is judged only if this many pixels survive the erosion that
# removes its blur rim.  Below it, the hole is smaller than the blur.
HOLE_ERODE_PX = 2
MIN_HOLE_PX = 30


def silhouette_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    union = np.logical_or(mask_a, mask_b).sum()
    if union == 0:
        return float("nan")
    return float(np.logical_and(mask_a, mask_b).sum() / union)


def edge_map(mask: np.ndarray) -> np.ndarray:
    return mask ^ ndimage.binary_erosion(mask, iterations=1)


def outer_contour(mask: np.ndarray) -> np.ndarray:
    """The silhouette's outer boundary, with hole rims excluded."""
    return edge_map(ndimage.binary_fill_holes(mask))


def chamfer_p95_px(edge_a: np.ndarray, edge_b: np.ndarray) -> float:
    """Symmetric 95th-percentile chamfer distance between two edge sets, px."""
    if not edge_a.any() or not edge_b.any():
        return float("nan")
    da = ndimage.distance_transform_edt(~edge_a)
    db = ndimage.distance_transform_edt(~edge_b)
    return float(max(np.percentile(da[edge_b], 95), np.percentile(db[edge_a], 95)))


def directed_p95_px(edge_from: np.ndarray, edge_to: np.ndarray) -> float:
    """p95 distance from each ``edge_from`` pixel to the nearest ``edge_to``.

    Directed on purpose for G2: the question is whether every real
    discontinuity was reproduced, not whether the GS invented extra ones.
    Extra GS edges are a floater problem, and floaters are G1's to catch.
    """
    if not edge_from.any() or not edge_to.any():
        return float("nan")
    return float(np.percentile(ndimage.distance_transform_edt(~edge_to)[edge_from], 95))


def interior_depth_edges(depth: np.ndarray, valid: np.ndarray, scale_m: float,
                         rel: float = DEPTH_EDGE_REL) -> np.ndarray:
    """Depth discontinuities strictly inside the silhouette.

    A pixel qualifies only when its whole 3x3 neighbourhood is valid geometry,
    which is what keeps the object/background boundary -- G1's territory -- out
    of this map.
    """
    filled = np.where(valid, depth, 0.0).astype(np.float64)
    all_valid = ndimage.minimum_filter(valid.astype(np.uint8), size=3) > 0
    hi = ndimage.maximum_filter(filled, size=3)
    lo = ndimage.minimum_filter(np.where(valid, depth, np.inf), size=3)
    step = np.where(np.isfinite(lo), hi - lo, 0.0)
    return all_valid & (step > rel * scale_m)


def _grad(depth: np.ndarray, valid: np.ndarray):
    filled = np.where(valid, depth, 0.0).astype(np.float64)
    return (ndimage.sobel(filled, axis=0), ndimage.sobel(filled, axis=1))


def occlusion_order_agreement(mesh_depth: np.ndarray, gs_depth: np.ndarray,
                              mesh_valid: np.ndarray, gs_valid: np.ndarray,
                              edges: np.ndarray) -> float:
    """Fraction of interior depth-edge pixels where both depths rise together.

    Sign agreement, not magnitude: a GS is allowed to blur a step it still puts
    on the correct side, and is not allowed to invert it.
    """
    both = edges & mesh_valid & gs_valid
    if not both.any():
        return float("nan")
    my, mx = _grad(mesh_depth, mesh_valid)
    gy, gx = _grad(gs_depth, gs_valid)
    dot = my[both] * gy[both] + mx[both] * gx[both]
    meaningful = np.abs(dot) > 0
    if not meaningful.any():
        return float("nan")
    return float((dot[meaningful] > 0).mean())


def judged_hole_mask(mask: np.ndarray, erode: int = HOLE_ERODE_PX) -> np.ndarray:
    """Through-hole interiors, with the blur rim eroded away.

    Each hole is eroded on its own and kept only if enough of it survives, so a
    real handle opening is judged while antialiasing specks -- which a box mask
    is full of -- are not.
    """
    holes = ndimage.binary_fill_holes(mask) ^ mask
    if not holes.any():
        return holes
    labels, n = ndimage.label(holes)
    keep = np.zeros_like(holes)
    for i in range(1, n + 1):
        component = labels == i
        inner = ndimage.binary_erosion(component, iterations=erode)
        if inner.sum() >= MIN_HOLE_PX:
            keep |= inner
    return keep

VACUOUS_LABEL = "VACUOUS"


# --- per-view measurement status -------------------------------------------
#
# The first version of this module recorded only a number per metric and used
# NaN for "could not measure".  `aggregate` then dropped non-finite values and
# `judge` reported whatever remained, so two completely different situations
# shared one path to PASS:
#
#   the REFERENCE genuinely has no such structure (a convex box has no
#   through-hole) -- nothing to check, a pass is meaningless but harmless;
#   the CANDIDATE lost structure the reference has (a GS whose interior depth
#   is flat) -- the exact defect the gate exists to catch.
#
# An audit reproduced the second case passing: 348 reference edge pixels, 0 in
# the candidate, verdict PASS.  Worse, one such view among 31 good ones was
# dropped from the worst-case aggregation entirely, so the reported worst
# `occlusion_order_agreement` was 1.0.  These four statuses keep the two apart.
OK = "OK"
NOT_APPLICABLE = "NOT_APPLICABLE"        # the reference has no such structure
CANDIDATE_MISSING = "CANDIDATE_MISSING"  # the reference has it, the candidate does not
ERROR = "ERROR"                          # non-finite where a number was required

GATED_METRICS = ("silhouette_iou", "silhouette_edge_p95_px", "depth_edge_p95_px",
                 "hole_alpha_p95", "occlusion_order_agreement")
WORSE_WHEN = {"silhouette_iou": "below", "silhouette_edge_p95_px": "above",
              "depth_edge_p95_px": "above", "hole_alpha_p95": "above",
              "occlusion_order_agreement": "below"}


def _finite_or(value, missing_status):
    if value is None or not np.isfinite(value):
        return float("nan"), missing_status
    return float(value), OK


def evaluate_view(gs_alpha: np.ndarray, gs_depth: np.ndarray,
                  mesh_mask: np.ndarray, mesh_depth: np.ndarray,
                  scale_m: float, alpha_tau: float = ALPHA_TAU) -> dict:
    """All three sub-gates' metrics for one camera, each with a status.

    ``mesh_depth`` is metres with 0 marking background, the convention the
    conditioning renderer writes.  ``gs_depth`` is gsplat expected depth in
    metres; it is only meaningful where alpha says there is a surface.
    """
    gs_mask = gs_alpha >= alpha_tau
    gs_valid = gs_mask & (gs_depth > 0)
    mesh_valid = mesh_mask & (mesh_depth > 0)

    gs_solid = ndimage.binary_fill_holes(gs_mask)
    mesh_solid = ndimage.binary_fill_holes(mesh_mask)
    gs_contour = outer_contour(gs_mask)
    mesh_contour = outer_contour(mesh_mask)

    edges_mesh = interior_depth_edges(mesh_depth, mesh_valid, scale_m)
    edges_gs = interior_depth_edges(gs_depth, gs_valid, scale_m)
    n_mesh_edges = int(edges_mesh.sum())
    reference_has_interior = n_mesh_edges >= MIN_DEPTH_EDGE_PX

    holes = judged_hole_mask(mesh_mask)
    out = {"depth_edge_px_mesh": n_mesh_edges,
           "depth_edge_px_gs": int(edges_gs.sum()),
           "hole_px": int(holes.sum()),
           "reference_has_interior_structure": bool(reference_has_interior)}
    status = {}

    # G1 -- outer silhouette only; hole rims belong to G3
    if not mesh_solid.any():
        out["silhouette_iou"], status["silhouette_iou"] = float("nan"), NOT_APPLICABLE
    elif not gs_solid.any():
        out["silhouette_iou"], status["silhouette_iou"] = 0.0, CANDIDATE_MISSING
    else:
        out["silhouette_iou"], status["silhouette_iou"] = _finite_or(
            silhouette_iou(gs_solid, mesh_solid), ERROR)

    if not mesh_contour.any():
        out["silhouette_edge_p95_px"] = float("nan")
        status["silhouette_edge_p95_px"] = NOT_APPLICABLE
    elif not gs_contour.any():
        out["silhouette_edge_p95_px"] = float("nan")
        status["silhouette_edge_p95_px"] = CANDIDATE_MISSING
    else:
        out["silhouette_edge_p95_px"], status["silhouette_edge_p95_px"] = _finite_or(
            chamfer_p95_px(gs_contour, mesh_contour), ERROR)

    # G2 -- interior structure only, directed
    if not reference_has_interior:
        out["depth_edge_p95_px"] = float("nan")
        out["depth_edge_p95_px_symmetric"] = float("nan")
        status["depth_edge_p95_px"] = NOT_APPLICABLE
    elif not edges_gs.any():
        # the reference carries interior discontinuities and the candidate has
        # none at all -- flattened geometry, which is a failure, not an absence
        out["depth_edge_p95_px"] = float("nan")
        out["depth_edge_p95_px_symmetric"] = float("nan")
        status["depth_edge_p95_px"] = CANDIDATE_MISSING
    else:
        out["depth_edge_p95_px"], status["depth_edge_p95_px"] = _finite_or(
            directed_p95_px(edges_mesh, edges_gs), ERROR)
        out["depth_edge_p95_px_symmetric"] = chamfer_p95_px(edges_gs, edges_mesh)

    # G3a -- through-hole transparency
    if not holes.any():
        out["hole_alpha_p95"], status["hole_alpha_p95"] = float("nan"), NOT_APPLICABLE
    else:
        out["hole_alpha_p95"], status["hole_alpha_p95"] = _finite_or(
            float(np.percentile(gs_alpha[holes], 95)), ERROR)

    # G3b -- occlusion ordering
    if not reference_has_interior:
        out["occlusion_order_agreement"] = float("nan")
        status["occlusion_order_agreement"] = NOT_APPLICABLE
    else:
        value = occlusion_order_agreement(mesh_depth, gs_depth, mesh_valid,
                                          gs_valid, edges_mesh)
        if value is None or not np.isfinite(value):
            # nothing measurable where the reference has discontinuities: the
            # candidate supplied no depth variation there
            out["occlusion_order_agreement"] = float("nan")
            status["occlusion_order_agreement"] = CANDIDATE_MISSING
        else:
            out["occlusion_order_agreement"] = float(value)
            status["occlusion_order_agreement"] = OK

    out["status"] = status
    return out


def aggregate(views: list) -> dict:
    """Worst case AND cross-view mean over the measurable views, plus a census.

    Views whose measurement FAILED are no longer silently dropped: they are
    counted, and `judge` turns them into a rejection.

    Both statistics are gated, for two different failure shapes.  The worst
    view catches a face that is wrong from one direction.  The mean catches a
    face that is slightly wrong from every direction: a 2 mm rigid offset
    degrades almost every view a little and no view a lot, and on a wide view
    distribution the worst view is decided by the hardest geometry, which is
    about as hard for a correct face as for a displaced one
    (results/gen2sim2real_s1/w2d-*/decision.md).  A worst-only gate fitted to
    2 mm therefore turns into a coin flip once the views get harder.
    """
    out = {"views": len(views), "status_counts": {}}
    for key in GATED_METRICS + ("depth_edge_p95_px_symmetric",):
        worst = WORSE_WHEN.get(key, "max")
        # Views built by hand (older callers, fixtures) carry no status.
        # Infer it from the value: assuming OK is precisely what let a
        # NaN reach the threshold comparison and be read as a pass.
        statuses = [v.get("status", {}).get(
            key, OK if np.isfinite(v.get(key, float("nan"))) else NOT_APPLICABLE)
            for v in views]
        counts = {s: int(sum(1 for x in statuses if x == s))
                  for s in (OK, NOT_APPLICABLE, CANDIDATE_MISSING, ERROR)}
        if key in GATED_METRICS:
            out["status_counts"][key] = counts
        vals = np.array([v[key] for v, s in zip(views, statuses) if s == OK],
                        dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        suffix = "min" if worst == "below" else "max"
        if vals.size == 0:
            out[key + "_" + suffix] = float("nan")
            out[key + "_mean"] = float("nan")
        else:
            out[key + "_" + suffix] = float(vals.min() if worst == "below" else vals.max())
            out[key + "_mean"] = float(vals.mean())
    out["views_scored_depth_edge"] = out["status_counts"]["depth_edge_p95_px"][OK]
    out["views_with_holes"] = int(sum(1 for v in views if v.get("hole_px", 0) > 0))
    return out


# Threshold keys per gated metric: (worst-view tier, cross-view-mean tier).
# A threshold file may carry either or both; a tier without a key is reported
# and not gated.  Files written before the mean tier existed therefore judge
# exactly as they did.
TIER_KEYS = {
    "silhouette_iou": ("silhouette_iou_min", "silhouette_iou_mean_min"),
    "silhouette_edge_p95_px": ("silhouette_edge_p95_px_max",
                               "silhouette_edge_p95_px_mean_max"),
    "depth_edge_p95_px": ("depth_edge_p95_px_max", "depth_edge_p95_px_mean_max"),
    "hole_alpha_p95": ("hole_alpha_p95_max", "hole_alpha_p95_mean_max"),
    "occlusion_order_agreement": ("occlusion_order_agreement_min",
                                  "occlusion_order_agreement_mean_min"),
}


def _compare(name: str, value: float, limit, worse: str) -> dict:
    """One threshold comparison.  NaN is never compared: it is an ERROR."""
    if not np.isfinite(value):
        return {"verdict": ERROR, "reason":
                "%s: no finite value survived aggregation" % name}
    if limit is None or not np.isfinite(limit):
        return {"verdict": "PASS", "value": value,
                "reason": "no threshold configured; reported only"}
    bad = (value < limit) if worse == "below" else (value > limit)
    if bad:
        return {"verdict": "FAIL", "value": value, "limit": limit, "reason":
                "%s=%.6g %s %.6g" % (name, value, "<" if worse == "below" else ">", limit)}
    return {"verdict": "PASS", "value": value, "limit": limit}


def judge(agg: dict, thresholds: dict) -> dict:
    """Per-sub-gate verdicts, then an overall one.

    Five outcomes, because collapsing them is how the first version let a
    flattened candidate through:

      PASS        measured, within threshold
      FAIL        measured and out of threshold, OR the candidate lost
                  structure the reference has
      ERROR       a measurement produced a non-finite value
      INCOMPLETE  applicable, but too few views could be measured
      VACUOUS     the reference has no such structure anywhere -- nothing was
                  checked, and the report says so rather than claiming a pass

    Each metric is judged on two tiers when the threshold file configures
    both: the worst view (``<metric>_min`` / ``_max``) and the cross-view mean
    (``<metric>_mean_min`` / ``_mean_max``).  The status checks -- ERROR,
    CANDIDATE_MISSING, VACUOUS, INCOMPLETE -- come first and apply to both,
    since both are computed from the same set of measurable views.
    """
    min_scored = int(thresholds.get("min_scored_views", 1))
    per_metric_min = {"depth_edge_p95_px": int(thresholds.get("depth_edge_views_min", 1)),
                      "occlusion_order_agreement": int(
                          thresholds.get("depth_edge_views_min", 1))}

    subgates, failures, errors, incomplete, vacuous = {}, [], [], [], []
    for key in GATED_METRICS:
        counts = agg.get("status_counts", {}).get(
            key, {OK: 0, NOT_APPLICABLE: 0, CANDIDATE_MISSING: 0, ERROR: 0})
        worse = WORSE_WHEN[key]
        suffix = "min" if worse == "below" else "max"
        worst_key, mean_key = TIER_KEYS[key]

        if counts[ERROR]:
            subgates[key] = {"verdict": ERROR, "reason":
                             "%d view(s) produced a non-finite %s" % (counts[ERROR], key)}
            errors.append(subgates[key]["reason"])
            continue
        if counts[CANDIDATE_MISSING]:
            reason = ("%d view(s): the reference carries this structure and the "
                      "candidate does not (%s)" % (counts[CANDIDATE_MISSING], key))
            subgates[key] = {"verdict": "FAIL", "reason": reason}
            failures.append(reason)
            continue
        if counts[OK] == 0:
            subgates[key] = {"verdict": VACUOUS_LABEL, "reason":
                             "the reference has no such structure in any view"}
            vacuous.append("%s (reference has no such structure)" % key)
            continue
        required = max(min_scored, per_metric_min.get(key, 1))
        if counts[OK] < required:
            reason = "%s: only %d of %d views measurable, need %d" % (
                key, counts[OK], agg.get("views", 0), required)
            subgates[key] = {"verdict": "INCOMPLETE", "reason": reason}
            incomplete.append(reason)
            continue

        # worst-view tier: always judged (report-only when no key configured)
        tiers = [(key, key + "_" + suffix, thresholds.get(worst_key))]
        # mean tier: judged only when the threshold file asks for it
        if mean_key in thresholds:
            tiers.append((key + "_mean", key + "_mean", thresholds.get(mean_key)))
        for label, agg_key, limit in tiers:
            result = _compare(agg_key, agg.get(agg_key, float("nan")), limit, worse)
            if result["verdict"] == ERROR:
                # counts said some views were measurable, yet no finite value
                # survived: an inconsistent state, never a pass
                result["reason"] = ("%s: %d view(s) reported measurable but no finite "
                                    "value survived aggregation" % (agg_key, counts[OK]))
                errors.append(result["reason"])
            elif result["verdict"] == "FAIL":
                failures.append(result["reason"])
            subgates[label] = result

    if errors:
        verdict = ERROR
    elif failures:
        verdict = "FAIL"
    elif incomplete:
        verdict = "INCOMPLETE"
    else:
        verdict = "PASS"
    return {"verdict": verdict, "failures": failures, "errors": errors,
            "incomplete": incomplete, "vacuous": vacuous, "subgates": subgates}
