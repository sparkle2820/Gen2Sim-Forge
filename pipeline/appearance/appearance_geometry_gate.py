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

Three ways an earlier draft of this module measured the wrong thing, each fixed
here and pinned by a test, because each produced plausible-looking numbers:

* ``mask ^ erosion(mask)`` includes the boundary of every through-hole, so the
  "silhouette" chamfer was driven by the mug handle's inner rim -- G1 and G3
  sharing a failure mode, which is exactly what the disjointness above is for.
  G1 now works on ``binary_fill_holes`` output; holes belong to G3 alone.
* p95 of alpha over a whole through-hole reports the blur rim where the
  object's own gaussians bleed inward, not whether the hole is filled.  The
  hole is eroded first, and holes too small to survive erosion are not judged.
* A chamfer over a view carrying a handful of edge pixels is noise, and
  worst-case aggregation promotes that noise to the reported number (one A01
  view produced 414 px).  Views below ``MIN_DEPTH_EDGE_PX`` are not scored.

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


def evaluate_view(gs_alpha: np.ndarray, gs_depth: np.ndarray,
                  mesh_mask: np.ndarray, mesh_depth: np.ndarray,
                  scale_m: float, alpha_tau: float = ALPHA_TAU) -> dict:
    """All three sub-gates' metrics for one camera.

    ``mesh_depth`` is metres with 0 marking background, the convention the
    conditioning renderer writes.  ``gs_depth`` is gsplat expected depth in
    metres; it is only meaningful where alpha says there is a surface.
    """
    gs_mask = gs_alpha >= alpha_tau
    gs_valid = gs_mask & (gs_depth > 0)
    mesh_valid = mesh_mask & (mesh_depth > 0)

    gs_solid = ndimage.binary_fill_holes(gs_mask)
    mesh_solid = ndimage.binary_fill_holes(mesh_mask)

    edges_mesh = interior_depth_edges(mesh_depth, mesh_valid, scale_m)
    edges_gs = interior_depth_edges(gs_depth, gs_valid, scale_m)
    scorable = int(edges_mesh.sum()) >= MIN_DEPTH_EDGE_PX

    holes = judged_hole_mask(mesh_mask)
    hole_alpha_p95 = (float(np.percentile(gs_alpha[holes], 95)) if holes.any()
                      else float("nan"))

    return {
        # G1 -- outer silhouette only; hole rims are G3's
        "silhouette_iou": silhouette_iou(gs_solid, mesh_solid),
        "silhouette_edge_p95_px": chamfer_p95_px(outer_contour(gs_mask),
                                                 outer_contour(mesh_mask)),
        # G2 -- interior structure only, directed
        "depth_edge_p95_px": (directed_p95_px(edges_mesh, edges_gs) if scorable
                              else float("nan")),
        "depth_edge_p95_px_symmetric": (chamfer_p95_px(edges_gs, edges_mesh)
                                        if scorable else float("nan")),
        "depth_edge_px_mesh": int(edges_mesh.sum()),
        "depth_edge_px_gs": int(edges_gs.sum()),
        # G3 -- what the first two cannot ask
        "hole_alpha_p95": hole_alpha_p95,
        "hole_px": int(holes.sum()),
        "occlusion_order_agreement": (occlusion_order_agreement(
            mesh_depth, gs_depth, mesh_valid, gs_valid, edges_mesh)
            if scorable else float("nan")),
    }


def aggregate(views: list) -> dict:
    """Worst-case aggregation, because a gate is a promise about every view.

    Means are reported alongside but never gated: a rendering face that fails
    from one direction is a rendering face that fails.
    """
    out = {}
    for key, worst in (("silhouette_iou", "min"),
                       ("silhouette_edge_p95_px", "max"),
                       ("depth_edge_p95_px", "max"),
                       ("depth_edge_p95_px_symmetric", "max"),
                       ("hole_alpha_p95", "max"),
                       ("occlusion_order_agreement", "min")):
        vals = np.array([v[key] for v in views], dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            out[key + "_" + worst] = float("nan")
            out[key + "_mean"] = float("nan")
            continue
        out[key + "_" + worst] = float(vals.min() if worst == "min" else vals.max())
        out[key + "_mean"] = float(vals.mean())
    out["views"] = len(views)
    out["views_scored_depth_edge"] = int(
        sum(1 for v in views if v["depth_edge_px_mesh"] >= MIN_DEPTH_EDGE_PX))
    out["views_with_holes"] = int(sum(1 for v in views if v["hole_px"] > 0))
    return out


def judge(agg: dict, thresholds: dict) -> dict:
    """Apply thresholds; report every failure, not just the first.

    A sub-gate whose evidence is absent (no view carried a scorable interior
    depth edge, no view had a through-hole) is reported VACUOUS rather than
    PASS -- claiming a pass on a measurement that never happened is the failure
    mode this project keeps finding in its own history.
    """
    failures, vacuous = [], []

    def check(name, value, limit, worse):
        if not np.isfinite(value):
            vacuous.append(name)
            return
        if (value < limit) if worse == "below" else (value > limit):
            failures.append("%s=%.6g %s %.6g" % (
                name, value, "<" if worse == "below" else ">", limit))

    check("silhouette_iou_min", agg["silhouette_iou_min"],
          thresholds["silhouette_iou_min"], "below")
    check("silhouette_edge_p95_px_max", agg["silhouette_edge_p95_px_max"],
          thresholds["silhouette_edge_p95_px_max"], "above")

    if agg["views_scored_depth_edge"] < thresholds["depth_edge_views_min"]:
        vacuous.append("depth_edge_p95_px (%d scorable views, need %d)"
                       % (agg["views_scored_depth_edge"],
                          thresholds["depth_edge_views_min"]))
    else:
        check("depth_edge_p95_px_max", agg["depth_edge_p95_px_max"],
              thresholds["depth_edge_p95_px_max"], "above")
        check("occlusion_order_agreement_min", agg["occlusion_order_agreement_min"],
              thresholds["occlusion_order_agreement_min"], "below")

    if agg["views_with_holes"] == 0:
        vacuous.append("hole_alpha_p95 (no view has a judgeable through-hole)")
    else:
        check("hole_alpha_p95_max", agg["hole_alpha_p95_max"],
              thresholds["hole_alpha_p95_max"], "above")

    return {"verdict": "FAIL" if failures else "PASS",
            "failures": failures, "vacuous": vacuous}
