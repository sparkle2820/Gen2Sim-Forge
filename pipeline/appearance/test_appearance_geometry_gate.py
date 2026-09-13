#!/usr/bin/env python3
"""Pin the geometry gate's design decisions.

Each test corresponds to a decision that could be made differently and would
still "work" -- producing plausible numbers while measuring the wrong thing.
Three of them are here because an earlier draft DID measure the wrong thing and
the numbers looked reasonable: hole rims leaking into the silhouette contour,
a hole's blur rim being read as a filled hole, and a near-empty edge set being
promoted to the reported worst case.
"""
import os
import sys

import numpy as np
import pytest
from scipy import ndimage

_p = os.path.abspath(__file__)
while os.path.basename(_p) != "pipeline":
    _parent = os.path.dirname(_p)
    if _parent == _p:
        raise RuntimeError("could not locate the pipeline/ root from %s" % __file__)
    _p = _parent
sys.path.insert(0, _p)
sys.path.insert(0, os.path.join(_p, "appearance"))

from appearance_geometry_gate import (  # noqa: E402
    ALPHA_TAU,
    GATED_METRICS,
    MIN_DEPTH_EDGE_PX,
    aggregate,
    chamfer_p95_px,
    directed_p95_px,
    edge_map,
    evaluate_view,
    interior_depth_edges,
    judge,
    judged_hole_mask,
    occlusion_order_agreement,
    outer_contour,
    silhouette_iou,
)

THRESHOLDS = {
    "silhouette_iou_min": 0.90,
    "silhouette_edge_p95_px_max": 4.0,
    "depth_edge_p95_px_max": 6.0,
    "hole_alpha_p95_max": 0.30,
    "occlusion_order_agreement_min": 0.80,
    "depth_edge_views_min": 1,
}
SIZE, LO, HI, MID = 256, 40, 216, 128


def step_scene(near=0.40, far=0.50, scale_m=0.2):
    """A square object whose left half is nearer -- one interior depth step,
    long enough that the view is scorable."""
    mask = np.zeros((SIZE, SIZE), bool)
    mask[LO:HI, LO:HI] = True
    depth = np.zeros((SIZE, SIZE), np.float32)
    depth[LO:HI, LO:MID] = near
    depth[LO:HI, MID:HI] = far
    return mask, depth, scale_m


def as_gs(mask, depth, alpha_value=1.0):
    return np.where(mask, alpha_value, 0.0).astype(np.float32), depth.copy()


def holed_scene(depth_value=0.45):
    mask = np.zeros((SIZE, SIZE), bool)
    mask[LO:HI, LO:HI] = True
    mask[110:150, 110:150] = False           # a through-hole, 40x40
    depth = np.where(mask, depth_value, 0.0).astype(np.float32)
    return mask, depth


def test_a_face_matching_itself_scores_perfectly():
    mask, depth, s = step_scene()
    alpha, gdepth = as_gs(mask, depth)
    m = evaluate_view(alpha, gdepth, mask, depth, s)
    assert m["silhouette_iou"] == 1.0
    assert m["silhouette_edge_p95_px"] == 0.0
    assert m["depth_edge_p95_px"] == 0.0
    assert m["occlusion_order_agreement"] == 1.0
    assert m["depth_edge_px_mesh"] >= MIN_DEPTH_EDGE_PX


def test_interior_depth_edges_exclude_the_silhouette_boundary():
    """The decision that keeps G2 independent of G1."""
    mask, depth, s = step_scene()
    edges = interior_depth_edges(depth, mask & (depth > 0), s)
    assert edges.any()
    assert not (edges & edge_map(mask)).any()
    ys, xs = np.nonzero(edges)
    assert xs.min() > LO and xs.max() < HI - 1
    assert MID - 4 <= xs.mean() <= MID + 4


def test_outer_contour_excludes_hole_rims():
    """An earlier draft used mask ^ erosion(mask), which includes every hole's
    inner rim -- so the mug handle drove the 'silhouette' chamfer and G1 shared
    a failure mode with G3."""
    mask, _ = holed_scene()
    naive = edge_map(mask)
    outer = outer_contour(mask)
    assert naive.sum() > outer.sum(), "the naive edge map must include the rim"
    rim = naive & ~outer
    ys, xs = np.nonzero(rim)
    assert 105 <= xs.min() and xs.max() <= 155, "the extra pixels are the hole rim"
    assert not (outer & rim).any()


def test_a_filled_hole_moves_only_the_occlusion_subgate():
    """The disjointness claim, checked end to end."""
    mask, depth = holed_scene()
    good_alpha = np.where(mask, 1.0, 0.0).astype(np.float32)
    good = evaluate_view(good_alpha, depth, mask, depth, 0.2)
    assert good["hole_alpha_p95"] == 0.0

    filled = good_alpha.copy()
    filled[110:150, 110:150] = 1.0
    bad = evaluate_view(filled, np.where(filled > 0, 0.45, 0.0).astype(np.float32),
                        mask, depth, 0.2)
    assert bad["hole_alpha_p95"] == 1.0
    # G1 is measured on filled masks, so it is blind to this by construction
    assert bad["silhouette_iou"] == 1.0
    assert bad["silhouette_edge_p95_px"] == 0.0


def test_hole_blur_rim_is_eroded_before_judging():
    """p95 over the whole hole reports the rim where the object's own gaussians
    bleed inward, which is expected blur, not a filled hole."""
    mask, depth = holed_scene()
    alpha = np.where(mask, 1.0, 0.0).astype(np.float32)
    holes = ndimage.binary_fill_holes(mask) ^ mask
    rim = holes & ~ndimage.binary_erosion(holes, iterations=2)
    alpha[rim] = 0.95                       # blur bleeding into the hole edge
    m = evaluate_view(alpha, depth, mask, depth, 0.2)
    assert m["hole_alpha_p95"] == 0.0, "the rim must not be judged"
    assert m["hole_px"] > 0, "the hole interior still is"


def test_antialiasing_specks_are_not_judged_as_holes():
    """A box mask is full of one- and two-pixel interior specks; an earlier
    draft scored them and reported hole_alpha_p95 = 0.9999 for an asset with
    no hole at all."""
    mask = np.zeros((SIZE, SIZE), bool)
    mask[LO:HI, LO:HI] = True
    mask[100, 100] = False
    mask[150:152, 150:152] = False
    assert not judged_hole_mask(mask).any()


def test_a_view_with_too_few_edge_pixels_is_not_scored():
    """Worst-case aggregation promotes a near-empty edge set to the reported
    number -- one A01 view produced 414 px that way."""
    mask = np.zeros((SIZE, SIZE), bool)
    mask[LO:HI, LO:HI] = True
    depth = np.where(mask, 0.45, 0.0).astype(np.float32)
    depth[100:103, 100:103] = 0.50          # a tiny step, ~20 edge px
    edges = interior_depth_edges(depth, mask, 0.2)
    assert 0 < edges.sum() < MIN_DEPTH_EDGE_PX
    m = evaluate_view(np.where(mask, 1.0, 0.0).astype(np.float32), depth,
                      mask, depth, 0.2)
    assert not np.isfinite(m["depth_edge_p95_px"])
    assert not np.isfinite(m["occlusion_order_agreement"])


def test_depth_edge_metric_is_directed():
    """Extra GS edges are a floater problem, and floaters are G1's to catch."""
    mask, depth, s = step_scene()
    edges_mesh = interior_depth_edges(depth, mask, s)
    extra = edges_mesh.copy()
    # enough spurious pixels to reach the 95th percentile, not a lone speck
    extra[60:64, 55:65] = True
    assert extra.sum() > edges_mesh.sum() * 1.05
    assert directed_p95_px(edges_mesh, extra) == 0.0, "every real edge is still covered"
    assert chamfer_p95_px(edges_mesh, extra) > 10.0, "the symmetric form punishes them"


def test_depth_edge_threshold_is_relative_to_object_size():
    mask, depth, _ = step_scene(near=0.40, far=0.50)
    small = interior_depth_edges(depth, mask, 0.2)
    depth2 = np.where(mask, np.where(depth == np.float32(0.40), 0.80, 1.00),
                      0.0).astype(np.float32)
    big = interior_depth_edges(depth2, mask, 0.4)
    np.testing.assert_array_equal(small, big)


def test_a_step_below_the_threshold_is_not_an_edge():
    mask, _, _ = step_scene()
    depth = np.zeros((SIZE, SIZE), np.float32)
    depth[LO:HI, LO:MID] = 0.4500
    depth[LO:HI, MID:HI] = 0.4501           # 0.1 mm on a 0.2 m object
    assert not interior_depth_edges(depth, mask, 0.2).any()


def test_a_shifted_silhouette_is_caught():
    mask, depth, s = step_scene()
    alpha, gdepth = as_gs(np.roll(mask, 6, axis=1), np.roll(depth, 6, axis=1))
    m = evaluate_view(alpha, gdepth, mask, depth, s)
    assert m["silhouette_iou"] < 0.95
    assert m["silhouette_edge_p95_px"] >= 6.0


def test_inverted_occlusion_ordering_is_caught():
    """Right outline, right edge location, wrong side in front."""
    mask, depth, s = step_scene(near=0.40, far=0.50)
    inverted = np.zeros_like(depth)
    inverted[LO:HI, LO:MID] = 0.50
    inverted[LO:HI, MID:HI] = 0.40
    m = evaluate_view(np.where(mask, 1.0, 0.0).astype(np.float32), inverted,
                      mask, depth, s)
    assert m["occlusion_order_agreement"] == 0.0
    assert m["silhouette_iou"] == 1.0
    assert m["depth_edge_p95_px"] == 0.0, "the edge is in the right place"


def test_alpha_threshold_decides_the_silhouette():
    mask, depth, s = step_scene()
    faint = np.where(mask, ALPHA_TAU - 0.01, 0.0).astype(np.float32)
    assert evaluate_view(faint, depth, mask, depth, s)["silhouette_iou"] == 0.0
    solid = np.where(mask, ALPHA_TAU, 0.0).astype(np.float32)
    assert evaluate_view(solid, depth, mask, depth, s)["silhouette_iou"] == 1.0


def test_aggregate_reports_the_worst_view_not_the_average():
    good = {"silhouette_iou": 1.0, "silhouette_edge_p95_px": 0.0,
            "depth_edge_p95_px": 0.0, "depth_edge_p95_px_symmetric": 0.0,
            "hole_alpha_p95": 0.0, "occlusion_order_agreement": 1.0,
            "depth_edge_px_mesh": 400, "depth_edge_px_gs": 400, "hole_px": 50}
    bad = dict(good, silhouette_iou=0.4, silhouette_edge_p95_px=9.0,
               depth_edge_p95_px=8.0, hole_alpha_p95=0.9,
               occlusion_order_agreement=0.1)
    agg = aggregate([good] * 31 + [bad])
    assert agg["silhouette_iou_min"] == 0.4
    assert agg["occlusion_order_agreement_min"] == 0.1
    assert agg["silhouette_iou_mean"] > 0.95, "the mean would have hidden it"
    assert judge(agg, THRESHOLDS)["verdict"] == "FAIL"


def test_absent_evidence_reports_vacuous_rather_than_pass():
    v = {"silhouette_iou": 1.0, "silhouette_edge_p95_px": 0.0,
         "depth_edge_p95_px": float("nan"), "depth_edge_p95_px_symmetric": float("nan"),
         "hole_alpha_p95": float("nan"), "occlusion_order_agreement": float("nan"),
         "depth_edge_px_mesh": 0, "depth_edge_px_gs": 0, "hole_px": 0}
    out = judge(aggregate([v] * 32), THRESHOLDS)
    assert out["verdict"] == "PASS", "the sub-gates that DID run passed"
    assert any("depth_edge" in s for s in out["vacuous"])
    assert any("hole_alpha" in s for s in out["vacuous"])
    assert out["failures"] == []


def test_judge_reports_every_failure_not_just_the_first():
    v = {"silhouette_iou": 0.1, "silhouette_edge_p95_px": 20.0,
         "depth_edge_p95_px": 30.0, "depth_edge_p95_px_symmetric": 30.0,
         "hole_alpha_p95": 0.99, "occlusion_order_agreement": 0.0,
         "depth_edge_px_mesh": 400, "depth_edge_px_gs": 400, "hole_px": 50}
    out = judge(aggregate([v]), THRESHOLDS)
    assert out["verdict"] == "FAIL"
    assert len(out["failures"]) == 5


def test_shared_metrics_agree_with_stage1a_controls():
    """Two copies of a metric drift. This fails the day they do."""
    controls = pytest.importorskip("stage1a_controls")
    rng = np.random.default_rng(0)
    a = ndimage.binary_dilation(rng.random((48, 48)) > 0.6, iterations=2)
    b = ndimage.binary_dilation(rng.random((48, 48)) > 0.6, iterations=2)
    assert silhouette_iou(a, b) == controls.silhouette_iou(a, b)
    np.testing.assert_array_equal(edge_map(a), controls.edge_map(a))
    assert chamfer_p95_px(edge_map(a), edge_map(b)) == pytest.approx(
        controls.edge_p95_px(a, b))


def test_occlusion_agreement_needs_both_faces_valid():
    mask, depth, s = step_scene()
    edges = interior_depth_edges(depth, mask, s)
    assert not np.isfinite(occlusion_order_agreement(
        depth, depth, mask, np.zeros_like(mask), edges))


# --------------------------------------------------------------------------
# Two-tier judging.  The w2d round (results/gen2sim2real_s1/w2d-*/decision.md)
# showed that a 2 mm offset degrades almost every view a little and no view a
# lot, and that a worst-only gate cannot see that shape.  These pin the two
# tiers to the two failure shapes, and pin that old threshold files are
# unaffected.
# --------------------------------------------------------------------------

def _clean_view(**over):
    v = {"silhouette_iou": 1.0, "silhouette_edge_p95_px": 0.0,
         "depth_edge_p95_px": 0.0, "depth_edge_p95_px_symmetric": 0.0,
         "hole_alpha_p95": 0.0, "occlusion_order_agreement": 1.0,
         "depth_edge_px_mesh": 400, "depth_edge_px_gs": 400, "hole_px": 50}
    v.update(over)
    return v


def test_broad_slight_degradation_is_caught_by_the_mean_tier():
    """31 views a little worse and one hard view: the worst tier, loose enough
    to pass a correct face on its hardest view, cannot see it.  The mean can."""
    slight = [_clean_view(silhouette_iou=0.93)] * 31 + [_clean_view(silhouette_iou=0.86)]
    agg = aggregate(slight)
    worst_only = dict(THRESHOLDS, silhouette_iou_min=0.85)
    assert judge(agg, worst_only)["verdict"] == "PASS", "worst-only gate is blind here"
    two_tier = dict(worst_only, silhouette_iou_mean_min=0.95)
    r = judge(agg, two_tier)
    assert r["verdict"] == "FAIL"
    assert r["subgates"]["silhouette_iou"]["verdict"] == "PASS"
    assert r["subgates"]["silhouette_iou_mean"]["verdict"] == "FAIL"
    assert any(f.startswith("silhouette_iou_mean=") for f in r["failures"])


def test_single_view_catastrophe_is_caught_by_the_worst_tier_not_the_mean():
    """One view at IoU 0.4 among 31 perfect ones: the mean stays above any
    sane mean threshold; the worst tier is what rejects it."""
    agg = aggregate([_clean_view()] * 31 + [_clean_view(silhouette_iou=0.4)])
    assert agg["silhouette_iou_mean"] > 0.95
    r = judge(agg, dict(THRESHOLDS, silhouette_iou_mean_min=0.95))
    assert r["verdict"] == "FAIL"
    assert r["subgates"]["silhouette_iou"]["verdict"] == "FAIL"
    assert r["subgates"]["silhouette_iou_mean"]["verdict"] == "PASS"


def test_threshold_file_without_a_mean_tier_judges_exactly_as_before():
    """v1 files carry no ``*_mean_*`` keys; they must produce the same
    sub-gate set and verdict they always did."""
    agg = aggregate([_clean_view(silhouette_iou=0.93)] * 32)
    r = judge(agg, THRESHOLDS)
    assert set(r["subgates"]) == set(GATED_METRICS)
    assert r["verdict"] == "PASS"
    assert not any(k.endswith("_mean") for k in r["subgates"])


def test_mean_tier_applies_to_upper_bounded_metrics_too():
    """hole_alpha is 'worse when above': the mean tier must compare in the
    metric's own direction, not assume 'below is bad'."""
    agg = aggregate([_clean_view(hole_alpha_p95=0.25)] * 32)
    ok = judge(agg, dict(THRESHOLDS, hole_alpha_p95_mean_max=0.30))
    assert ok["subgates"]["hole_alpha_p95_mean"]["verdict"] == "PASS"
    bad = judge(agg, dict(THRESHOLDS, hole_alpha_p95_mean_max=0.20))
    assert bad["subgates"]["hole_alpha_p95_mean"]["verdict"] == "FAIL"
    assert bad["verdict"] == "FAIL"


def test_mean_tier_never_compares_a_nan():
    """Same F01 rule as the worst tier: a non-finite mean with views claimed
    measurable is an ERROR, never a pass, whatever the threshold."""
    agg = aggregate([_clean_view()] * 32)
    agg["silhouette_iou_mean"] = float("nan")
    r = judge(agg, dict(THRESHOLDS, silhouette_iou_mean_min=0.0))
    assert r["verdict"] == "ERROR"
    assert r["subgates"]["silhouette_iou_mean"]["verdict"] == "ERROR"


def test_mean_tier_uses_only_measurable_views():
    """Views where the metric is NOT_APPLICABLE carry NaN; the mean is over
    the measured views, and the census still says how many those were."""
    with_hole = [_clean_view(hole_alpha_p95=0.4)] * 8
    no_hole = [_clean_view(hole_alpha_p95=float("nan"), hole_px=0)] * 24
    agg = aggregate(with_hole + no_hole)
    assert agg["hole_alpha_p95_mean"] == pytest.approx(0.4)
    assert agg["status_counts"]["hole_alpha_p95"]["OK"] == 8
    r = judge(agg, dict(THRESHOLDS, hole_alpha_p95_max=0.5, hole_alpha_p95_mean_max=0.3))
    assert r["subgates"]["hole_alpha_p95_mean"]["verdict"] == "FAIL"
