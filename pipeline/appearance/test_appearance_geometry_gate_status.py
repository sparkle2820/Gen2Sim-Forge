#!/usr/bin/env python3
"""Regression tests for the audit's F01 counterexamples.

An external audit reproduced the geometry gate returning PASS for a candidate
whose interior depth had been flattened to nothing -- 348 reference edge pixels
against 0 in the candidate -- and reproduced one such view among 31 good ones
being dropped from the worst-case aggregation entirely.  Both are here, written
against the intended behaviour rather than against the implementation, so they
would have failed before the fix and would fail again if the two situations
below are ever collapsed back into one path:

    the REFERENCE has no such structure      -> VACUOUS, nothing was checked
    the CANDIDATE lost the reference's       -> FAIL
"""
import os
import sys

import numpy as np
import pytest

_p = os.path.abspath(__file__)
while os.path.basename(_p) != "pipeline":
    _parent = os.path.dirname(_p)
    if _parent == _p:
        raise RuntimeError("could not locate the pipeline/ root from %s" % __file__)
    _p = _parent
sys.path.insert(0, _p)
sys.path.insert(0, os.path.join(_p, "appearance"))

from appearance_geometry_gate import (  # noqa: E402
    CANDIDATE_MISSING,
    ERROR,
    MIN_DEPTH_EDGE_PX,
    NOT_APPLICABLE,
    OK,
    aggregate,
    evaluate_view,
    interior_depth_edges,
    judge,
)

SIZE, LO, HI, MID = 256, 40, 216, 128
THRESHOLDS = {
    "silhouette_iou_min": 0.90, "silhouette_edge_p95_px_max": 4.0,
    "depth_edge_p95_px_max": 6.0, "hole_alpha_p95_max": 0.30,
    "occlusion_order_agreement_min": 0.80, "depth_edge_views_min": 8,
}


def stepped():
    """Reference with a real interior depth discontinuity."""
    mask = np.zeros((SIZE, SIZE), bool)
    mask[LO:HI, LO:HI] = True
    depth = np.zeros((SIZE, SIZE), np.float32)
    depth[LO:HI, LO:MID] = 0.40
    depth[LO:HI, MID:HI] = 0.50
    return mask, depth, 0.2


def flat_like(mask):
    """Candidate with the reference's silhouette and no interior structure."""
    return (np.where(mask, 1.0, 0.0).astype(np.float32),
            np.where(mask, 0.45, 0.0).astype(np.float32))


def test_the_reference_fixture_really_carries_interior_structure():
    mask, depth, s = stepped()
    assert int(interior_depth_edges(depth, mask, s).sum()) >= MIN_DEPTH_EDGE_PX


def test_flattened_interior_depth_is_a_failure_not_a_vacuous_pass():
    """The audit's F01 counterexample: 348 reference edge px, 0 in the candidate."""
    mask, depth, s = stepped()
    alpha, flat = flat_like(mask)
    view = evaluate_view(alpha, flat, mask, depth, s)
    assert view["depth_edge_px_mesh"] >= MIN_DEPTH_EDGE_PX
    assert view["depth_edge_px_gs"] == 0
    assert view["status"]["depth_edge_p95_px"] == CANDIDATE_MISSING
    assert view["status"]["occlusion_order_agreement"] == CANDIDATE_MISSING
    # the silhouette is untouched, so G1 must still be OK -- the failure is G2/G3
    assert view["status"]["silhouette_iou"] == OK

    result = judge(aggregate([view] * 32), THRESHOLDS)
    assert result["verdict"] == "FAIL"
    assert any("depth_edge" in f for f in result["failures"])
    assert not any("depth_edge" in v for v in result["vacuous"])


def test_one_bad_view_among_thirty_one_good_is_not_averaged_away():
    """A gate is a promise about every view; the bad one was being dropped."""
    mask, depth, s = stepped()
    good = evaluate_view(np.where(mask, 1.0, 0.0).astype(np.float32), depth,
                         mask, depth, s)
    bad = evaluate_view(*flat_like(mask), mesh_mask=mask, mesh_depth=depth,
                        scale_m=s)
    agg = aggregate([good] * 31 + [bad])
    assert agg["status_counts"]["depth_edge_p95_px"][OK] == 31
    assert agg["status_counts"]["depth_edge_p95_px"][CANDIDATE_MISSING] == 1
    assert judge(agg, THRESHOLDS)["verdict"] == "FAIL"


def test_a_reference_without_the_structure_is_vacuous_not_a_pass():
    """The other half of the conflation: nothing to check is not a pass."""
    mask = np.zeros((SIZE, SIZE), bool)
    mask[LO:HI, LO:HI] = True
    depth = np.where(mask, 0.45, 0.0).astype(np.float32)   # convex, no interior step
    alpha = np.where(mask, 1.0, 0.0).astype(np.float32)
    view = evaluate_view(alpha, depth, mask, depth, 0.2)
    assert view["status"]["depth_edge_p95_px"] == NOT_APPLICABLE
    assert view["status"]["hole_alpha_p95"] == NOT_APPLICABLE
    result = judge(aggregate([view] * 32), THRESHOLDS)
    assert result["verdict"] == "PASS"
    assert any("depth_edge" in v for v in result["vacuous"])
    assert result["failures"] == []


def test_an_empty_candidate_fails_rather_than_going_quiet():
    mask, depth, s = stepped()
    empty = np.zeros((SIZE, SIZE), np.float32)
    view = evaluate_view(empty, empty, mask, depth, s)
    assert view["status"]["silhouette_iou"] == CANDIDATE_MISSING
    assert view["status"]["depth_edge_p95_px"] == CANDIDATE_MISSING
    assert judge(aggregate([view] * 32), THRESHOLDS)["verdict"] == "FAIL"


def test_too_few_measurable_views_is_incomplete_not_pass():
    """Applicable, but not enough evidence -- a third distinct outcome."""
    mask, depth, s = stepped()
    good = evaluate_view(np.where(mask, 1.0, 0.0).astype(np.float32), depth,
                         mask, depth, s)
    convex = np.zeros((SIZE, SIZE), bool)
    convex[LO:HI, LO:HI] = True
    flat_ref = np.where(convex, 0.45, 0.0).astype(np.float32)
    na = evaluate_view(np.where(convex, 1.0, 0.0).astype(np.float32), flat_ref,
                       convex, flat_ref, 0.2)
    agg = aggregate([good] * 3 + [na] * 29)          # only 3 measurable, need 8
    result = judge(agg, THRESHOLDS)
    assert result["verdict"] == "INCOMPLETE"
    assert any("depth_edge" in s_ for s_ in result["incomplete"])


def test_a_non_finite_measurement_is_an_error_not_a_pass():
    mask, depth, s = stepped()
    view = evaluate_view(np.where(mask, 1.0, 0.0).astype(np.float32), depth,
                         mask, depth, s)
    view = dict(view)
    view["status"] = dict(view["status"])
    view["status"]["silhouette_iou"] = ERROR
    result = judge(aggregate([view] * 32), THRESHOLDS)
    assert result["verdict"] == ERROR
    assert result["errors"]


def test_subgate_verdicts_are_reported_individually():
    mask, depth, s = stepped()
    view = evaluate_view(*flat_like(mask), mesh_mask=mask, mesh_depth=depth,
                         scale_m=s)
    sub = judge(aggregate([view] * 32), THRESHOLDS)["subgates"]
    assert sub["silhouette_iou"]["verdict"] == "PASS"
    assert sub["depth_edge_p95_px"]["verdict"] == "FAIL"
    assert sub["occlusion_order_agreement"]["verdict"] == "FAIL"
    assert sub["hole_alpha_p95"]["verdict"] == "VACUOUS"
