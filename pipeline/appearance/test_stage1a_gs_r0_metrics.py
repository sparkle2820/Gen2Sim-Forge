#!/usr/bin/env python3
"""Regression tests for the audit's F07 counterexample.

`evaluate()` averaged absolute error over the WHOLE image and published it as
`masked_rgb_mae_mean`.  The name said masked; the computation was not.  On a
16x16 frame holding a 2x2 object rendered completely wrong, the audit measured
3.984 where the object's own error is 255.

These tests are written against the intended behaviour: the object number must
be computed over the mask, and it must not move when the amount of background
changes.  They would have failed before the fix.
"""
import os
import sys

import numpy as np

_p = os.path.abspath(__file__)
while os.path.basename(_p) != "pipeline":
    _parent = os.path.dirname(_p)
    if _parent == _p:
        raise RuntimeError("could not locate the pipeline/ root from %s" % __file__)
    _p = _parent
sys.path.insert(0, _p)
sys.path.insert(0, os.path.join(_p, "appearance"))


def _evaluate():
    """Import the function without dragging in torch/gsplat at module scope."""
    import importlib.util
    path = os.path.join(_p, "appearance", "stage1a_gs_r0.py")
    src = open(path, encoding="utf-8").read()
    # the module imports torch at top level; exec only the two functions we need
    ns = {"np": np}
    start = src.index("def psnr(")
    end = src.index("def main(")
    exec(compile(src[start:end], path, "exec"), ns)  # noqa: S102
    return ns["evaluate"]


evaluate = _evaluate()


def scene(frame=16, obj=2, wrong=True):
    """A tiny black frame with one bright object square, rendered all wrong."""
    gt = np.zeros((frame, frame, 3), np.float32)
    mask = np.zeros((frame, frame), bool)
    mask[:obj, :obj] = True
    gt[mask] = 1.0
    render = np.zeros_like(gt)
    if not wrong:
        render[mask] = 1.0
    return render, gt, mask


def test_roi_mae_reports_the_objects_own_error():
    """The audit's number: 2x2 object in a 16x16 frame, rendered entirely wrong."""
    r, g, m = scene()
    out = evaluate([r], [g], [m])
    assert out["roi_rgb_mae_mean"] == 255.0
    # and the whole-image figure, which is what used to be published, is tiny
    assert abs(out["full_image_rgb_mae_mean"] - 3.984) < 0.01
    assert "masked_rgb_mae_mean" not in out, "the misleading name must be gone"


def test_roi_metric_is_invariant_to_how_much_background_there_is():
    """The dilution the old metric suffered from, stated as a property."""
    small = evaluate(*[[x] for x in scene(frame=16)])
    large = evaluate(*[[x] for x in scene(frame=64)])
    assert small["roi_rgb_mae_mean"] == large["roi_rgb_mae_mean"] == 255.0
    # the whole-image number moves by 16x because only the background grew
    assert large["full_image_rgb_mae_mean"] < small["full_image_rgb_mae_mean"] / 10


def test_mask_area_fraction_is_reported_so_the_dilution_is_visible():
    r, g, m = scene(frame=16, obj=2)
    out = evaluate([r], [g], [m])
    assert abs(out["mask_area_fraction_mean"] - 4.0 / 256.0) < 1e-5
    # the two MAEs differ by exactly the area fraction, which is the point
    ratio = out["full_image_rgb_mae_mean"] / out["roi_rgb_mae_mean"]
    assert abs(ratio - out["mask_area_fraction_mean"]) < 1e-4


def test_outside_silhouette_residual_is_separated_from_object_error():
    """Floaters and background bleed are a different defect from wrong colour."""
    r, g, m = scene(wrong=False)          # object correct
    r = r.copy()
    r[8:12, 8:12] = 1.0                   # a floater in the background
    out = evaluate([r], [g], [m])
    assert out["roi_rgb_mae_mean"] == 0.0, "the object itself is perfect"
    assert out["outside_silhouette_mae_mean"] > 0.0, "the floater must show up"


def test_a_perfect_render_scores_zero_everywhere():
    r, g, m = scene(wrong=False)
    out = evaluate([r], [g], [m])
    assert out["roi_rgb_mae_mean"] == 0.0
    assert out["full_image_rgb_mae_mean"] == 0.0
    assert out["outside_silhouette_mae_mean"] == 0.0


def test_roi_numbers_are_omitted_rather_than_faked_without_masks():
    r, g, _ = scene()
    out = evaluate([r], [g])
    assert "full_image_rgb_mae_mean" in out
    assert "roi_rgb_mae_mean" not in out
    assert "mask_area_fraction_mean" not in out
