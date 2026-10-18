#!/usr/bin/env python3
"""W2 scene composition: the asset must land at its true depth.

A composite that looks plausible and is wrong is the whole risk here -- an
object drawn in front of the gripper holding it reads as a perfectly ordinary
picture.  So every ordering case is a test, and the "zero means background"
convention gets its own, because treating 0 as the nearest depth renders the
scene inside out while still producing an image.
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

from scene_composition import (  # noqa: E402
    as_far_where_empty,
    composite,
    occlusion_report,
)

H = W = 8
RED = (255, 0, 0)
BLUE = (0, 0, 255)


def plane(colour):
    img = np.zeros((H, W, 3), np.uint8)
    img[:, :] = colour
    return img


def test_the_asset_wins_where_it_is_nearer():
    out = composite(plane(RED), np.full((H, W), 0.2, np.float32),
                    np.ones((H, W), np.float32),
                    plane(BLUE), np.full((H, W), 0.9, np.float32))
    np.testing.assert_array_equal(out["rgb"][0, 0], RED)
    assert out["gs_in_front_fraction"] == 1.0
    assert out["gs_occluded_fraction"] == 0.0


def test_the_scene_wins_where_it_is_nearer():
    """The failure this module exists to prevent."""
    out = composite(plane(RED), np.full((H, W), 0.9, np.float32),
                    np.ones((H, W), np.float32),
                    plane(BLUE), np.full((H, W), 0.2, np.float32))
    np.testing.assert_array_equal(out["rgb"][0, 0], BLUE)
    assert out["gs_in_front_fraction"] == 0.0
    assert out["gs_occluded_fraction"] == 1.0


def test_a_gripper_in_front_hides_the_half_of_the_asset_behind_it():
    gs_d = np.full((H, W), 0.5, np.float32)
    nat_d = np.zeros((H, W), np.float32)      # background everywhere...
    nat_d[:, :W // 2] = 0.3                   # ...except a near bar on the left
    out = composite(plane(RED), gs_d, np.ones((H, W), np.float32),
                    plane(BLUE), nat_d)
    np.testing.assert_array_equal(out["rgb"][0, 0], BLUE), "occluded half"
    np.testing.assert_array_equal(out["rgb"][0, W - 1], RED), "visible half"
    assert abs(out["gs_occluded_fraction"] - 0.5) < 1e-6


def test_zero_native_depth_means_background_not_touching_the_lens():
    """Treating 0 as the nearest depth renders the scene inside out."""
    out = composite(plane(RED), np.full((H, W), 5.0, np.float32),
                    np.ones((H, W), np.float32),
                    plane(BLUE), np.zeros((H, W), np.float32))
    np.testing.assert_array_equal(out["rgb"][0, 0], RED), (
        "a background pixel must lose to an asset 5 m away")


def test_a_transparent_asset_does_not_paint_over_the_scene():
    out = composite(plane(RED), np.full((H, W), 0.1, np.float32),
                    np.zeros((H, W), np.float32),      # alpha 0 everywhere
                    plane(BLUE), np.full((H, W), 0.9, np.float32))
    np.testing.assert_array_equal(out["rgb"][0, 0], BLUE)
    assert out["gs_visible_pixels"] == 0


def test_partial_coverage_blends_only_where_the_asset_is_in_front():
    alpha = np.full((H, W), 0.75, np.float32)
    out = composite(plane(RED), np.full((H, W), 0.2, np.float32), alpha,
                    plane(BLUE), np.full((H, W), 0.9, np.float32))
    px = out["rgb"][0, 0]
    assert px[0] == 191 and px[2] == 64, "expected a 0.75 blend, got %s" % px


def test_premultiplied_gs_rgb_is_not_multiplied_by_alpha_twice():
    """Installed gsplat emits premultiplied RGB on a black background.

    A half-covered red of100 is already a straight red of200 times0.5.
    Over a blue100 background, the result must be red100/blue50. Multiplying
    the Gaussian RGB a second time produces red50, a dark boundary even when
    the depth ordering and standalone render tests pass.
    """
    out = composite(plane((100, 0, 0)), np.full((H, W), .2, np.float32),
                    np.full((H, W), .5, np.float32), plane((0, 0, 100)),
                    np.full((H, W), .9, np.float32), rgb_alpha_mode="premultiplied")
    np.testing.assert_array_equal(out["rgb"][0, 0], (100, 0, 50))


def test_hidden_premultiplied_rgb_keeps_the_native_occluder_exact():
    """A colour-mode correction must preserve the existing visibility rule.

    The same half-covered Gaussian behind a nearer native surface contributes
    no RGB, so the occluder's byte values remain exact.
    """
    out = composite(plane((100, 0, 0)), np.full((H, W), .9, np.float32),
                    np.full((H, W), .5, np.float32), plane((0, 0, 100)),
                    np.full((H, W), .2, np.float32), rgb_alpha_mode="premultiplied")
    np.testing.assert_array_equal(out["rgb"][0, 0], (0, 0, 100))


def test_unknown_rgb_alpha_mode_is_refused():
    """Ambiguous colour representations require an explicit supported mode."""
    with pytest.raises(ValueError, match="rgb_alpha_mode"):
        composite(plane(RED), np.full((H, W), .2, np.float32),
                  np.ones((H, W), np.float32), plane(BLUE),
                  np.full((H, W), .9, np.float32), rgb_alpha_mode="unknown")


def test_coverage_comes_from_alpha_not_from_depth_being_nonzero():
    """A gaussian field has partial coverage; a rasteriser does not."""
    alpha = np.zeros((H, W), np.float32)
    alpha[:, :W // 2] = 1.0
    out = composite(plane(RED), np.full((H, W), 0.2, np.float32), alpha,
                    plane(BLUE), np.full((H, W), 0.9, np.float32))
    np.testing.assert_array_equal(out["rgb"][0, 0], RED)
    np.testing.assert_array_equal(out["rgb"][0, W - 1], BLUE)


def test_as_far_where_empty_replaces_holes_with_infinity():
    d = np.array([[0.0, 0.5]], np.float32)
    out = as_far_where_empty(d, d > 0)
    assert out[0, 0] == np.inf and out[0, 1] == 0.5


def test_the_composite_depth_is_the_nearer_of_the_two():
    out = composite(plane(RED), np.full((H, W), 0.2, np.float32),
                    np.ones((H, W), np.float32),
                    plane(BLUE), np.full((H, W), 0.9, np.float32))
    assert np.allclose(out["depth_m"], 0.2)


def test_a_fully_empty_composite_reports_background_depth_as_zero():
    out = composite(plane(RED), np.zeros((H, W), np.float32),
                    np.zeros((H, W), np.float32),
                    plane(BLUE), np.zeros((H, W), np.float32))
    assert np.all(out["depth_m"] == 0.0), "background must round-trip as 0"


def test_occlusion_report_counts_without_making_a_picture():
    gs_d = np.full((H, W), 0.5, np.float32)
    nat_d = np.zeros((H, W), np.float32)
    nat_d[:, :W // 2] = 0.3
    r = occlusion_report(np.ones((H, W), np.float32), gs_d, nat_d)
    assert r["verdict"] == "OK"
    assert r["occluded_pixels"] == H * W // 2
    assert abs(r["occluded_fraction"] - 0.5) < 1e-6


def test_occlusion_report_abstains_when_the_asset_covers_nothing():
    r = occlusion_report(np.zeros((H, W), np.float32),
                         np.zeros((H, W), np.float32),
                         np.zeros((H, W), np.float32))
    assert r["verdict"] == "NOT_APPLICABLE"


def test_mismatched_inputs_are_rejected():
    with pytest.raises(ValueError, match="must both be"):
        composite(plane(RED), np.zeros((H, W), np.float32),
                  np.ones((H, W), np.float32),
                  np.zeros((H, W + 1, 3), np.uint8), np.zeros((H, W), np.float32))
    with pytest.raises(ValueError, match="uint8"):
        composite(plane(RED).astype(np.float32), np.zeros((H, W), np.float32),
                  np.ones((H, W), np.float32), plane(BLUE),
                  np.zeros((H, W), np.float32))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        composite(plane(RED), np.zeros((H, W), np.float32),
                  np.full((H, W), 2.0, np.float32), plane(BLUE),
                  np.zeros((H, W), np.float32))


def test_negative_depth_is_rejected():
    with pytest.raises(ValueError, match="non-negative"):
        composite(plane(RED), np.full((H, W), -1.0, np.float32),
                  np.ones((H, W), np.float32), plane(BLUE),
                  np.zeros((H, W), np.float32))
