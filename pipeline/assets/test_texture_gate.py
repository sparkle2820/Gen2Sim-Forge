#!/usr/bin/env python3
"""The texture gate's colour arithmetic, on images whose answer is known by hand.

The gate caught a black book painted white (ΔE 53) and passed 17 correct objects
(8.5-29) in the 18-object set (decision.md §61).  These tests pin the pieces that
number rests on: the Lab conversion at its anchor points, the white-background mask,
and the refusal to score an image with no object in it.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _modpath import setup as _setup  # noqa: E402

_setup()

import texture_gate as TG  # noqa: E402


def _img(obj_rgb, size=32, frac=0.25):
    a = np.full((size, size, 3), 255, np.uint8)
    k = int(size * frac)
    a[k:size - k, k:size - k] = obj_rgb
    return a


def test_lab_anchor_points():
    assert np.allclose(TG.rgb2lab(np.array([1.0, 1.0, 1.0])), [100, 0, 0], atol=0.05)
    assert np.allclose(TG.rgb2lab(np.array([0.0, 0.0, 0.0])), [0, 0, 0], atol=1e-6)


def test_identical_renders_pass_with_zero_distance():
    r = TG.texture_gate(_img((120, 40, 40)), _img((120, 40, 40)))
    assert r.delta_e == 0 and r.passed


def test_black_book_painted_white_fails():
    r = TG.texture_gate(_img((20, 20, 20)), _img((200, 200, 200)))
    assert not r.passed and r.delta_e > TG.GATE_DELTA_E and r.lightness_gen > r.lightness_ref


def test_background_is_excluded_from_the_mean():
    # same object colour, different amount of white around it: same verdict
    assert TG.texture_gate(_img((90, 90, 30), frac=0.1), _img((90, 90, 30), frac=0.4)).delta_e < 1e-9


def test_all_background_image_is_an_error():
    with pytest.raises(ValueError, match="no object pixels"):
        TG.object_mean_lab(np.full((8, 8, 3), 255, np.uint8))
