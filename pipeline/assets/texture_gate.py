#!/usr/bin/env python3
"""Texture gate: does a generated asset have the right overall colour?

Compares two renders on a white background -- the generator's input image and the
built asset seen from the same camera -- by the CIE Lab mean colour of their object
pixels.  In the 18-object LIBERO set (2026-09-25, decision.md §61) the distances
were 8.5-29 for 17 objects and **53** for ``black_book``, which Hunyuan3D painted
white from two different input views; Seed3D's book scored 4.7.  The original
asset against its own input image scores 0.7, the floor of the measure.  The gate
fails above ``GATE_DELTA_E`` and the factory regenerates with another generator.

Blind spot, by construction: a mean colour cannot see a small missing pattern.  A
wine bottle rendered without its label scored 9.3.  That case is caught by looking
at the build render, not by this number.

sRGB -> Lab is the standard D65 formula written out here because the evaluation
environment has no scikit-image and must not have packages installed into it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

GATE_DELTA_E = 40.0
#: A pixel counts as object when its brightest channel is below this (white bg).
WHITE_THRESHOLD = 250


def rgb2lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB in [0, 1], shape (..., 3) -> CIE Lab (D65)."""
    rgb = np.asarray(rgb, float)
    c = np.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    M = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])
    xyz = c @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 216 / 24389, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]),
                     200 * (f[..., 1] - f[..., 2])], -1)


def object_mean_lab(image: np.ndarray, white_threshold: int = WHITE_THRESHOLD) -> np.ndarray:
    """Mean Lab colour of the non-background pixels of an 8-bit RGB image."""
    a = np.asarray(image)
    if a.ndim != 3 or a.shape[2] < 3:
        raise ValueError(f"expected an HxWx3 RGB image, got shape {a.shape}")
    a = a[..., :3].astype(float)
    mask = a.max(axis=2) < white_threshold
    if not mask.any():
        raise ValueError("no object pixels: the image is all background")
    return rgb2lab(a[mask] / 255.0).mean(0)


@dataclass(frozen=True)
class GateResult:
    delta_e: float
    passed: bool
    lightness_ref: float
    lightness_gen: float


def texture_gate(reference: np.ndarray, generated: np.ndarray,
                 threshold: float = GATE_DELTA_E) -> GateResult:
    """Mean-colour distance between input image and asset render, and the verdict."""
    lr, lg = object_mean_lab(reference), object_mean_lab(generated)
    d = float(np.linalg.norm(lr - lg))
    return GateResult(delta_e=round(d, 2), passed=d <= threshold,
                      lightness_ref=round(float(lr[0]), 2), lightness_gen=round(float(lg[0]), 2))
