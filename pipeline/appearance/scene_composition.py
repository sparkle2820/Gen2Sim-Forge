#!/usr/bin/env python3
"""Composite a GS-rendered asset into a natively-rendered scene, by depth.

Rendering one object on black answers "does the asset look right".  A policy
never sees that: it sees the asset among a robot arm, a table and other
objects, and what it needs to be true is that the asset is drawn in FRONT of
what it is in front of and BEHIND what it is behind.  Colour alone cannot say
which; depth can, and only if both sides mean the same thing by it.

So the contract is stated here rather than assumed, because every way this goes
wrong looks like a plausible picture:

    depth is metres along the camera's view axis;
    0 means NO SURFACE -- the convention the conditioning renderer writes --
    and is treated as infinitely far, never as "touching the lens";
    coverage comes from alpha, not from depth being non-zero, because a
    gaussian field has partial coverage and a rasteriser does not.

`composite` is pure and takes arrays, so the ordering logic can be tested
without a renderer.  The failure it exists to prevent -- an object floating in
front of the gripper that is holding it -- is a test below, not a hope.
"""
from __future__ import annotations

import numpy as np

# Below this, a gaussian field is not covering the pixel enough for its depth
# to mean anything.
DEFAULT_ALPHA_FLOOR = 0.5
FAR = np.float32(np.inf)


def _as_depth(depth, name):
    d = np.asarray(depth, dtype=np.float32)
    if not np.all(np.isfinite(d) | (d == np.inf)):
        raise ValueError("%s must be finite or +inf" % name)
    if np.any(d < 0.0):
        raise ValueError("%s must be non-negative; depth is a distance" % name)
    return d


def as_far_where_empty(depth, valid):
    """Turn the 'zero means background' convention into an explicit infinity.

    Leaving zeros in place is the bug this prevents: zero is the NEAREST
    possible depth, so a background pixel would win every ordering comparison
    and the scene would render inside out.
    """
    d = _as_depth(depth, "depth")
    out = np.where(np.asarray(valid, dtype=bool), d, FAR)
    return out.astype(np.float32)


def composite(gs_rgb, gs_depth_m, gs_alpha, native_rgb, native_depth_m,
              alpha_floor: float = DEFAULT_ALPHA_FLOOR, *,
              rgb_alpha_mode: str = "straight"):
    """Return the scene with the GS asset placed at its true depth.

    ``native_depth_m`` uses the renderer's convention: 0 means background.
    ``gs_depth_m`` is only read where ``gs_alpha >= alpha_floor``.

    ``rgb_alpha_mode="premultiplied"`` is required for gsplat rasterization
    against a black background: that RGB already contains its alpha factor.
    ``straight`` preserves the unweighted RGB contract for existing callers.
    """
    if rgb_alpha_mode not in {"straight", "premultiplied"}:
        raise ValueError("rgb_alpha_mode must be 'straight' or 'premultiplied'")
    gs = np.asarray(gs_rgb)
    nat = np.asarray(native_rgb)
    if gs.shape != nat.shape or gs.ndim != 3 or gs.shape[2] != 3:
        raise ValueError("gs_rgb and native_rgb must both be [H, W, 3] and match")
    if gs.dtype != np.uint8 or nat.dtype != np.uint8:
        raise ValueError("both images must be uint8")
    alpha = np.asarray(gs_alpha, dtype=np.float32)
    if alpha.shape != gs.shape[:2]:
        raise ValueError("gs_alpha must match the image plane")
    if np.any(alpha < 0.0) or np.any(alpha > 1.0):
        raise ValueError("gs_alpha must lie in [0, 1]")

    gs_valid = alpha >= float(alpha_floor)
    gs_d = as_far_where_empty(gs_depth_m, gs_valid)
    nat_d = as_far_where_empty(native_depth_m,
                               np.asarray(native_depth_m, dtype=np.float32) > 0.0)

    in_front = gs_valid & (gs_d < nat_d)
    weight = np.where(in_front, alpha, 0.0).astype(np.float32)[..., None]
    gs_weight = weight if rgb_alpha_mode == "straight" else in_front[..., None]
    blended = gs.astype(np.float32) * gs_weight + nat.astype(np.float32) * (1.0 - weight)
    out_rgb = np.clip(blended + 0.5, 0, 255).astype(np.uint8)
    out_depth = np.minimum(gs_d, nat_d)
    out_depth = np.where(np.isfinite(out_depth), out_depth, 0.0).astype(np.float32)
    return {
        "rgb": out_rgb,
        "depth_m": out_depth,
        "gs_in_front_fraction": float(in_front.mean()),
        "gs_occluded_fraction": float((gs_valid & ~in_front).mean()),
        "gs_visible_pixels": int(in_front.sum()),
    }


def occlusion_report(gs_alpha, gs_depth_m, native_depth_m,
                     alpha_floor: float = DEFAULT_ALPHA_FLOOR) -> dict:
    """How much of the asset the scene hides, without producing an image.

    Useful as an acceptance quantity on its own: a composite that is correct
    in colour but places the asset entirely in front of an occluder shows
    ``gs_occluded_fraction == 0`` where it should not.
    """
    alpha = np.asarray(gs_alpha, dtype=np.float32)
    valid = alpha >= float(alpha_floor)
    gs_d = as_far_where_empty(gs_depth_m, valid)
    nat_d = as_far_where_empty(native_depth_m,
                               np.asarray(native_depth_m, dtype=np.float32) > 0.0)
    covered = int(valid.sum())
    if covered == 0:
        return {"verdict": "NOT_APPLICABLE",
                "reason": "the asset covers no pixel at this alpha floor"}
    front = int((valid & (gs_d < nat_d)).sum())
    return {"verdict": "OK", "asset_pixels": covered, "visible_pixels": front,
            "occluded_pixels": covered - front,
            "occluded_fraction": (covered - front) / covered}
