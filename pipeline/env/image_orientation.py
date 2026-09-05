#!/usr/bin/env python3
"""Which way up the policy sees the frame -- named, never defaulted.

MJWarp's renderer and LIBERO's `OffScreenRenderEnv` hand back frames in
different orientations, and the correct composition depends on where the frames
came from. Getting it wrong does not raise: the policy runs, emits plausible
actions, and fails every episode. The measured cost so far is 0/16 (recorded in
`make_obs_bridge`'s docstring) and 0/20 (the first OpenVLA-OFT run, which used
the right checkpoint through the right env and scored zero purely because the
transform was omitted; stating `mjwarp_hflip` took it to 13/20).

📌 This table lived in `turbovla_batch_policy.py` until 2026-09-04. TurboVLA is
retired, but the table never had anything to do with it -- it is numpy slicing
about camera conventions, and `openvla_oft_policy` was importing it out of
`legacy/turbovla/`. A mainline module reaching into a retired line for the one
piece of state that has already cost two zero scores is exactly the dependency
that goes stale quietly, so it moved here and `turbovla_batch_policy` now
re-exports it.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

__all__ = ["IMAGE_TRANSFORMS", "resolve_image_transform"]

#: Named orientation conventions. Callers state one; there is no default.
IMAGE_TRANSFORMS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    # LIBERO OffScreenRenderEnv frames, matching TurboVLA's own evaluator.
    "libero_rot180": lambda a: a[:, ::-1, ::-1],
    # MJWarp frames already in policy convention (see collect_mjwarp_vision_pairs:
    # `mjwarp_policy_transform = hflip`).
    "mjwarp_hflip": lambda a: a[:, :, ::-1],
    "none": lambda a: a,
}


def resolve_image_transform(image_transform: str | Callable) -> Callable:
    """Look up a named convention, or pass a callable through.

    Raises `ValueError` naming the valid keys rather than falling back to any
    of them. A default here would be indistinguishable, at the call site, from
    a caller that thought about it -- which is how the two zero scores happened.
    """
    if callable(image_transform):
        return image_transform
    if image_transform not in IMAGE_TRANSFORMS:
        raise ValueError(
            f"image_transform must be stated explicitly, one of "
            f"{sorted(IMAGE_TRANSFORMS)}; got {image_transform!r}"
        )
    return IMAGE_TRANSFORMS[image_transform]
