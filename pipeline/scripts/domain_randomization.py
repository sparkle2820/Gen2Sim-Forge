#!/usr/bin/env python3
"""Photometric jitter on MJWarp observations, sized to the measured domain gap.

## Why this and not the mixed-domain corpus

`ADR-0002` retired the mixed-domain corpus: it was built for a Flow-Qwen
imitation fine-tune on a route abandoned a week earlier, and online RL does not
consume a re-rendered demonstration set. But the problem that corpus was aimed
at is still live in RL, in the same shape -- **rollouts happen in the MJWarp
visual domain and the judge is CPU-strict**.

Mixing renderers per step is not an option, measured rather than assumed:

    MJWarp   32 worlds x 2 cameras     19.7 ms/batch   ->  0.61 ms/frame
    CPU      1 world  x 2 cameras     147.7 ms/frame            240x slower

One RL run is about 676k frames: 0.12 h all-MJWarp against **27.7 h** all-CPU.
Rendering on CPU is what MJWarp exists to avoid.

So the RL-side analogue is to perturb the MJWarp image instead.

## The magnitudes are calibrated, not conventional

The usual reflex is +/-0.1 brightness because that is what people use. Measured
on a real MJWarp fixture image, +/-0.1 produces an MAE of **7.3**, and even
+/-0.2 only reaches **10.1** -- while the domain gap this is meant to span is
**13.1 (libero_spatial) to 38.4 (libero_object)**. Conventional ranges would
randomise over a band narrower than the difference that matters.

Swept on the same image, 24 draws per setting:

    b     c     g      median MAE   p95
    0.20  0.00  0.00       13.76   21.17
    0.40  0.00  0.00       26.11   38.66
    0.20  0.25  0.20       15.74   25.73
    0.30  0.30  0.25       24.40   44.84    <- DEFAULT
    0.40  0.40  0.30       23.18   44.21

`0.30/0.30/0.25` is the default because its spread covers the whole measured
band rather than sitting at one end.

⚠️ Single draws are noisy -- `b=0.30` alone measured a LOWER median than
`b=0.20` over 24 samples. Judge a setting by its distribution, not one number.

## What this does not claim

Photometric jitter spans brightness, contrast and colour balance. The render gap
also contains **material fallback** -- MJWarp's raycaster is lambertian diffuse
only, with no physically based materials -- and no amount of gain on the output
image reproduces a different BRDF. So this covers part of the gap by
construction, and how much is unmeasured.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

# Calibrated above. Changing these without re-running the sweep replaces a
# measured range with a guess.
DEFAULT_BRIGHTNESS = 0.30
DEFAULT_CONTRAST = 0.30
DEFAULT_CHANNEL_GAIN = 0.25

# The band the defaults are sized to span, from the 16-state-per-task
# cross-suite measurement (`docs/09`).
MEASURED_GAP_MAE = (13.1, 38.4)


@dataclass(frozen=True)
class PhotometricJitter:
    """Per-world photometric perturbation of a batched image tensor.

    Per WORLD, not per batch: the point of 32 parallel worlds is 32 different
    perturbations in one update. One draw shared across the batch would give the
    policy a single domain per step and waste the parallelism.
    """
    brightness: float = DEFAULT_BRIGHTNESS
    contrast: float = DEFAULT_CONTRAST
    channel_gain: float = DEFAULT_CHANNEL_GAIN
    enabled: bool = False           # opt-in: it changes what training sees

    def __post_init__(self):
        for name in ("brightness", "contrast", "channel_gain"):
            v = getattr(self, name)
            if not 0.0 <= v < 1.0:
                raise ValueError(f"{name} must be in [0, 1), got {v}")
        if self.enabled and self.brightness == self.contrast == self.channel_gain == 0.0:
            raise ValueError(
                "enabled with every magnitude at zero: that is a no-op wearing "
                "the name of an intervention, and the run record would claim "
                "randomisation was on")

    def apply(self, images, generator=None):
        """`images`: float tensor (N, C, H, W) or (N, H, W, C) in [0, 1].

        Returns a new tensor; the input is not modified, because the caller may
        also be logging or hashing the raw render.
        """
        import torch

        if not self.enabled:
            return images
        x = images
        if x.ndim != 4:
            raise ValueError(f"expected a batched image tensor (4 dims), got {tuple(x.shape)}")
        channels_first = x.shape[1] in (1, 3) and x.shape[-1] not in (1, 3)
        n = x.shape[0]
        dev, dt = x.device, x.dtype

        def draw(scale, shape):
            if scale == 0.0:
                return torch.ones(shape, device=dev, dtype=dt)
            u = torch.rand(shape, device=dev, dtype=dt, generator=generator)
            return 1.0 + (u * 2.0 - 1.0) * scale

        out = x * draw(self.brightness, (n, 1, 1, 1))

        if self.contrast:
            dims = (1, 2, 3)
            mean = out.mean(dim=dims, keepdim=True)
            out = (out - mean) * draw(self.contrast, (n, 1, 1, 1)) + mean

        if self.channel_gain:
            shape = (n, 3, 1, 1) if channels_first else (n, 1, 1, 3)
            if (x.shape[1] if channels_first else x.shape[-1]) != 3:
                shape = (n, 1, 1, 1)        # not RGB; fall back to a scalar gain
            out = out * draw(self.channel_gain, shape)

        return out.clamp_(0.0, 1.0)

    def describe(self) -> dict:
        """For the run record. A randomised run that does not say so, or says so
        without its magnitudes, cannot be compared with anything later."""
        return {"enabled": self.enabled, "brightness": self.brightness,
                "contrast": self.contrast, "channel_gain": self.channel_gain,
                "calibrated_against_mae": list(MEASURED_GAP_MAE)}


def from_config(cfg) -> PhotometricJitter:
    """Build from an RLinf-style config mapping.

    Absent means disabled -- randomisation must be asked for. Defaulting it on
    would change what every existing run trains on without anything recording it.
    """
    section = (cfg or {}).get("domain_randomization") or {}
    return PhotometricJitter(
        brightness=float(section.get("brightness", DEFAULT_BRIGHTNESS)),
        contrast=float(section.get("contrast", DEFAULT_CONTRAST)),
        channel_gain=float(section.get("channel_gain", DEFAULT_CHANNEL_GAIN)),
        enabled=bool(section.get("enabled", False)),
    )
