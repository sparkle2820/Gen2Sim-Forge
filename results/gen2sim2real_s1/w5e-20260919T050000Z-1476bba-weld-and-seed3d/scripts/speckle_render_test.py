"""Is the Seed3D speckle aliasing or geometry?

The geometric measures say the Seed3D surface is the smoothest of the three (one-ring
offset 1.1 um against the benchmark's 25.0), and its triangles are 0.24 mm -- 0.81 of a
pixel in the 420 px acceptance render.  If the speckle is aliasing, rendering the SAME
mesh at 4x and box-filtering back to 420 px must remove it; if it is geometry, it will
survive supersampling.

Emits both renders side by side plus the per-pixel standard deviation in a smooth patch,
which is the number that decides it.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, "/root")
os.environ.setdefault("MUJOCO_GL", "egl")

from w5d_check_render import render  # noqa: E402

ARMS = [("sd_42", "/root/s2_cond_all/sd_42/canonical.obj"),
        ("hy_42", "/root/s2_cond_all/hy_42/canonical.obj"),
        ("benchmark", "/root/s2_cond_all/benchmark/canonical.obj")]
AZ = [35]
OUT = "/root/check_speckle"


def downsample(img, k):
    h, w, c = img.shape
    return img.reshape(h // k, k, w // k, k, c).mean(axis=(1, 3)).astype(np.uint8)


def roughness(img):
    """Per-pixel deviation inside a central patch, after removing the smooth gradient."""
    g = img.astype(np.float64).mean(axis=2)
    h, w = g.shape
    p = g[h // 3:2 * h // 3, w // 3:2 * w // 3]
    # subtract a local 5x5 mean: what is left is pixel-scale variation, not shading
    k = 5
    pad = np.pad(p, k // 2, mode="edge")
    sm = np.stack([pad[i:i + p.shape[0], j:j + p.shape[1]]
                   for i in range(k) for j in range(k)]).mean(axis=0)
    return float((p - sm).std())


def main() -> int:
    from PIL import Image
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for tag, path in ARMS:
        lo = render(path, AZ, 420)[0]
        hi = downsample(render(path, AZ, 1680)[0], 4)
        rl, rh = roughness(lo), roughness(hi)
        print("%-10s 420px roughness %6.3f | 4x supersampled %6.3f | reduction %5.1f%%"
              % (tag, rl, rh, 100 * (1 - rh / max(rl, 1e-9))), flush=True)
        rows.append(np.concatenate([lo, hi], axis=1))
    Image.fromarray(np.concatenate(rows, axis=0)).save(
        os.path.join(OUT, "speckle_420_vs_supersampled.png"))
    print("wrote %s/speckle_420_vs_supersampled.png (left 420 px, right 4x)" % OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
