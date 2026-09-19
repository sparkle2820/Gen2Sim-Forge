"""Appearance fidelity with the label's azimuth searched out, not left to chance.

The first run of this comparison reported 14-16 dB for every arm and ranked TRELLIS.2
above Seed3D by 0.5 dB.  That ranking is not usable: `tomato_sauce` is near
rotationally symmetric, so the ICP that aligns the geometry leaves the rotation about
the can's axis unconstrained, and each arm's label lands at an arbitrary azimuth.  The
PSNR then measures where the label happened to stop, which swamps any difference in
texture quality.  The repo already knew this -- `Check/README.md` records it as the
reason the appearance comparison had not been run.

So the azimuth about the benchmark's own principal axis becomes a searched parameter:
coarse sweep, then a refinement, and the reported number is the best alignment each arm
can reach.  That isolates "how good is the texture" from "where did the seam land".
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import trimesh

sys.path.insert(0, "/root")
sys.path.insert(0, "/root/a07_testrepo/pipeline/assets")
os.environ.setdefault("MUJOCO_GL", "egl")

from appearance_compare import (ARMS, GT, GT_SCALE, SEEDS, biggest,  # noqa: E402
                                export_textured, psnr, render)
from mesh_weld import weld  # noqa: E402

OUT = "/root/appearance_az"
COARSE = 24          # 15 degree steps
REFINE = 8           # +/- one coarse step, 8 samples


def principal_axis(m):
    """The can's own axis: the eigenvector of the vertex covariance with the extreme
    spread.  For a cylinder that is the symmetry axis, which is exactly the rotation the
    ICP could not pin down."""
    v = np.asarray(m.vertices) - np.asarray(m.vertices).mean(axis=0)
    w, vec = np.linalg.eigh(np.cov(v.T))
    return vec[:, int(np.argmax(w))]


def main() -> int:
    from PIL import Image
    os.makedirs(OUT, exist_ok=True)
    gt = weld(biggest(GT))
    gt.apply_scale(GT_SCALE)
    centre = (gt.bounds[0] + gt.bounds[1]) / 2.0
    radius = float(np.linalg.norm(gt.bounds[1] - gt.bounds[0])) / 2.0
    axis = principal_axis(gt)
    az = [360.0 * i / 8 for i in range(8)]

    gt_obj, gt_tex = export_textured(gt, OUT, "benchmark")
    gt_frames = render(gt_obj, gt_tex, az, 512, centre, radius)
    print("benchmark rendered; can axis %s" % np.round(axis, 3), flush=True)

    rows, sheet = [], []
    sheet.append(np.concatenate(gt_frames, axis=1))
    for fam, pattern in ARMS:
        for seed in SEEDS:
            p = pattern % seed
            if not os.path.exists(p):
                continue
            m0 = weld(biggest(p))
            matrix, cost = trimesh.registration.mesh_other(m0, gt, samples=2000,
                                                           scale=True, icp_first=10,
                                                           icp_final=50)
            m0.apply_transform(matrix)
            stem = "%s_%d" % (fam, seed)

            def score(theta, views):
                m = m0.copy()
                m.apply_transform(trimesh.transformations.rotation_matrix(
                    math.radians(theta), axis, centre))
                obj, tex = export_textured(m, OUT, "%s_probe" % stem)
                if obj is None:
                    return None, None
                fr = render(obj, tex, views, 512, centre, radius)
                ref = [gt_frames[az.index(v)] for v in views]
                return float(np.mean([psnr(a, b) for a, b in zip(fr, ref)])), fr

            probe_views = [az[0], az[4]]
            coarse = []
            for i in range(COARSE):
                t = 360.0 * i / COARSE
                s, _ = score(t, probe_views)
                if s is None:
                    break
                coarse.append((s, t))
            if not coarse:
                print("%-12s no texture, skipped" % stem, flush=True)
                continue
            best_s, best_t = max(coarse)
            step = 360.0 / COARSE
            for i in range(REFINE):
                t = best_t - step + 2 * step * i / (REFINE - 1)
                s, _ = score(t, probe_views)
                if s is not None and s > best_s:
                    best_s, best_t = s, t
            full, frames = score(best_t, az)
            naive, _ = score(0.0, az)
            rows.append({"arm": stem, "icp_cost": float(cost),
                         "best_azimuth_deg": best_t, "psnr_at_best": full,
                         "psnr_at_zero": naive, "gain_db": full - naive})
            sheet.append(np.concatenate(frames, axis=1))
            print("%-12s best azimuth %6.1f deg  PSNR %5.2f dB (unaligned %5.2f, "
                  "gain %+.2f)" % (stem, best_t, full, naive, full - naive), flush=True)

    Image.fromarray(np.concatenate(sheet, axis=0)).save(
        os.path.join(OUT, "appearance_aligned.png"))
    json.dump(rows, open(os.path.join(OUT, "appearance_azimuth.json"), "w"), indent=1)
    for fam, _ in ARMS:
        v = [r["psnr_at_best"] for r in rows if r["arm"].startswith(fam)]
        if v:
            print("%-10s aligned mean %5.2f dB over %d seeds (spread %.2f)"
                  % (fam, float(np.mean(v)), len(v), max(v) - min(v)))
    print("wrote %s/appearance_aligned.png" % OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
