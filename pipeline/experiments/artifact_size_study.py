#!/usr/bin/env python3
"""What does a 3DGS artifact cost to keep, and what does making it smaller cost?

W6's second exit criterion is a storage strategy for the appearance artifacts,
and "8.4 MB per asset" is only half of what a decision needs.  The other half is
what is IN those bytes and what is lost by dropping some of it.

Two levers, measured rather than argued:

  opacity pruning   drop gaussians whose sigmoid opacity is below a threshold.
                    They are the ones that contribute least to any pixel, so if
                    a large fraction of the artifact is near-transparent the
                    size is mostly bookkeeping.
  float16           the artifact stores five float32 arrays; halving them is
                    lossy in a way that is easy to state and easy to measure.

Each candidate is re-scored on the SAME frozen test split as the released fit,
so the cost is in the same units as the number the package reports.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from skimage.metrics import structural_similarity

_p = os.path.abspath(__file__)
while os.path.basename(_p) != "pipeline" and _p != "/":
    _p = os.path.dirname(_p)
sys.path.insert(0, _p)
from _modpath import setup_remote  # noqa: E402

setup_remote()
import stage1a_gs_r0 as gs  # noqa: E402


def score(run_dir: Path, asset: str, splat: dict) -> dict:
    from gsplat import rasterization

    dev = gs.DEVICE
    _, cams = gs.load_camera_inputs(run_dir, asset, "test")
    gts, masks = gs.load_images(run_dir, asset, "test", "orig")
    t = lambda a: torch.tensor(np.ascontiguousarray(a), device=dev)  # noqa: E731
    viewmats = torch.stack([torch.tensor(np.asarray(c.viewmat_world_to_camera),
                                         dtype=torch.float32) for c in cams]).to(dev)
    Ks = torch.stack([torch.tensor(np.asarray(c.K), dtype=torch.float32)
                      for c in cams]).to(dev)
    with torch.no_grad():
        out, _, _ = rasterization(
            t(splat["means"]), t(splat["quats"]), t(splat["scales"]), t(splat["opac"]),
            t(splat["rgb"]), viewmats, Ks, cams[0].width, cams[0].height,
            near_plane=0.01, far_plane=10.0, render_mode="RGB")
    rends = out.clamp(0, 1).cpu().numpy()
    ps, ss, fl = [], [], []
    for r, g, m in zip(rends, gts, masks):
        ps.append(gs.psnr(r, g))
        ss.append(structural_similarity(g, r, channel_axis=2, data_range=1.0))
        lit = r.max(axis=2) > 0.02
        fl.append(float((lit & ~m).sum()) / max(float(lit.sum()), 1.0))
    return {"psnr_mean": float(np.mean(ps)), "psnr_min": float(np.min(ps)),
            "ssim_mean": float(np.mean(ss)), "floater_frac_max": float(np.max(fl))}


def size_of(splat: dict, dtype=np.float32) -> float:
    with tempfile.NamedTemporaryFile(suffix=".npz", delete=True) as f:
        np.savez(f.name, **{k: v.astype(dtype) for k, v in splat.items()})
        return os.path.getsize(f.name) / 2 ** 20


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--assets", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--thresholds", default="0.01,0.05,0.1,0.2")
    args = ap.parse_args()
    run_dir = Path(args.run_dir)
    gs.ensure_gsplat_cuda()
    app = {r["asset_id"]: r for r in
           json.loads((run_dir / "batch" / "appearance.json").read_text())["assets"]}
    ids = ([a.strip() for a in args.assets.split(",") if a.strip()]
           or [a for a in sorted(app) if app[a].get("ok")])
    taus = [float(t) for t in args.thresholds.split(",")]

    out = {"schema": "gen2sim2real_artifact_size_v1",
           "note": "each candidate re-scored on the frozen 32-view test split, the same "
                   "one the released fit reports",
           "assets": {}}
    print("%-5s %-16s %8s %8s %9s %9s %10s" % (
        "asset", "candidate", "points", "MB", "PSNR", "dPSNR", "floater max"))
    for aid in ids:
        splat = dict(np.load(app[aid]["npz"]))
        base = score(run_dir, aid, splat)
        rows = {"full_float32": {"points": int(len(splat["opac"])),
                                 "mb": round(size_of(splat), 2), **base, "d_psnr": 0.0}}
        print("%-5s %-16s %8d %8.2f %9.3f %9s %10.5f" % (
            aid, "full float32", rows["full_float32"]["points"], rows["full_float32"]["mb"],
            base["psnr_mean"], "-", base["floater_frac_max"]))
        f16 = {"points": int(len(splat["opac"])), "mb": round(size_of(splat, np.float16), 2)}
        cast = {k: v.astype(np.float16).astype(np.float32) for k, v in splat.items()}
        s = score(run_dir, aid, cast)
        f16.update(s, d_psnr=round(s["psnr_mean"] - base["psnr_mean"], 3))
        rows["full_float16"] = f16
        print("%-5s %-16s %8d %8.2f %9.3f %+9.3f %10.5f" % (
            aid, "full float16", f16["points"], f16["mb"], s["psnr_mean"], f16["d_psnr"],
            s["floater_frac_max"]))
        for tau in taus:
            keep = splat["opac"] >= tau
            if keep.sum() < 1000:
                continue
            pruned = {k: v[keep] for k, v in splat.items()}
            s = score(run_dir, aid, pruned)
            name = "opacity>=%.2f" % tau
            rows[name] = {"points": int(keep.sum()), "mb": round(size_of(pruned), 2),
                          **s, "d_psnr": round(s["psnr_mean"] - base["psnr_mean"], 3)}
            print("%-5s %-16s %8d %8.2f %9.3f %+9.3f %10.5f" % (
                aid, name, int(keep.sum()), rows[name]["mb"], s["psnr_mean"],
                rows[name]["d_psnr"], s["floater_frac_max"]), flush=True)
            # the same prune, stored at half precision
            n16 = name + "+f16"
            cast = {k: v.astype(np.float16).astype(np.float32) for k, v in pruned.items()}
            s16 = score(run_dir, aid, cast)
            rows[n16] = {"points": int(keep.sum()),
                         "mb": round(size_of(pruned, np.float16), 2), **s16,
                         "d_psnr": round(s16["psnr_mean"] - base["psnr_mean"], 3)}
            print("%-5s %-16s %8d %8.2f %9.3f %+9.3f %10.5f" % (
                aid, n16, int(keep.sum()), rows[n16]["mb"], s16["psnr_mean"],
                rows[n16]["d_psnr"], s16["floater_frac_max"]), flush=True)
        out["assets"][aid] = rows
        print(flush=True)
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote %s" % args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
