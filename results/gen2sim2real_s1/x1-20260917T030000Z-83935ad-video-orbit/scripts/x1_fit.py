#!/usr/bin/env python
"""x1: the controlled S3 fit (identical init/optimiser/test split to
w5_s3_fit.fit) on video-orbit training sets.

Rows per --tag:
  gt16@<tag>   16 MuJoCo renders at the archived target poses   (condition gt_x1<tag>)
  gen16@<tag>  16 MotionPro frames at the same poses            (condition x1<tag>)
plus a live frozen-72 @2k control, so the reference is re-fitted in the same
process instead of copied from the record.  All rows 2000 iters (the
frozen-72 budget); the dense-300 rows of the record are quoted for context.
Run from /root/a07_testrepo/pipeline/appearance in the `appearance` env.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from skimage.metrics import structural_similarity

for _cand in ("/root", "/root/a07_testrepo", "/root/a07_testrepo/pipeline", "/root/a07_testrepo/pipeline/appearance",
              "/root/ConvexWarp-MJ", "/root/ConvexWarp-MJ/pipeline/appearance"):
    if (Path(_cand) / "_modpath.py").exists():
        sys.path.insert(0, _cand); break
else:
    raise SystemExit("cannot find _modpath.py")
import _modpath  # noqa: F401,E402
import os  # noqa: E402
sys.path.insert(0, os.getcwd())  # run from pipeline/appearance, like w5_s3_fit.py
import stage1a_gs_r0 as gs  # noqa: E402

RUN = Path("/root/w5_appearance/run")
DEV = gs.DEVICE
ASSET = "G01"
gs.ensure_gsplat_cuda()


def floater_fraction(render, gt_mask):
    """Verbatim from w5_s3_fit.py: share of lit pixels that fall outside the mask."""
    lit = render.max(axis=2) > 0.02
    return float((lit & ~gt_mask).sum()) / max(float(lit.sum()), 1.0)


def fit(train_cams, train_imgs, iters, tag):
    torch.manual_seed(0)
    pts, colors = gs.init_points_from_depth(RUN, ASSET, 150000)
    n = pts.shape[0]
    diag = 0.2
    params = [
        pts.clone().requires_grad_(True),
        torch.tensor([1.0, 0.0, 0.0, 0.0], device=DEV).repeat(n, 1).requires_grad_(True),
        torch.log(torch.full((n, 3), diag / (n ** 0.5) * 2.0, device=DEV)).requires_grad_(True),
        torch.logit(torch.full((n,), 0.7, device=DEV)).requires_grad_(True),
        colors.clone().requires_grad_(True),
    ]
    opt = torch.optim.Adam([
        {"params": params[0], "lr": 1.6e-4 * diag}, {"params": params[1], "lr": 1e-3},
        {"params": params[2], "lr": 5e-3}, {"params": params[3], "lr": 5e-2},
        {"params": params[4], "lr": 2.5e-3},
    ])
    gt = [torch.tensor(i, device=DEV) for i in train_imgs]
    t0 = time.time()
    for it in range(iters):
        k = it % len(gt)
        loss = torch.nn.functional.l1_loss(gs.render_gsplat(params, [train_cams[k]])[0], gt[k])
        loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
    train_s = time.time() - t0
    _, test_cams = gs.load_camera_inputs(RUN, ASSET, "test")
    test_imgs, test_masks = gs.load_images(RUN, ASSET, "test", "orig")
    with torch.no_grad():
        rends = gs.render_gsplat(params, test_cams)
    ps, ss, fl = [], [], []
    for r, g, m in zip(rends, test_imgs, test_masks):
        rn = r.cpu().numpy()
        ps.append(gs.psnr(rn, g)); ss.append(structural_similarity(g, rn, channel_axis=2, data_range=1.0)); fl.append(floater_fraction(rn, m))
    # per-test-view PSNR keyed by azimuth distance from the orbit is what
    # tells "covered vs uncovered" apart; keep the vector.
    return {"tag": tag, "train_views": len(train_imgs), "iters": iters, "train_s": round(train_s, 1),
            "psnr_mean": float(np.mean(ps)), "psnr_min": float(np.min(ps)), "psnr_per_view": [float(v) for v in ps],
            "ssim_mean": float(np.mean(ss)), "ssim_min": float(np.min(ss)),
            "floater_frac_mean": float(np.mean(fl)), "floater_frac_max": float(np.max(fl))}, params, test_cams


def save_preview(params, test_cams, path, idx=(0, 8, 16, 24)):
    with torch.no_grad():
        r = gs.render_gsplat(params, [test_cams[i] for i in idx]).cpu().numpy()
    Image.fromarray((np.concatenate(list(r), axis=1) * 255).astype(np.uint8)).save(path)


HDR = "  %-18s %6s %6s %8s %9s %8s %9s %10s" % ("set", "views", "iters", "train s", "PSNR mean", "PSNR min", "SSIM mean", "float max")
ROW = "  %-18s %6d %6d %8.1f %9.3f %8.3f %9.4f %10.5f"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", required=True, help="comma list of x1 tags")
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--out", default="/root/x1_video/x1_fit_G01.json")
    ap.add_argument("--skip-gen", action="store_true")
    args = ap.parse_args()
    out_dir = Path(args.out).parent / "fit_previews"; out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    _, sparse_cams = gs.load_camera_inputs(RUN, ASSET, "train")
    sparse_imgs, _ = gs.load_images(RUN, ASSET, "train", "orig")
    r, p, tc = fit(sparse_cams, sparse_imgs, args.iters, "frozen72 (live)")
    rows.append(r); save_preview(p, tc, out_dir / "frozen72.png")
    for tag in args.tags.split(","):
        split = f"x1{tag}"
        _, cams = gs.load_camera_inputs(RUN, ASSET, split)
        conds = [("gt16@" + tag, f"gt_{split}")] + ([] if args.skip_gen else [("gen16@" + tag, split)])
        for name, cond in conds:
            if not (RUN / "conditioning" / ASSET / cond / "rgb").exists():
                print("  (skip %s: no %s)" % (name, cond), flush=True); continue
            imgs, _ = gs.load_images(RUN, ASSET, split, cond)
            r, p, tc = fit(cams, imgs, args.iters, name)
            rows.append(r); save_preview(p, tc, out_dir / f"{name.replace('@', '_')}.png")
    ref = json.loads(Path("/root/w5_appearance/s3_compare_G01.json").read_text())[ASSET]
    print("=== %s (test: frozen 32 views) ===" % ASSET, flush=True); print(HDR, flush=True)
    for r in rows:
        print(ROW % (r["tag"], r["train_views"], r["iters"], r["train_s"], r["psnr_mean"], r["psnr_min"], r["ssim_mean"], r["floater_frac_max"]), flush=True)
    for r in ref:
        print(ROW % ("[rec] " + r["tag"], r["train_views"], r["iters"], r["train_s"], r["psnr_mean"], r["psnr_min"], r["ssim_mean"], r["floater_frac_max"]), flush=True)
    Path(args.out).write_text(json.dumps({"rows": rows, "record_reference": ref}, indent=1))
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
