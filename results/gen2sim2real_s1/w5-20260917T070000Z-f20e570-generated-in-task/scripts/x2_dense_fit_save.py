#!/usr/bin/env python
"""W5 step 4: the dense-300 gsplat fit that becomes the package's appearance
artifact.  Same controlled fit as w5_s3_fit.fit (init/optimiser), 8333 iters
(the "@8k-match" row), then the parameters are saved in the layout
build_asset_packages.py consumes (means/quats/scales/opac/rgb) and scored on
the frozen test split so the record has the number for THIS artifact.
Run from pipeline/appearance in the `appearance` env:
  python x2_dense_fit_save.py --asset G01 --run /root/w5_appearance/run --out /root/x2/gs_dense_G01.npz
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from skimage.metrics import structural_similarity

for _cand in ("/root/a07_testrepo/pipeline", "/root/ConvexWarp-MJ/pipeline"):
    if (Path(_cand) / "_modpath.py").exists():
        sys.path.insert(0, _cand); break
import _modpath  # noqa: F401,E402
sys.path.insert(0, os.getcwd())
import stage1a_gs_r0 as gs  # noqa: E402

DEV = gs.DEVICE
gs.ensure_gsplat_cuda()


def floater_fraction(render, gt_mask):
    lit = render.max(axis=2) > 0.02
    return float((lit & ~gt_mask).sum()) / max(float(lit.sum()), 1.0)


def load_dense_images(run, asset):
    payload = json.loads((run / ("camera_traindense_%s.json" % asset)).read_text())
    d = run / "conditioning_dense" / asset / "orig"
    imgs, masks = [], []
    for cam in payload["cameras"]:
        name = "cam%03d" % cam["camera_index"]
        img = np.asarray(Image.open(d / "rgb" / (name + ".png")), dtype=np.float32) / 255.0
        mask = np.asarray(Image.open(d / "mask" / (name + ".png"))) > 127
        imgs.append(img * mask[..., None]); masks.append(mask)
    return imgs, masks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asset", required=True); ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--iters", type=int, default=8333)
    args = ap.parse_args()
    run = Path(args.run); asset = args.asset
    torch.manual_seed(0)
    pts, colors = gs.init_points_from_depth(run, asset, 150000)
    n = pts.shape[0]; diag = 0.2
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
    _, cams = gs.load_camera_inputs(run, asset, "traindense")
    imgs, _ = load_dense_images(run, asset)
    gt = [torch.tensor(i, device=DEV) for i in imgs]
    t0 = time.time()
    for it in range(args.iters):
        k = it % len(gt)
        loss = torch.nn.functional.l1_loss(gs.render_gsplat(params, [cams[k]])[0], gt[k])
        loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
    train_s = time.time() - t0
    _, test_cams = gs.load_camera_inputs(run, asset, "test")
    test_imgs, test_masks = gs.load_images(run, asset, "test", "orig")
    with torch.no_grad():
        rends = gs.render_gsplat(params, test_cams)
    ps, ss, fl = [], [], []
    for r, g, m in zip(rends, test_imgs, test_masks):
        rn = r.cpu().numpy(); ps.append(gs.psnr(rn, g)); ss.append(structural_similarity(g, rn, channel_axis=2, data_range=1.0)); fl.append(floater_fraction(rn, m))
    means, quats, log_scales, op_logits, rgbs = [p.detach() for p in params]
    quats = quats / quats.norm(dim=1, keepdim=True)
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, means=means.cpu().numpy().astype(np.float32), quats=quats.cpu().numpy().astype(np.float32),
             scales=torch.exp(log_scales).cpu().numpy().astype(np.float32), opac=torch.sigmoid(op_logits).cpu().numpy().astype(np.float32),
             rgb=rgbs.clamp(0, 1).cpu().numpy().astype(np.float32))
    rep = {"asset": asset, "train_views": len(imgs), "iters": args.iters, "train_s": round(train_s, 1), "points": int(n),
           "psnr_mean": float(np.mean(ps)), "psnr_min": float(np.min(ps)), "ssim_mean": float(np.mean(ss)),
           "floater_frac_mean": float(np.mean(fl)), "floater_frac_max": float(np.max(fl)), "npz": str(out)}
    Path(str(out) + ".report.json").write_text(json.dumps(rep, indent=1))
    print("%s dense%d @%d: PSNR %.3f (min %.3f) SSIM %.4f floater max %.5f, %d pts, %.1f s -> %s" % (
        asset, len(imgs), args.iters, rep["psnr_mean"], rep["psnr_min"], rep["ssim_mean"], rep["floater_frac_max"], n, train_s, out), flush=True)


if __name__ == "__main__":
    main()
