#!/usr/bin/env python
"""x1: VGGT pose recovery on (a) the MotionPro frames and (b) the MuJoCo
renders at the same target poses -- the "is VGGT robust to generated video"
item of the plan, measured against the archived poses.

VGGT's extrinsics are OpenCV camera-from-world with the first frame as the
world frame -- the same convention as the archived w2c_rel_cam0_opencv (up to
scale).  Reported per frame: rotation error (deg), and after a single global
scale fit, translation error (mm) and recovered orbit angle.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

GEN = Path("/root/x1_video/gen")
RUN = Path("/root/w5_appearance/run")


def rot_err_deg(Ra, Rb):
    c = (np.trace(Ra @ Rb.T) - 1) / 2
    return math.degrees(math.acos(float(np.clip(c, -1, 1))))


def evaluate(extr, gt_w2c, d_true):
    """extr, gt_w2c: [F,3,4] w2c relative to frame 0 (gt metric)."""
    # re-anchor the estimate on its own frame 0 (VGGT's is ~identity already)
    P0 = np.eye(4); P0[:3] = extr[0]
    rel = []
    for i in range(len(extr)):
        P = np.eye(4); P[:3] = extr[i]
        rel.append((P @ np.linalg.inv(P0))[:3])
    rel = np.array(rel)
    rot = [rot_err_deg(rel[i, :3, :3], gt_w2c[i, :3, :3]) for i in range(len(rel))]
    # camera centres c = -R^T t; one global scale by least squares on centres
    c_est = np.array([-rel[i, :3, :3].T @ rel[i, :3, 3] for i in range(len(rel))])
    c_gt = np.array([-gt_w2c[i, :3, :3].T @ gt_w2c[i, :3, 3] for i in range(len(rel))])
    s = float((c_est * c_gt).sum() / max((c_est * c_est).sum(), 1e-12))
    t_err = np.linalg.norm(s * c_est - c_gt, axis=1) * 1000.0
    ang_est = [rot_err_deg(rel[i, :3, :3], np.eye(3)) for i in range(len(rel))]
    ang_gt = [rot_err_deg(gt_w2c[i, :3, :3], np.eye(3)) for i in range(len(rel))]
    return {"rot_err_deg": rot, "rot_err_deg_mean": float(np.mean(rot)), "rot_err_deg_max": float(np.max(rot)),
            "scale_fit": s, "centre_err_mm": t_err.tolist(), "centre_err_mm_mean": float(t_err.mean()),
            "centre_err_mm_max": float(t_err.max()), "orbit_angle_est_deg": ang_est, "orbit_angle_gt_deg": ang_gt,
            "baseline_mm_gt_last": float(np.linalg.norm(c_gt[-1]) * 1000)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    from vggt.models.vggt import VGGT
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    meta = json.loads((GEN / args.tag / "poses.json").read_text())
    gt_w2c = np.array([f["w2c_rel_cam0_opencv"] for f in meta["frames"]], np.float64)
    gt_w2c[:, :3, 3] *= meta["translation_scale_to_metric"]
    dev = "cuda"
    model = VGGT.from_pretrained("facebook/VGGT-1B").to(dev).eval()
    sets = {"gen": sorted((GEN / args.tag / "frames").glob("f*.png")),
            "gt_render": sorted((RUN / "conditioning" / "G01" / f"gt_x1{args.tag}" / "rgb").glob("cam*.png"))}
    res = {"tag": args.tag, "n_frames": len(gt_w2c)}
    for name, paths in sets.items():
        if len(paths) != len(gt_w2c):
            print("skip", name, len(paths)); continue
        images = load_and_preprocess_images([str(p) for p in paths]).to(dev)
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.bfloat16):
            pred = model(images[None])
        extr, intr = pose_encoding_to_extri_intri(pred["pose_enc"], images.shape[-2:])
        extr = extr[0].float().cpu().numpy()
        r = evaluate(extr, gt_w2c, meta["d_true_m"])
        r["peak_vram_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        r["input_hw"] = list(images.shape[-2:])
        res[name] = r
        print("%-10s rot err mean %.2f max %.2f deg | centre err mean %.1f max %.1f mm (scale %.3f) | orbit angle est %s vs gt %s" % (
            name, r["rot_err_deg_mean"], r["rot_err_deg_max"], r["centre_err_mm_mean"], r["centre_err_mm_max"], r["scale_fit"],
            [round(a, 1) for a in r["orbit_angle_est_deg"][::5]], [round(a, 1) for a in r["orbit_angle_gt_deg"][::5]]), flush=True)
    out = Path(args.out or (GEN / args.tag / "vggt.json"))
    out.write_text(json.dumps(res, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
