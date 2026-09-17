#!/usr/bin/env python
"""Pack the x1 video-orbit results for the acceptance folder (check/08_video_orbit):
per tag a side-by-side video (MotionPro frame | MuJoCo render at the same
target pose | abs difference), a 4-frame contact sheet, the gsplat test-view
previews, and a meta.json with the numbers.  Runs in the rlinf-train env
(imageio, PIL, numpy only)."""
import json
import sys
from pathlib import Path

import imageio
import numpy as np
from PIL import Image, ImageDraw

RUN = Path("/root/w5_appearance/run")
GEN = Path("/root/x1_video/gen")
OUT = Path("/root/check_out/08_video_orbit"); OUT.mkdir(parents=True, exist_ok=True)
TAGS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["g90", "z90"]


def label(img, text):
    im = Image.fromarray(img.astype(np.uint8)); d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 8 + 7 * len(text), 16], fill=(0, 0, 0)); d.text((4, 2), text, fill=(255, 255, 255))
    return np.asarray(im)


meta = {}
for tag in TAGS:
    d = GEN / tag
    if not (d / "frames").exists():
        print("skip", tag); continue
    poses = json.loads((d / "poses.json").read_text())
    gt_dir = RUN / "conditioning" / "G01" / f"gt_x1{tag}" / "rgb"
    frames, sheet = [], []
    r0 = np.asarray(Image.open(gt_dir / "cam1000.png").convert("RGB")).astype(np.float32)
    psnr_target, psnr_input = [], []   # gen_i vs render at its target pose / vs the input frame

    def psnr(a, b):
        mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
        return 99.0 if mse == 0 else float(10 * np.log10(255 ** 2 / mse))
    for i in range(16):
        g = np.asarray(Image.open(d / "frames" / f"f{i:02d}.png").convert("RGB"))
        r = np.asarray(Image.open(gt_dir / f"cam{1000 + i:03d}.png").convert("RGB"))
        psnr_target.append(psnr(g, r)); psnr_input.append(psnr(g, r0))
        diff = np.abs(g.astype(np.int16) - r.astype(np.int16)).astype(np.uint8)
        th = poses["frames"][i]["theta_deg"]
        row = np.concatenate([label(g, f"MotionPro {tag} f{i:02d} {th:.0f} deg"), label(r, "MuJoCo render, same target pose"), label(diff, "|diff|")], axis=1)
        frames.append(row)
        if i in (0, 5, 10, 15):
            sheet.append(row)
    imageio.mimwrite(OUT / f"orbit_{tag}_gen_vs_render.mp4", frames, fps=4, quality=8)
    Image.fromarray(np.concatenate(sheet, axis=0)).save(OUT / f"orbit_{tag}_sheet.png")
    # the raw generated clip, as the model produced it
    imageio.mimwrite(OUT / f"orbit_{tag}_raw.mp4", [np.asarray(Image.open(d / "frames" / f"f{i:02d}.png").convert("RGB")) for i in range(16)], fps=8, quality=8)
    vg = json.loads((d / "vggt.json").read_text()) if (d / "vggt.json").exists() else None
    print("%s: PSNR gen_i vs render@target %s | vs input frame %s" % (tag, [round(v, 1) for v in psnr_target[::5]], [round(v, 1) for v in psnr_input[::5]]))
    meta[tag] = {"depth_source": poses["depth_source"], "orbit": poses.get("orbit"), "deg": poses["deg"],
                 "psnr_gen_vs_render_at_target_pose": psnr_target, "psnr_gen_vs_input_frame": psnr_input,
                 "gen_s": poses.get("gen_s"), "peak_vram_gib": poses.get("peak_vram_gib"),
                 "mask_fraction_per_frame": poses.get("mask_fraction_per_frame"),
                 "zoe": {k: v for k, v in poses.items() if k.startswith("zoe")},
                 "vggt": {k: {kk: vv for kk, vv in v.items() if not isinstance(vv, list)} for k, v in vg.items() if isinstance(v, dict)} if vg else None}
Image.open(GEN / TAGS[0] / "input_crop.png").save(OUT / "input_cam027_crop.png")
fit = Path("/root/x1_video/x1_fit_G01.json")
if fit.exists():
    meta["fit"] = json.loads(fit.read_text())
    for p in Path("/root/x1_video/fit_previews").glob("*.png"):
        Image.open(p).save(OUT / f"gs_testviews_{p.name}")
(OUT / "meta.json").write_text(json.dumps(meta, indent=1))
print("packed", sorted(p.name for p in OUT.iterdir()))
