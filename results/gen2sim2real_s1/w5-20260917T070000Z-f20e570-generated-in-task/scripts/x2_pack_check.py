#!/usr/bin/env python
"""check/09_generated_in_task: what the policy saw in each of the four arms
(first main + wrist frame of episode 0 and a mid-episode frame), a 4-arm
contact sheet, one strip video per arm from the saved frames of episode 0,
and meta.json with the analysis.  rlinf-train env (imageio, PIL, numpy)."""
import json
from pathlib import Path

import imageio
import numpy as np
from PIL import Image, ImageDraw

RUN = Path("/root/x2/run")
OUT = Path("/root/check_out/09_generated_in_task"); OUT.mkdir(parents=True, exist_ok=True)
ARMS = [("native", "native: LIBERO can, rasterised"), ("native_gen", "native_gen: G01 geometry, rasterised"),
        ("gsplat_a08", "gsplat_a08: LIBERO can, A08 splat"), ("gsplat_g01", "gsplat_g01: G01 geometry, G01 splat")]


def label(img, text):
    im = Image.fromarray(img).resize((512, 512), Image.NEAREST); d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 8 + 6 * len(text), 14], fill=(0, 0, 0)); d.text((4, 1), text, fill=(255, 255, 255)); return np.asarray(im)


def frames(arm, cam, ep_steps=352, every=48):
    d = RUN / f"{arm}_frames"
    per_ep = (ep_steps + every - 1) // every
    files = sorted(d.glob(f"{cam}_*.png"))
    return files, per_ep


sheet_rows = []
meta = {}
for arm, title in ARMS:
    mf, per_ep = frames(arm, "main"); wf, _ = frames(arm, "wrist")
    if not mf:
        print("skip", arm); continue
    ep0_main = [np.asarray(Image.open(p).convert("RGB")) for p in mf[:per_ep]]
    ep0_wrist = [np.asarray(Image.open(p).convert("RGB")) for p in wf[:per_ep]]
    strip = [np.concatenate([label(m, title), label(w, "wrist")], axis=1) for m, w in zip(ep0_main, ep0_wrist)]
    imageio.mimwrite(OUT / f"{arm}_ep0_strip.mp4", strip, fps=2, quality=8)
    sheet_rows.append(np.concatenate([label(ep0_main[0], title), label(ep0_main[min(3, len(ep0_main) - 1)], "step 144"), label(ep0_wrist[min(3, len(ep0_wrist) - 1)], "wrist step 144")], axis=1))
    Image.fromarray(ep0_main[0]).save(OUT / f"{arm}_main_step0.png")
    res = json.loads((RUN / f"{arm}.json").read_text()) if (RUN / f"{arm}.json").exists() else None
    meta[arm] = {"title": title, "cpu": res["cpu_judge_successes"] if res else None, "warp": res["warp_judge_successes"] if res else None,
                 "episodes": res["episodes"] if res else None, "timing_s": res["timing_s"] if res else None, "swap": res.get("swap_object") if res else None}
Image.fromarray(np.concatenate(sheet_rows, axis=0)).save(OUT / "four_arms_sheet.png")
an = RUN / "x2_analysis.json"
if an.exists():
    meta["analysis"] = json.loads(an.read_text())
(OUT / "meta.json").write_text(json.dumps(meta, indent=1))
print("packed", sorted(p.name for p in OUT.iterdir()))
