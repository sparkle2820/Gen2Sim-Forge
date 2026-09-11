"""Task 3: is MJWarp actually an accelerator for the appearance conditioning,
and are its pixels usable against the CPU-calibrated gates?

Two questions, both measured on our own asset (A07's frozen orig condition XML,
which already carries the 116 cameras):
  1. throughput -- CPU MuJoCo EGL, one camera at a time, vs MJWarp with all
     cameras active in a single render() pass;
  2. agreement -- masked MAE between the two, against this line's gates
     (A01 3.058, A04 13.553, A07 18.9).

`mjwarp_gl_clamp` documents a residual 0.852-0.857 MJWarp/MuJoCo ratio on LIBERO
even after its clamp-order fix; this checks what that becomes here.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline")
sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline/env")
import _modpath  # noqa: F401
_modpath.setup()

import mujoco  # noqa: E402
import mujoco_warp as mjw  # noqa: E402
import warp as wp  # noqa: E402

RUN = Path("/root/stage1a_run")
XML = RUN / "conditioning" / "A07" / "orig" / "model.xml"
W = H = 512

m = mujoco.MjModel.from_xml_path(str(XML))
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)
ncam = m.ncam
print("model: ncam=%d ngeom=%d nbody=%d" % (ncam, m.ngeom, m.nbody))

# ---------- CPU MuJoCo (the path Stage1 A uses) ----------------------------
r = mujoco.Renderer(m, height=H, width=W)
cpu = []
r.update_scene(d, camera=0); r.render()          # warm-up
t0 = time.perf_counter()
for c in range(ncam):
    r.update_scene(d, camera=c)
    cpu.append(r.render().copy())
cpu_s = time.perf_counter() - t0
print("\nCPU MuJoCo EGL : %d cameras in %.2f s  (%.1f ms/camera, %.1f cam/s)" % (
    ncam, cpu_s, cpu_s / ncam * 1e3, ncam / cpu_s))

# ---------- MJWarp, all cameras active in one pass -------------------------
mw = mjw.put_model(m)
dw = mjw.put_data(m, d, nworld=1, nconmax=512, njmax=512)
rc = mjw.create_render_context(
    m, nworld=1, cam_res=(W, H), render_rgb=True, render_depth=False,
    use_shadows=False, enabled_geom_groups=[0, 1, 2],
    cam_active=[True] * ncam,
)
out = wp.zeros((1, H, W), dtype=wp.vec3, device=dw.qpos.device)

mjw.refit_bvh(mw, dw, rc); mjw.render(mw, dw, rc); wp.synchronize()   # warm-up
t0 = time.perf_counter()
mjw.refit_bvh(mw, dw, rc)
mjw.render(mw, dw, rc)
wp.synchronize()
warp_render_s = time.perf_counter() - t0
warp_imgs = []
t1 = time.perf_counter()
for c in range(ncam):
    mjw.get_rgb(rc, c, out)
    warp_imgs.append((np.clip(out.numpy()[0], 0, 1) * 255).astype(np.uint8))
readback_s = time.perf_counter() - t1
print("MJWarp         : %d cameras in ONE render() = %.3f s render + %.2f s readback"
      % (ncam, warp_render_s, readback_s))
print("                 total %.2f s  (%.1f ms/camera, %.1f cam/s)" % (
    warp_render_s + readback_s, (warp_render_s + readback_s) / ncam * 1e3,
    ncam / (warp_render_s + readback_s)))
print("                 speed-up vs CPU: %.2fx (render only %.1fx)" % (
    cpu_s / (warp_render_s + readback_s), cpu_s / warp_render_s))

# ---------- agreement -------------------------------------------------------
maes, ratios = [], []
for c in range(ncam):
    a = cpu[c].astype(np.float64)
    b = warp_imgs[c].astype(np.float64)
    msk = np.asarray(Image.open(RUN / "conditioning" / "A07" / "orig" / "mask" /
                                ("cam%03d.png" % c)).convert("L")) > 127
    if not msk.any():
        continue
    maes.append(np.abs(a[msk] - b[msk]).mean())
    if a[msk].mean() > 1:
        ratios.append(b[msk].mean() / a[msk].mean())
print("\nagreement over %d cameras (masked):" % len(maes))
print("  MAE mean %.2f   max %.2f   /255" % (np.mean(maes), np.max(maes)))
print("  MJWarp/CPU brightness ratio: mean %.3f  min %.3f  max %.3f" % (
    np.mean(ratios), np.min(ratios), np.max(ratios)))
print("\n  this line's MAE gates:  A01 3.058   A04 13.553   A07 18.9")
Image.fromarray(np.concatenate([cpu[6], warp_imgs[6]], axis=1)).save(
    "/root/warp_vs_cpu_cam006.png")
print("  wrote /root/warp_vs_cpu_cam006.png (left CPU, right MJWarp)")
