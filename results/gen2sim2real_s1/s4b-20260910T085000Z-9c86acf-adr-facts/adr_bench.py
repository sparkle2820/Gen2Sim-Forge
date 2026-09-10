"""ADR 0003 open questions, part 1: held-out view quality and real VRAM/latency.

ADR 0003 accepts the gsplat backend's *implementation order and module
boundaries* only, and lists as unknown: "256x256, main+wrist, N={1,8,32} 的真实
VRAM/latency; held-out view 质量".  This measures both from the frozen A_GS
artifacts, reusing the module's own loader and rasterisation call rather than a
re-implementation.

main+wrist is modelled as two distinct camera poses per world, so N worlds is a
single batched rasterisation of 2N cameras -- the shape a vectorised env would
issue.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from skimage.metrics import structural_similarity

sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline")
sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline/appearance")
import _modpath  # noqa: F401
_modpath.setup()
import stage1a_gs_r0 as gs  # noqa: E402
from appearance_gsplat_artifact import load_gsplat_npz_v1  # noqa: E402

RUN = Path("/root/stage1a_run")
DEV = gs.DEVICE
ASSETS = ("A04", "A01", "A06")


def artifact_params(asset):
    rep = json.loads((RUN / "compile_outputs" / asset / "gs_r0_report.json").read_text())
    art = load_gsplat_npz_v1(RUN / "compile_outputs" / asset / "gs_r0.npz",
                             expected_sha256=rep["artifact_sha256"])
    p = [
        torch.tensor(art.means_splat_m, device=DEV),
        torch.tensor(art.quats_wxyz, device=DEV),
        torch.log(torch.tensor(art.scales_m, device=DEV)),
        torch.logit(torch.tensor(art.opacities, device=DEV)),
        torch.tensor(art.sh_coefficients[:, 0, :], device=DEV),
    ]
    return p, rep, len(art.means_splat_m)


print("=" * 74)
print("1. HELD-OUT VIEW QUALITY  (test split: unseen azimuths + close-ups,")
print("   frozen in Stage1 A and never trained on)")
print("=" * 74)
print("%-6s %6s %9s %9s %9s %8s" % ("asset", "views", "PSNR mean", "PSNR min", "SSIM mean", "SSIM min"))
held = {}
for a in ASSETS:
    params, rep, npts = artifact_params(a)
    specs, cams = gs.load_camera_inputs(RUN, a, "test")
    gts, _ = gs.load_images(RUN, a, "test", "proctruth" if a == "A06" else "orig")
    with torch.no_grad():
        rends = gs.render_gsplat(params, cams)
    ps, ss = [], []
    for r, g in zip(rends, gts):
        rn = r.cpu().numpy()
        ps.append(gs.psnr(rn, g))
        ss.append(structural_similarity(g, rn, channel_axis=2, data_range=1.0))
    held[a] = {"psnr_mean": float(np.mean(ps)), "psnr_min": float(np.min(ps)),
               "ssim_mean": float(np.mean(ss)), "ssim_min": float(np.min(ss)),
               "views": len(gts), "points": npts}
    print("%-6s %6d %9.3f %9.3f %9.4f %8.4f" % (
        a, len(gts), np.mean(ps), np.min(ps), np.mean(ss), np.min(ss)))

print()
print("=" * 74)
print("2. RENDER LATENCY / VRAM   (main+wrist = 2 cameras per world,")
print("   one batched rasterisation of 2N cameras)")
print("=" * 74)

bench = {}
for a in ("A04",):
    params, rep, npts = artifact_params(a)
    specs, cams = gs.load_camera_inputs(RUN, a, "test")
    print("asset %s   %d gaussians" % (a, npts))
    print("%-6s %5s %6s %9s %10s %11s %12s" % (
        "res", "N", "cams", "ms/call", "ms/camera", "cams/s", "peak VRAM MiB"))
    for res in (256, 512):
        for N in (1, 8, 32):
            sel = []
            for w in range(N):
                for k in (0, 1):                       # two distinct poses = main+wrist
                    ci = cams[(2 * w + k) % len(cams)]
                    sel.append(ci)
            # override resolution on a shallow copy of the camera inputs
            import copy
            sel = [copy.copy(c) for c in sel]
            for c in sel:
                sx, sy = res / c.width, res / c.height
                K = np.asarray(c.K, dtype=np.float64).copy()
                K[0, :] *= sx
                K[1, :] *= sy
                c.K = K
                c.width = res
                c.height = res
            torch.cuda.synchronize(); torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            with torch.no_grad():
                for _ in range(5):
                    gs.render_gsplat(params, sel)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                REP = 20
                for _ in range(REP):
                    gs.render_gsplat(params, sel)
                torch.cuda.synchronize()
                dt = (time.perf_counter() - t0) / REP
            peak = torch.cuda.max_memory_allocated() / 1024 / 1024
            print("%-6d %5d %6d %9.2f %10.3f %11.1f %12.1f" % (
                res, N, len(sel), dt * 1e3, dt * 1e3 / len(sel), len(sel) / dt, peak))
            bench["%d_N%d" % (res, N)] = {"ms_per_call": dt * 1e3, "cameras": len(sel),
                                          "cams_per_s": len(sel) / dt, "peak_vram_mib": peak}

Path("/root/adr_bench.json").write_text(json.dumps(
    {"held_out": held, "latency": bench,
     "gpu": torch.cuda.get_device_name(0), "gsplat": __import__("gsplat").__version__},
    indent=2))
print()
print("wrote /root/adr_bench.json")
