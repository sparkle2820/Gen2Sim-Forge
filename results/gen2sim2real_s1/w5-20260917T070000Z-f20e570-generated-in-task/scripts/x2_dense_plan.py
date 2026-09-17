import sys, os
"""S3 step 1: a dense training camera set, per 流程手册 4.1 ("绕物体程序化生成
200-500 个视角").

Controlled against the existing 72-view result: dev and test stay exactly as
frozen, so the evaluation is unchanged and the only variable is how many
training views the fit sees.  The dense set also closes the three gaps measured
earlier on the frozen plan:

  * count      72 -> 300, inside the手册's 200-500 band;
  * elevation  train was 35-85 deg, entirely above the equator, so test's
                polar 95 deg was extrapolation; now 25-105 deg;
  * radius     train was a single shell at 2.4x diag; now 0.8-1.25x of it.

Same look_at_c2w, same conventions, same intrinsics as the frozen plan -- this
densifies that rig, it does not replace it with another one.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline")
sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline/appearance")
import _modpath  # noqa: F401
_modpath.setup()
import stage1a_camera_plan as plan  # noqa: E402

RUN = Path(os.environ.get("S3_RUN", "/root/w5_appearance/run"))
N = 300


def build(asset):
    prov = json.loads((RUN / "canonical_asset" / asset / "provenance.json").read_text())
    bmin = np.array(prov["bbox_min_m"], float)
    bmax = np.array(prov["bbox_max_m"], float)
    centre = 0.5 * (bmin + bmax)
    diag = float(np.linalg.norm(bmax - bmin))
    base_r = plan.DIST_FACTOR * diag

    cams = []
    # Fibonacci-style spiral over the polar band, with the azimuth advanced by
    # the golden angle so no two views share a meridian, and the radius walked
    # across the shell so scale is covered too.
    golden = math.pi * (3.0 - math.sqrt(5.0))
    for i in range(N):
        t = (i + 0.5) / N
        polar = 25.0 + 80.0 * t                     # 25 -> 105 deg
        az = math.degrees((i * golden) % (2 * math.pi))
        radius = base_r * (0.8 + 0.45 * ((i * 7) % N) / N)
        pr, azr = math.radians(polar), math.radians(az)
        eye = centre + radius * np.array(
            [math.sin(pr) * math.cos(azr), math.sin(pr) * math.sin(azr), math.cos(pr)])
        c2w = plan.look_at_c2w(eye, centre)
        cams.append({
            "camera_index": 1000 + i,               # disjoint from the frozen ids
            "split": "traindense", "tag": "dense_polar%.1f_az%.1f" % (polar, az),
            "width": plan.WIDTH, "height": plan.HEIGHT,
            "vertical_fov_degrees": plan.FOVY_DEG,
            "near_m": plan.NEAR_M, "far_m": plan.FAR_M,
            "camera_convention": plan.CONVENTION,
            "raster_convention": "top_left_hwc_uint8",
            "T_world_camera": [[float(v) for v in row] for row in c2w],
            "orbit_radius_m": float(radius),
            "focal_px": float(0.5 * plan.HEIGHT / math.tan(math.radians(plan.FOVY_DEG) * 0.5)),
        })
    out = RUN / ("camera_traindense_%s.json" % asset)
    out.write_text(json.dumps({
        "schema": "stage1a_camera_plan_v1", "convention": plan.CONVENTION,
        "split": "traindense", "count": N,
        "note": "dense S3 training set; dev/test unchanged so the fit is the only variable",
        "polar_range_deg": [25.0, 105.0],
        "radius_range_m": [base_r * 0.8, base_r * 1.25],
        "cameras": cams,
    }, indent=2), encoding="utf-8")
    pol = [float(c["tag"].split("polar")[1].split("_")[0]) for c in cams]
    rad = [c["orbit_radius_m"] for c in cams]
    print("%s: %d views  polar %.1f-%.1f  radius %.4f-%.4f m  -> %s" % (
        asset, N, min(pol), max(pol), min(rad), max(rad), out.name))


for a in (sys.argv[1],):
    build(a)
