"""F06: freeze an ACCEPTANCE view set, disjoint from the one that set the thresholds.

The geometry gate's thresholds were fixed at the midpoint between `P_dense` and
`N_shift_2mm` scored on the frozen 32-view test split, and then the same 32
views were used to declare the positive passing and the negatives caught.  That
shows the calibration data can be separated; it does not measure what the gate
does on views it has never seen, which is the only number an acceptance gate is
for.  The audit records this as F06.

Two things are made independent here, not one:

  VIEWS         a new set on a different sampling than the frozen split --
                different polar band, different radii, different azimuth phase,
                and indices from 2000 so they cannot collide.
  PERTURBATIONS calibration displaced along (1,1,1)/sqrt(3) and rotated about z.
                Acceptance uses the individual axes and rotations about x and y,
                so a threshold that happens to suit one direction is not being
                re-tested on that direction.

Reported: false rejects (a good rendering face failing on unseen views) and
false accepts (a 2 mm offset passing on unseen views).  Thresholds are NOT
re-fitted here -- they stay exactly as frozen.
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline")
sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline/appearance")
import _modpath  # noqa: F401
_modpath.setup()
import mujoco  # noqa: E402
import stage1a_camera_plan as plan  # noqa: E402
import stage1a_conditioning as cond  # noqa: E402

RUN = Path("/root/stage1a_run")
OUT = Path("/root/f06_acceptance")
OUT.mkdir(exist_ok=True)
N_ACCEPT = 24
ASSETS = ("A01", "A04", "A07")


def plan_acceptance(asset):
    prov = json.loads((RUN / "canonical_asset" / asset / "provenance.json").read_text())
    bmin = np.array(prov["bbox_min_m"], float)
    bmax = np.array(prov["bbox_max_m"], float)
    centre = 0.5 * (bmin + bmax)
    diag = float(np.linalg.norm(bmax - bmin))
    base_r = plan.DIST_FACTOR * diag

    cams = []
    for i in range(N_ACCEPT):
        t = (i + 0.5) / N_ACCEPT
        # a different polar band than the frozen split (35-85) and the dense set
        # (25-105): deliberately including steeper views than either
        polar = 15.0 + 100.0 * t
        # azimuth on a different phase and a different increment, so no view
        # lands on a calibration meridian
        az = (37.0 + i * 152.5) % 360.0
        # two shells, both outside the single shell the frozen split uses
        radius = base_r * (0.70 if i % 2 == 0 else 1.35)
        pr, azr = math.radians(polar), math.radians(az)
        eye = centre + radius * np.array(
            [math.sin(pr) * math.cos(azr), math.sin(pr) * math.sin(azr), math.cos(pr)])
        c2w = plan.look_at_c2w(eye, centre)
        cams.append({
            "camera_index": 2000 + i,
            "split": "acceptance",
            "tag": "accept_polar%.1f_az%.1f_r%.2f" % (polar, az, radius / base_r),
            "width": plan.WIDTH, "height": plan.HEIGHT,
            "vertical_fov_degrees": plan.FOVY_DEG,
            "near_m": plan.NEAR_M, "far_m": plan.FAR_M,
            "camera_convention": plan.CONVENTION,
            "raster_convention": "top_left_hwc_uint8",
            "T_world_camera": [[float(v) for v in row] for row in c2w],
            "orbit_radius_m": float(radius),
            "focal_px": float(0.5 * plan.HEIGHT
                              / math.tan(math.radians(plan.FOVY_DEG) * 0.5)),
        })
    path = RUN / ("camera_acceptance_%s.json" % asset)
    path.write_text(json.dumps({
        "schema": "stage1a_camera_plan_v1", "convention": plan.CONVENTION,
        "split": "acceptance", "count": len(cams),
        "note": ("frozen as the F06 acceptance set: never used to fit a "
                 "threshold; polar 15-115 deg, two shells at 0.70x and 1.35x "
                 "the base radius, azimuth phase 37 deg step 152.5 deg"),
        "cameras": cams}, indent=2))
    return path, cams, centre


def render_gt(asset, cams, centre, conv):
    report = json.loads((RUN / "import_report.json").read_text())
    info = {r["asset_id"]: r for r in report["assets"]}[asset]
    prov = json.loads((RUN / "canonical_asset" / asset / "provenance.json").read_text())
    mjcf = Path(info["mjcf_used"].replace("/home/sparkle1128/", "/root/"))
    if not mjcf.exists():
        raise FileNotFoundError(mjcf)
    out = RUN / "conditioning_acceptance" / asset / "orig"
    out.mkdir(parents=True, exist_ok=True)
    xml_path = out / "model.xml"
    cond.make_condition_xml(mjcf, "orig", cams, xml_path,
                            base_body_name=prov.get("base_body_name"))
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    mask_ids = [g for g in range(model.ngeom)
                if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]
    t0 = time.time()
    cond.render_condition(xml_path, cams, out, mask_ids, conv, centre)
    return out, time.time() - t0


conv = cond.measure_mujoco_depth_convention()
print("depth convention:", conv, flush=True)
summary = {}
for asset in ASSETS:
    path, cams, centre = plan_acceptance(asset)
    out, secs = render_gt(asset, cams, centre, conv)
    n_rgb = len(list((out / "rgb").glob("*.png")))
    n_mask = len(list((out / "mask").glob("*.png")))
    n_depth = len(list((out / "depth").glob("cam*.npy")))
    summary[asset] = {"plan": str(path), "dir": str(out), "views": len(cams),
                      "rgb": n_rgb, "mask": n_mask, "depth": n_depth,
                      "seconds": round(secs, 1)}
    print("%s: %d acceptance views rendered in %.1f s (rgb %d / mask %d / depth %d)"
          % (asset, len(cams), secs, n_rgb, n_mask, n_depth), flush=True)

(OUT / "acceptance_plan.json").write_text(json.dumps(summary, indent=2))
print("wrote %s" % (OUT / "acceptance_plan.json"))
