"""F06: score the frozen gate on views and perturbations it never saw.

Thresholds are NOT re-fitted.  They stay exactly as `gates_geometry.json`
froze them on the 32-view calibration split, and are applied here to 24 views
on a different sampling, with perturbations along axes calibration never used.

Two numbers come out, and they are the ones a gate is actually judged by:

  false rejects  a rendering face that passed calibration failing on unseen
                 views -- the gate is too tight, or the thresholds only fit the
                 calibration geometry;
  false accepts  a 2 mm offset passing on unseen views -- the gate promised to
                 reject that, and on data it did not choose the promise is
                 what counts.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline")
sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline/appearance")
import _modpath  # noqa: F401
_modpath.setup()
import stage1a_gs_r0 as gs  # noqa: E402
from appearance_geometry_gate import aggregate, evaluate_view, judge  # noqa: E402
from appearance_gsplat_adapter import (  # noqa: E402
    PROJECTION_MUJOCO_FOVY, camera_spec_to_gsplat)
from appearance_renderer import CameraSpec, FrameStamp  # noqa: E402
from gsplat_renderer import ensure_backend, place_gaussians  # noqa: E402

RUN = Path("/root/stage1a_run")
OUT = Path("/root/f06_acceptance")
GATES = json.loads(Path("/root/geom_gate/gates_geometry.json").read_text())
DIAG = {a["asset_id"]: a["bbox_diag_m"] for a in
        json.loads((RUN / "import_report.json").read_text())["assets"]}
DEV = "cuda"
ensure_backend()

# calibration displaced along (1,1,1)/sqrt(3) and rotated about z.  None of
# these repeat that.
SHIFT_MM = 2.0
AXES = {"+x": (1, 0, 0), "-x": (-1, 0, 0), "+y": (0, 1, 0),
        "-y": (0, -1, 0), "+z": (0, 0, 1), "-z": (0, 0, -1)}
ROTS = {"rot_x_2deg": (0, 2.0), "rot_y_2deg": (1, 2.0)}


def stamp():
    return FrameStamp(world_index=0, task_slot=0, state_id="canonical_rest",
                      episode_index=0, control_step=0, physics_substep=0,
                      sim_time_s=0.0, sample_phase="post_reset")


def acceptance_inputs(asset):
    payload = json.loads((RUN / ("camera_acceptance_%s.json" % asset)).read_text())
    d = RUN / "conditioning_acceptance" / asset / "orig"
    f = stamp()
    cams, masks, depths = [], [], []
    for cam in payload["cameras"]:
        name = "cam%03d" % cam["camera_index"]
        spec = CameraSpec(
            frame=f, camera_role="main", camera_name=name,
            width=cam["width"], height=cam["height"],
            vertical_fov_degrees=cam["vertical_fov_degrees"],
            near_m=cam["near_m"], far_m=cam["far_m"],
            T_world_camera=cam["T_world_camera"],
            camera_convention=cam["camera_convention"],
            raster_convention=cam["raster_convention"])
        cams.append(camera_spec_to_gsplat(spec, projection_source=PROJECTION_MUJOCO_FOVY))
        masks.append(np.asarray(Image.open(d / "mask" / (name + ".png"))) > 127)
        depths.append(np.load(d / "depth" / (name + ".npy")))
    return cams, masks, depths


def render(g, cams):
    from gsplat import rasterization
    t = lambda a: torch.tensor(np.ascontiguousarray(a), dtype=torch.float32,  # noqa: E731
                               device=DEV)
    viewmats = torch.stack([t(np.asarray(c.viewmat_world_to_camera)) for c in cams])
    Ks = torch.stack([t(np.asarray(c.K)) for c in cams])
    with torch.no_grad():
        out, alphas, _ = rasterization(
            t(g["means"]), t(g["quats"]), t(g["scales"]), t(g["opac"]), t(g["rgb"]),
            viewmats, Ks, cams[0].width, cams[0].height,
            near_plane=0.01, far_plane=10.0, render_mode="RGB+ED")
    return alphas[..., 0].cpu().numpy(), out[..., 3].cpu().numpy()


def perturb(g, kind, spec):
    out = {k: v.copy() for k, v in g.items()}
    centre = g["means"].mean(axis=0)
    T = np.eye(4)
    if kind == "shift":
        T[:3, 3] = np.array(spec, float) * (SHIFT_MM / 1000.0)
    else:
        axis, deg = spec
        th = np.radians(deg)
        c, s = np.cos(th), np.sin(th)
        R = np.eye(3)
        if axis == 0:
            R = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        else:
            R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        T[:3, :3] = R
        T[:3, 3] = centre - R @ centre
    means, quats, scale = place_gaussians(g["means"], g["quats"], T)
    out["means"], out["quats"] = means, quats.astype(np.float32)
    out["scales"] = (g["scales"] * scale).astype(np.float32)
    return out


report = {}
for asset in ("A01", "A04", "A07"):
    thr = GATES["thresholds_per_asset"][asset]
    scale_m = DIAG[asset]
    cams, masks, depths = acceptance_inputs(asset)
    dense = dict(np.load("/root/geom_gate/gs_dense_%s.npz" % asset))

    def verdict_for(g):
        alpha, depth = render(g, cams)
        views = [evaluate_view(alpha[i], depth[i], masks[i], depths[i], scale_m)
                 for i in range(len(cams))]
        return judge(aggregate(views), thr)

    pos = verdict_for(dense)
    negs = {}
    for name, axis in AXES.items():
        negs["shift_%s_2mm" % name] = verdict_for(perturb(dense, "shift", axis))
    for name, spec in ROTS.items():
        negs[name] = verdict_for(perturb(dense, "rot", spec))

    false_reject = pos["verdict"] != "PASS"
    shift_negs = {k: v for k, v in negs.items() if k.startswith("shift_")}
    false_accepts = [k for k, v in shift_negs.items() if v["verdict"] == "PASS"]
    rot_passes = [k for k, v in negs.items()
                  if not k.startswith("shift_") and v["verdict"] == "PASS"]

    report[asset] = {
        "views": len(cams), "positive": pos["verdict"],
        "positive_failures": pos["failures"],
        "negatives": {k: v["verdict"] for k, v in negs.items()},
        "false_reject": bool(false_reject),
        "false_accepts_2mm": false_accepts,
        "rotation_negatives_passing": rot_passes,
    }
    print("=== %s  (%d unseen views, frozen thresholds) ===" % (asset, len(cams)),
          flush=True)
    print("  positive (dense300): %s%s" % (
        pos["verdict"],
        "" if not pos["failures"] else "  <- " + "; ".join(pos["failures"])[:70]),
        flush=True)
    for k, v in negs.items():
        print("  %-18s %s" % (k, v["verdict"]), flush=True)
    print("  false reject: %s   false accepts at 2 mm: %s"
          % (false_reject, false_accepts or "none"), flush=True)
    if rot_passes:
        print("  rotation negatives not caught: %s" % rot_passes, flush=True)
    print(flush=True)

(OUT / "f06_scores.json").write_text(json.dumps(report, indent=2))
print("wrote %s" % (OUT / "f06_scores.json"))
