"""Why can the gate no longer separate a 2 mm offset on the wider view set?

Hypothesis: taking the WORST view over a wide view distribution decouples the
metric from the perturbation.  The worst view is chosen by the hardest geometry
-- a grazing polar angle, a far shell -- and that view is roughly as hard for a
good rendering face as for a displaced one.  The displacement shows up clearly
on the OTHER views, and the worst-case aggregation throws exactly those away.

If that is right, three things follow and each is checkable:

  1. the MEAN over views separates positive from negative where the MIN does not;
  2. the positive's worst view and the negative's worst view are the SAME view,
     and it is an extreme-geometry one;
  3. paired per-view differences (same view, positive vs negative) are
     consistently negative even though the minima are not separated.

Point 3 is the one that matters: it says the information is there and the
aggregation is discarding it.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline")
sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline/appearance")
import _modpath  # noqa: F401
_modpath.setup()
from appearance_geometry_gate import evaluate_view  # noqa: E402
from appearance_gsplat_adapter import (  # noqa: E402
    PROJECTION_MUJOCO_FOVY, camera_spec_to_gsplat)
from appearance_renderer import CameraSpec, FrameStamp  # noqa: E402
from gsplat_renderer import ensure_backend, place_gaussians  # noqa: E402

RUN = Path("/root/stage1a_run")
OUT = Path("/root/f06_acceptance")
DIAG = {a["asset_id"]: a["bbox_diag_m"] for a in
        json.loads((RUN / "import_report.json").read_text())["assets"]}
DEVICE = "cuda"
ensure_backend()


def stamp():
    return FrameStamp(world_index=0, task_slot=0, state_id="canonical_rest",
                      episode_index=0, control_step=0, physics_substep=0,
                      sim_time_s=0.0, sample_phase="post_reset")


def inputs(asset, split):
    payload = json.loads((RUN / ("camera_%s_%s.json" % (split, asset))).read_text())
    d = RUN / ("conditioning_%s" % split) / asset / "orig"
    f = stamp()
    cams, masks, depths, meta = [], [], [], []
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
        meta.append(cam.get("tag", name))
    return cams, masks, depths, meta


def render(g, cams):
    from gsplat import rasterization
    t = lambda a: torch.tensor(np.ascontiguousarray(a), dtype=torch.float32,  # noqa: E731
                               device=DEVICE)
    with torch.no_grad():
        out, alphas, _ = rasterization(
            t(g["means"]), t(g["quats"]), t(g["scales"]), t(g["opac"]), t(g["rgb"]),
            torch.stack([t(np.asarray(c.viewmat_world_to_camera)) for c in cams]),
            torch.stack([t(np.asarray(c.K)) for c in cams]),
            cams[0].width, cams[0].height, near_plane=0.01, far_plane=10.0,
            render_mode="RGB+ED")
    return alphas[..., 0].cpu().numpy(), out[..., 3].cpu().numpy()


def shift(g, vec):
    out = {k: v.copy() for k, v in g.items()}
    T = np.eye(4)
    T[:3, 3] = vec
    m, q, s = place_gaussians(g["means"], g["quats"], T)
    out["means"], out["quats"] = m, q.astype(np.float32)
    out["scales"] = (g["scales"] * s).astype(np.float32)
    return out


report = {}
for asset in ("A01", "A04", "A07"):
    scale_m = DIAG[asset]
    g = dict(np.load("/root/geom_gate/gs_dense_%s.npz" % asset))
    cams, masks, depths, tags = inputs(asset, "acceptance")

    def ious(gauss):
        alpha, depth = render(gauss, cams)
        return np.array([
            evaluate_view(alpha[i], depth[i], masks[i], depths[i],
                          scale_m)["silhouette_iou"] for i in range(len(cams))])

    pos = ious(g)
    neg = ious(shift(g, np.array([0.002, 0.0, 0.0])))   # +x 2 mm, one that slipped through
    paired = neg - pos
    pos_worst, neg_worst = int(np.argmin(pos)), int(np.argmin(neg))
    report[asset] = {
        "min_pos": float(pos.min()), "min_neg": float(neg.min()),
        "mean_pos": float(pos.mean()), "mean_neg": float(neg.mean()),
        "worst_view_pos": tags[pos_worst], "worst_view_neg": tags[neg_worst],
        "same_worst_view": pos_worst == neg_worst,
        "paired_mean": float(paired.mean()),
        "paired_views_degraded": int((paired < 0).sum()), "views": len(cams),
        "paired_p95_worse": float(np.percentile(-paired, 95)),
    }
    r = report[asset]
    print("=== %s (+x 2 mm on %d acceptance views) ===" % (asset, len(cams)), flush=True)
    print("  min  IoU  positive %.4f   negative %.4f   separation %+.4f"
          % (r["min_pos"], r["min_neg"], r["min_neg"] - r["min_pos"]), flush=True)
    print("  mean IoU  positive %.4f   negative %.4f   separation %+.4f"
          % (r["mean_pos"], r["mean_neg"], r["mean_neg"] - r["mean_pos"]), flush=True)
    print("  worst view: positive %s | negative %s | same view: %s"
          % (r["worst_view_pos"], r["worst_view_neg"], r["same_worst_view"]), flush=True)
    print("  PAIRED per-view: %d of %d views degrade, mean %+.4f, p95 worse %.4f"
          % (r["paired_views_degraded"], r["views"], r["paired_mean"],
             r["paired_p95_worse"]), flush=True)
    print(flush=True)

(OUT / "f06_diagnosis.json").write_text(json.dumps(report, indent=2))
print("wrote %s" % (OUT / "f06_diagnosis.json"))
