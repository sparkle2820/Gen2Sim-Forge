"""F06, part two: fit thresholds on a DEVELOPMENT set, verify on ACCEPTANCE.

The frozen thresholds were fitted on the 32-view split and then applied to 24
unseen views, where all three positives were falsely rejected by 1.1-2.5% while
every 2 mm negative was still caught.  The gate was too tight, and it was too
tight because its thresholds had only ever seen an easy view distribution
(polar 35-85 deg, one shell).

So a development set is built with the SAME difficulty envelope as acceptance --
polar 15-115 deg, two shells at 0.70x and 1.35x -- and different views: a
different azimuth phase and step, indices from 3000, disjoint from both the
calibration split and the acceptance set.

The METHOD is unchanged on purpose.  Same midpoint rule, same
(1,1,1)/sqrt(3) 2 mm perturbation family used for fitting, so the only thing
that varies between the old thresholds and the new ones is the view
distribution they were fitted on.  Acceptance still tests the single axes and
rotations about x and y, which fitting never sees.

The tension this measures is real and may not resolve: loosening to stop the
false rejects risks letting 2 mm through.  If both cannot hold at once, the
honest reading is that the METRIC needs work, not that the threshold needs
moving further.
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline")
sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline/appearance")
import _modpath  # noqa: F401
_modpath.setup()
import mujoco  # noqa: E402
import stage1a_camera_plan as plan  # noqa: E402
import stage1a_conditioning as cond  # noqa: E402
from appearance_geometry_gate import aggregate, evaluate_view, judge  # noqa: E402
from appearance_gsplat_adapter import (  # noqa: E402
    PROJECTION_MUJOCO_FOVY, camera_spec_to_gsplat)
from appearance_renderer import CameraSpec, FrameStamp  # noqa: E402
from gsplat_renderer import ensure_backend, place_gaussians  # noqa: E402

RUN = Path("/root/stage1a_run")
OUT = Path("/root/f06_acceptance")
OUT.mkdir(exist_ok=True)
DIAG = {a["asset_id"]: a["bbox_diag_m"] for a in
        json.loads((RUN / "import_report.json").read_text())["assets"]}
OLD = json.loads(Path("/root/geom_gate/gates_geometry.json").read_text())
N_DEV = 32
DEV = "cuda"
ensure_backend()

AXES = {"+x": (1, 0, 0), "-x": (-1, 0, 0), "+y": (0, 1, 0),
        "-y": (0, -1, 0), "+z": (0, 0, 1), "-z": (0, 0, -1)}
ROTS = {"rot_x_2deg": (0, 2.0), "rot_y_2deg": (1, 2.0)}


def stamp():
    return FrameStamp(world_index=0, task_slot=0, state_id="canonical_rest",
                      episode_index=0, control_step=0, physics_substep=0,
                      sim_time_s=0.0, sample_phase="post_reset")


def plan_development(asset):
    prov = json.loads((RUN / "canonical_asset" / asset / "provenance.json").read_text())
    bmin = np.array(prov["bbox_min_m"], float)
    bmax = np.array(prov["bbox_max_m"], float)
    centre = 0.5 * (bmin + bmax)
    base_r = plan.DIST_FACTOR * float(np.linalg.norm(bmax - bmin))
    cams = []
    for i in range(N_DEV):
        t = (i + 0.5) / N_DEV
        polar = 15.0 + 100.0 * t                 # same envelope as acceptance
        az = (11.0 + i * 101.0) % 360.0          # different phase and step
        radius = base_r * (0.70 if i % 2 else 1.35)
        pr, azr = math.radians(polar), math.radians(az)
        eye = centre + radius * np.array(
            [math.sin(pr) * math.cos(azr), math.sin(pr) * math.sin(azr), math.cos(pr)])
        cams.append({
            "camera_index": 3000 + i, "split": "development",
            "tag": "dev_polar%.1f_az%.1f" % (polar, az),
            "width": plan.WIDTH, "height": plan.HEIGHT,
            "vertical_fov_degrees": plan.FOVY_DEG,
            "near_m": plan.NEAR_M, "far_m": plan.FAR_M,
            "camera_convention": plan.CONVENTION,
            "raster_convention": "top_left_hwc_uint8",
            "T_world_camera": [[float(v) for v in r] for r in plan.look_at_c2w(eye, centre)],
            "orbit_radius_m": float(radius),
            "focal_px": float(0.5 * plan.HEIGHT
                              / math.tan(math.radians(plan.FOVY_DEG) * 0.5)),
        })
    path = RUN / ("camera_development_%s.json" % asset)
    path.write_text(json.dumps({
        "schema": "stage1a_camera_plan_v1", "convention": plan.CONVENTION,
        "split": "development", "count": len(cams),
        "note": ("thresholds are fitted HERE and never on the acceptance set; "
                 "same difficulty envelope as acceptance, different views"),
        "cameras": cams}, indent=2))
    return cams, centre


def render_gt(asset, cams, centre, conv, split):
    info = {r["asset_id"]: r for r in
            json.loads((RUN / "import_report.json").read_text())["assets"]}[asset]
    prov = json.loads((RUN / "canonical_asset" / asset / "provenance.json").read_text())
    mjcf = Path(info["mjcf_used"].replace("/home/sparkle1128/", "/root/"))
    out = RUN / ("conditioning_%s" % split) / asset / "orig"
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


def inputs(asset, split):
    payload = json.loads((RUN / ("camera_%s_%s.json" % (split, asset))).read_text())
    d = RUN / ("conditioning_%s" % split) / asset / "orig"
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
    with torch.no_grad():
        out, alphas, _ = rasterization(
            t(g["means"]), t(g["quats"]), t(g["scales"]), t(g["opac"]), t(g["rgb"]),
            torch.stack([t(np.asarray(c.viewmat_world_to_camera)) for c in cams]),
            torch.stack([t(np.asarray(c.K)) for c in cams]),
            cams[0].width, cams[0].height, near_plane=0.01, far_plane=10.0,
            render_mode="RGB+ED")
    return alphas[..., 0].cpu().numpy(), out[..., 3].cpu().numpy()


def perturb(g, kind, spec):
    out = {k: v.copy() for k, v in g.items()}
    centre = g["means"].mean(axis=0)
    T = np.eye(4)
    if kind == "shift":
        T[:3, 3] = np.array(spec, float)
    else:
        axis, deg = spec
        th = np.radians(deg)
        c, s = np.cos(th), np.sin(th)
        R = (np.array([[1, 0, 0], [0, c, -s], [0, s, c]]) if axis == 0
             else np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]))
        T[:3, :3] = R
        T[:3, 3] = centre - R @ centre
    means, quats, scale = place_gaussians(g["means"], g["quats"], T)
    out["means"], out["quats"] = means, quats.astype(np.float32)
    out["scales"] = (g["scales"] * scale).astype(np.float32)
    return out


conv = cond.measure_mujoco_depth_convention()
report, new_thresholds = {}, {}
for asset in ("A01", "A04", "A07"):
    cams_dev, centre = plan_development(asset)
    _, secs = render_gt(asset, cams_dev, centre, conv, "development")
    scale_m = DIAG[asset]
    g = dict(np.load("/root/geom_gate/gs_dense_%s.npz" % asset))

    def score(split, gauss):
        cams, masks, depths = inputs(asset, split)
        alpha, depth = render(gauss, cams)
        views = [evaluate_view(alpha[i], depth[i], masks[i], depths[i], scale_m)
                 for i in range(len(cams))]
        return aggregate(views)

    # fit: same midpoint rule, same perturbation family as the original freeze
    pos = score("development", g)
    neg = score("development", perturb(g, "shift",
                                       np.full(3, 0.002 / math.sqrt(3.0))))
    mid = lambda a, b: round((a + b) / 2.0, 4)  # noqa: E731
    thr = {
        "silhouette_iou_min": mid(pos["silhouette_iou_min"], neg["silhouette_iou_min"]),
        "silhouette_edge_p95_px_max": round(2.0 * pos["silhouette_edge_p95_px_max"], 1),
        "occlusion_order_agreement_min": mid(pos["occlusion_order_agreement_min"],
                                             neg["occlusion_order_agreement_min"]),
        "depth_edge_p95_px_max": float("inf"),
        "depth_edge_views_min": 8,
    }
    thr["hole_alpha_p95_max"] = (mid(pos["hole_alpha_p95_max"], neg["hole_alpha_p95_max"])
                                 if pos["views_with_holes"] else float("inf"))
    new_thresholds[asset] = thr

    acc_pos = judge(score("acceptance", g), thr)
    acc_negs = {}
    for name, axis in AXES.items():
        acc_negs["shift_%s_2mm" % name] = judge(
            score("acceptance", perturb(g, "shift", np.array(axis) * 0.002)), thr)
    for name, spec in ROTS.items():
        acc_negs[name] = judge(score("acceptance", perturb(g, "rot", spec)), thr)

    shifts = {k: v for k, v in acc_negs.items() if k.startswith("shift_")}
    false_accepts = [k for k, v in shifts.items() if v["verdict"] == "PASS"]
    rot_passes = [k for k, v in acc_negs.items()
                  if not k.startswith("shift_") and v["verdict"] == "PASS"]
    report[asset] = {
        "development_views": len(cams_dev), "render_seconds": round(secs, 1),
        "old_thresholds": OLD["thresholds_per_asset"][asset],
        "new_thresholds": {k: (None if v == float("inf") else v)
                           for k, v in thr.items()},
        "acceptance_positive": acc_pos["verdict"],
        "acceptance_positive_failures": acc_pos["failures"],
        "acceptance_negatives": {k: v["verdict"] for k, v in acc_negs.items()},
        "false_reject": acc_pos["verdict"] != "PASS",
        "false_accepts_2mm": false_accepts,
        "rotation_negatives_passing": rot_passes,
    }
    print("=== %s ===" % asset, flush=True)
    print("  IoU threshold  old %.4f -> new %.4f" % (
        OLD["thresholds_per_asset"][asset]["silhouette_iou_min"],
        thr["silhouette_iou_min"]), flush=True)
    print("  order min      old %.4f -> new %.4f" % (
        OLD["thresholds_per_asset"][asset]["occlusion_order_agreement_min"],
        thr["occlusion_order_agreement_min"]), flush=True)
    print("  ACCEPTANCE positive: %s%s" % (
        acc_pos["verdict"],
        "" if not acc_pos["failures"] else "  <- " + "; ".join(acc_pos["failures"])[:60]),
        flush=True)
    print("  false reject: %s   false accepts at 2 mm: %s   rotations missed: %s"
          % (report[asset]["false_reject"], false_accepts or "none",
             rot_passes or "none"), flush=True)
    print(flush=True)

(OUT / "f06_refit.json").write_text(json.dumps(
    {"method": ("fitted on the development split by the same midpoint rule and "
                "the same (1,1,1)/sqrt(3) 2 mm perturbation as the original "
                "freeze; only the view distribution differs"),
     "per_asset": report}, indent=2))
print("wrote %s" % (OUT / "f06_refit.json"))
