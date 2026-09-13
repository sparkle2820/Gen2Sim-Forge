"""F06, v3: put a floor under the worst-view tier and verify on a FRESH split.

v2 (results/gen2sim2real_s1/w2e-*/decision.md) closed F06 with one sharp
edge: the worst-view tier's rule, "at most twice as far from perfect as the
correct face's own worst development view", collapses when the correct face
is nearly perfect.  On A07 the development worst occlusion-order was 0.9955,
so the threshold became 0.9910 and the acceptance positive cleared it by
+0.0004.  That margin was seen on the acceptance set, so the acceptance set
is no longer a clean holdout for that threshold.  This script therefore:

  1. declares a FLOOR on the allowed deficit -- 0.05 -- BEFORE any new view
     is rendered.  Justification, from data that already existed: between
     the development and acceptance sets (same envelope, disjoint views) the
     correct face's worst-view IoU and order move by up to 0.03; a gross-
     failure check has to tolerate at least that.  The floor changes nothing
     where 2x the deficit already exceeds it -- on the three assets that is
     every threshold except A07's order min.
  2. plans and renders a SECOND acceptance split (24 views, same envelope,
     new azimuth phase/step and polar offset, indices 5000+), disjoint from
     the calibration split, the development split and acceptance 1.
  3. re-scores every condition on development, acceptance 1 and acceptance 2,
     fits v3 on development only, and reports all three.

Frozen72 on A07 is expected to PASS under v3: its worst order on acceptance 1
was 0.9518, its mean IoU is higher than the dense fit's, and v1's rejection
of it rested on an IoU-min threshold shown in w2d to be noise.  If it
passes, the honest reading is that A07's frozen72 is geometrically within
tolerance, not that v3 is too loose.
"""
import hashlib
import json
import math
import subprocess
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
from appearance_gsplat_artifact import (  # noqa: E402
    COLOR_DIRECT_RGB, colors_for_rasterization, file_sha256, load_gsplat_npz)
from appearance_gsplat_adapter import (  # noqa: E402
    PROJECTION_MUJOCO_FOVY, camera_spec_to_gsplat)
from appearance_renderer import CameraSpec, FrameStamp  # noqa: E402
from gsplat_renderer import ensure_backend, place_gaussians  # noqa: E402

RUN = Path("/root/stage1a_run")
OUT = Path("/root/f06_v3")
OUT.mkdir(exist_ok=True)
GATE_MODULE = Path("/root/ConvexWarp-MJ/pipeline/appearance/appearance_geometry_gate.py")
DIAG = {a["asset_id"]: a["bbox_diag_m"] for a in
        json.loads((RUN / "import_report.json").read_text())["assets"]}
V1 = json.loads(Path("/root/geom_gate/gates_geometry.json").read_text())
V2 = json.loads(Path("/root/f06_close/gates_geometry_v2.json").read_text())
DEV = "cuda"
ensure_backend()

# ------------------------------------------------------------- declared --
FLOOR = 0.05          # minimum allowed deficit from perfect on the worst tier
ACC2 = {"n": 24, "phase_deg": 73.0, "step_deg": 131.0, "polar_offset": 0.25,
        "base_index": 5000}

ASSETS = ("A01", "A04", "A07")
SPLITS = ("development", "acceptance", "acceptance2")
AXES = {"+x": (1, 0, 0), "-x": (-1, 0, 0), "+y": (0, 1, 0),
        "-y": (0, -1, 0), "+z": (0, 0, 1), "-z": (0, 0, -1)}
FIT_NEG = "N_shift_111_2mm"
CONDITIONS = ([("P_dense", None, None), ("N_frozen72", None, None),
               (FIT_NEG, "shift", tuple(np.full(3, 0.002 / math.sqrt(3.0)))),
               ("N_shift_111_5mm", "shift", tuple(np.full(3, 0.005 / math.sqrt(3.0))))]
              + [("N_shift_%s_2mm" % n, "shift", tuple(np.array(a) * 0.002))
                 for n, a in AXES.items()]
              + [("N_rot_x_2deg", "rot", (0, 2.0)), ("N_rot_y_2deg", "rot", (1, 2.0))])


def stamp():
    return FrameStamp(world_index=0, task_slot=0, state_id="canonical_rest",
                      episode_index=0, control_step=0, physics_substep=0,
                      sim_time_s=0.0, sample_phase="post_reset")


def asset_centre(asset):
    prov = json.loads((RUN / "canonical_asset" / asset / "provenance.json").read_text())
    bmin = np.array(prov["bbox_min_m"], float)
    bmax = np.array(prov["bbox_max_m"], float)
    return 0.5 * (bmin + bmax), plan.DIST_FACTOR * float(np.linalg.norm(bmax - bmin))


def plan_acceptance2(asset):
    centre, base_r = asset_centre(asset)
    n = ACC2["n"]
    cams = []
    for i in range(n):
        t = (i + ACC2["polar_offset"]) / n
        polar = 15.0 + 100.0 * t                                  # same envelope
        az = (ACC2["phase_deg"] + i * ACC2["step_deg"]) % 360.0   # new phase/step
        radius = base_r * (0.70 if i % 2 else 1.35)
        pr, azr = math.radians(polar), math.radians(az)
        eye = centre + radius * np.array(
            [math.sin(pr) * math.cos(azr), math.sin(pr) * math.sin(azr), math.cos(pr)])
        cams.append({
            "camera_index": ACC2["base_index"] + i, "split": "acceptance2",
            "tag": "accept2_polar%.1f_az%.1f_r%.2f" % (polar, az, 0.70 if i % 2 else 1.35),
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
    path = RUN / ("camera_acceptance2_%s.json" % asset)
    path.write_text(json.dumps({
        "schema": "stage1a_camera_plan_v1", "convention": plan.CONVENTION,
        "split": "acceptance2", "count": len(cams),
        "note": ("second F06 acceptance set, planned AFTER the v2 floor was declared "
                 "and never used to fit anything; same envelope as development and "
                 "acceptance (polar 15-115 deg, shells 0.70x/1.35x), azimuth phase "
                 "%.0f deg step %.0f deg, polar offset %.2f" % (
                     ACC2["phase_deg"], ACC2["step_deg"], ACC2["polar_offset"])),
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
    return time.time() - t0


def view_dirs(asset, split):
    centre, _ = asset_centre(asset)
    payload = json.loads((RUN / ("camera_%s_%s.json" % (split, asset))).read_text())
    d = []
    for cam in payload["cameras"]:
        eye = np.array(cam["T_world_camera"], float)[:3, 3]
        v = eye - centre
        d.append(v / np.linalg.norm(v))
    return np.array(d)


def min_separation_deg(a, b):
    cos = np.clip(a @ b.T, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos)).min())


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


def load_frozen72(asset):
    p = RUN / "compile_outputs" / asset / "gs_r0.npz"
    a = load_gsplat_npz(p, expected_sha256=file_sha256(p),
                        assume_color_encoding=COLOR_DIRECT_RGB)
    rgb, _ = colors_for_rasterization(a)
    return {"means": a.means_splat_m, "quats": a.quats_wxyz, "scales": a.scales_m,
            "opac": a.opacities, "rgb": np.asarray(rgb, np.float32)}, file_sha256(p)


def jsonable(x):
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, float):
        if math.isnan(x):
            return None
        if math.isinf(x):
            return "inf" if x > 0 else "-inf"
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return jsonable(float(x))
    return x


def r4(x):
    return float(round(float(x), 4))


# ---------------------------------------------------------------- the rule --
def fit_thresholds_v3(P, N):
    """v2's rule with a floor on the worst tier's allowed deficit."""
    mid = lambda a, b: r4((a + b) / 2.0)  # noqa: E731
    deficit = lambda pmin: max(2.0 * (1.0 - pmin), FLOOR)  # noqa: E731
    thr = {
        # --- worst tier: gross failure only, floored, not fitted to any negative
        "silhouette_iou_min": r4(1.0 - deficit(P["silhouette_iou_min"])),
        "silhouette_edge_p95_px_max": r4(2.0 * P["silhouette_edge_p95_px_max"]),
        "occlusion_order_agreement_min": r4(1.0 - deficit(P["occlusion_order_agreement_min"])),
        "depth_edge_p95_px_max": float("inf"),
        "depth_edge_views_min": 8,
        # --- mean tier: the 2 mm requirement, midpoint rule as in v1/v2
        "silhouette_iou_mean_min": mid(P["silhouette_iou_mean"], N["silhouette_iou_mean"]),
        "occlusion_order_agreement_mean_min": mid(P["occlusion_order_agreement_mean"],
                                                  N["occlusion_order_agreement_mean"]),
    }
    if P["views_with_holes"] and np.isfinite(P["hole_alpha_p95_max"]):
        thr["hole_alpha_p95_max"] = r4(min(1.0, max(2.0 * P["hole_alpha_p95_max"], FLOOR)))
        thr["hole_alpha_p95_mean_max"] = mid(P["hole_alpha_p95_mean"], N["hole_alpha_p95_mean"])
    else:
        thr["hole_alpha_p95_max"] = float("inf")
    return thr


# --------------------------------------------- 1. the fresh acceptance split --
conv = cond.measure_mujoco_depth_convention()
separation = {}
for asset in ASSETS:
    cams, centre = plan_acceptance2(asset)
    secs = render_gt(asset, cams, centre, conv, "acceptance2")
    d2 = view_dirs(asset, "acceptance2")
    separation[asset] = {
        "render_seconds": round(secs, 1),
        "min_deg_to_development": round(min_separation_deg(d2, view_dirs(asset, "development")), 2),
        "min_deg_to_acceptance": round(min_separation_deg(d2, view_dirs(asset, "acceptance")), 2),
        "min_deg_to_calibration_test": round(min_separation_deg(d2, view_dirs(asset, "test")), 2),
    }
    print("acceptance2 %s: %d views rendered in %.1f s; nearest existing view "
          "dev %.1f deg, acc1 %.1f deg, calib-test %.1f deg" % (
              asset, len(cams), secs, separation[asset]["min_deg_to_development"],
              separation[asset]["min_deg_to_acceptance"],
              separation[asset]["min_deg_to_calibration_test"]), flush=True)

# ------------------------------------------------------------- 2. scoring --
scores = {s: {a: {} for a in ASSETS} for s in SPLITS}
provenance = {"gs_dense": {}, "frozen72": {}, "camera_plans": {}}
t_all = time.time()
for asset in ASSETS:
    scale_m = DIAG[asset]
    dense_path = Path("/root/geom_gate/gs_dense_%s.npz" % asset)
    dense = dict(np.load(dense_path))
    frozen, frozen_sha = load_frozen72(asset)
    provenance["gs_dense"][asset] = file_sha256(dense_path)
    provenance["frozen72"][asset] = frozen_sha
    for split in SPLITS:
        plan_path = RUN / ("camera_%s_%s.json" % (split, asset))
        provenance["camera_plans"]["%s/%s" % (split, asset)] = file_sha256(plan_path)
        cams, masks, depths = inputs(asset, split)
        t0 = time.time()
        for name, kind, spec in CONDITIONS:
            g = frozen if name == "N_frozen72" else (
                dense if kind is None else perturb(dense, kind, spec))
            alpha, depth = render(g, cams)
            views = [evaluate_view(alpha[i], depth[i], masks[i], depths[i], scale_m)
                     for i in range(len(cams))]
            scores[split][asset][name] = aggregate(views)
        print("scored %s/%s: %d conditions x %d views in %.0f s" % (
            asset, split, len(CONDITIONS), len(cams), time.time() - t0), flush=True)
(OUT / "f06_scores_v3.json").write_text(json.dumps(jsonable(scores), indent=1))

# ------------------------------------------------- 3. fit on development --
thresholds = {a: fit_thresholds_v3(scores["development"][a]["P_dense"],
                                   scores["development"][a][FIT_NEG]) for a in ASSETS}


def failed(res):
    return sorted(k for k, v in res["subgates"].items() if v["verdict"] == "FAIL")


verdicts, attribution, margins = {}, {}, {}
TIERS = [("silhouette_iou_min", "silhouette_iou_min", "below"),
         ("silhouette_iou_mean_min", "silhouette_iou_mean", "below"),
         ("occlusion_order_agreement_min", "occlusion_order_agreement_min", "below"),
         ("occlusion_order_agreement_mean_min", "occlusion_order_agreement_mean", "below"),
         ("hole_alpha_p95_max", "hole_alpha_p95_max", "above"),
         ("hole_alpha_p95_mean_max", "hole_alpha_p95_mean", "above"),
         ("silhouette_edge_p95_px_max", "silhouette_edge_p95_px_max", "above")]
for split in SPLITS:
    verdicts[split], attribution[split], margins[split] = {}, {}, {}
    for asset in ASSETS:
        verdicts[split][asset], attribution[split][asset], margins[split][asset] = {}, {}, {}
        for name, _, _ in CONDITIONS:
            agg = scores[split][asset][name]
            res = judge(agg, thresholds[asset])
            verdicts[split][asset][name] = res["verdict"]
            attribution[split][asset][name] = failed(res)
            m = {}
            for tkey, akey, worse in TIERS:
                lim = thresholds[asset].get(tkey)
                val = agg.get(akey, float("nan"))
                if lim is None or not np.isfinite(lim) or not np.isfinite(val):
                    continue
                m[tkey] = r4((val - lim) if worse == "below" else (lim - val))
            margins[split][asset][name] = m


def summary(split):
    out = {}
    for asset in ASSETS:
        v = verdicts[split][asset]
        negs_2mm = [n for n in v if n.startswith("N_shift_") and n.endswith("_2mm")]
        out[asset] = {
            "positive": v["P_dense"],
            "positive_failures": judge(scores[split][asset]["P_dense"],
                                       thresholds[asset])["failures"],
            "positive_min_margin": min(margins[split][asset]["P_dense"].items(),
                                       key=lambda kv: kv[1]),
            "false_reject": v["P_dense"] != "PASS",
            "false_accepts_2mm": [n for n in negs_2mm if v[n] == "PASS"],
            "negatives_passing": [n for n in v if n != "P_dense" and v[n] == "PASS"],
            "frozen72": v["N_frozen72"],
        }
    return out


summaries = {s: summary(s) for s in SPLITS}

# cross-set variation of the correct face's worst view (the floor's evidence)
variation = {}
for asset in ASSETS:
    variation[asset] = {}
    for k in ("silhouette_iou_min", "occlusion_order_agreement_min", "hole_alpha_p95_max"):
        vals = {"calibration32_easier_envelope": V1["calibration"][asset]["P_dense"][k]}
        for s in SPLITS:
            vals[s] = scores[s][asset]["P_dense"][k]
        same = [vals[s] for s in ("development", "acceptance")]
        same_all = [vals[s] for s in SPLITS]
        variation[asset][k] = jsonable({
            **vals,
            "range_dev_vs_acc1_(known_before_floor)": (
                None if any(v is None or not np.isfinite(v) for v in same)
                else r4(max(same) - min(same))),
            "range_dev_acc1_acc2": (
                None if any(v is None or not np.isfinite(v) for v in same_all)
                else r4(max(same_all) - min(same_all))),
        })

# ------------------------------------------------------------- 4. freeze --
code_md5 = hashlib.md5(GATE_MODULE.read_bytes()).hexdigest()
frozen = {
    "schema": "stage1a_geometry_gates_v3",
    "supersedes": V2["schema"],
    "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "requirement": "reject a 2 mm rigid offset of the rendering face",
    "aggregation": {
        **V2["aggregation"],
        "worst_tier": ("worst single view; gross-failure check only, NOT fitted to any "
                       "negative: allowed deficit from perfect = max(2 * P_dense's own "
                       "worst development deficit, FLOOR=%.2f); edge 2*P_max in px" % FLOOR),
        "why_floor": ("v2's rule collapsed on a near-perfect positive (A07 order: "
                      "threshold 0.9910, acceptance margin +0.0004).  Between development "
                      "and acceptance 1 the correct face's worst view moves by up to ~0.03 "
                      "on IoU/order; a gross check must tolerate at least that.  The floor "
                      "was declared before acceptance 2 existed."),
    },
    "report_only": V2["report_only"],
    "fitted_on": "development (32 views/asset, indices 3000+)",
    "verified_on": ["acceptance (24 views, indices 2000+; seen once under v2, so no "
                    "longer a clean holdout for A07's order min)",
                    "acceptance2 (24 views, indices 5000+; planned after the floor was "
                    "declared, never seen before this run)"],
    "thresholds_per_asset": {a: jsonable(thresholds[a]) for a in ASSETS},
    "thresholds_changed_from_v2": {
        a: {k: {"v2": V2["thresholds_per_asset"][a].get(k), "v3": jsonable(thresholds[a][k])}
            for k in thresholds[a]
            if jsonable(thresholds[a][k]) != V2["thresholds_per_asset"][a].get(k)}
        for a in ASSETS},
    "provenance": {**provenance, "gate_module_md5": code_md5,
                   "code_commit": "main 00bbb24 (gate module unchanged since; identified "
                                  "by gate_module_md5)",
                   "fit_negative": FIT_NEG, "floor": FLOOR, "acceptance2_plan": ACC2,
                   "acceptance2_view_separation_deg": separation,
                   "conditions": [c[0] for c in CONDITIONS]},
    "calibration": {a: {n: jsonable(scores["development"][a][n]) for n in
                        ("P_dense", FIT_NEG, "N_frozen72")} for a in ASSETS},
    "positive_worst_view_variation": variation,
    "verdicts": jsonable(verdicts),
    "failed_subgates": attribution,
    "margins": jsonable(margins),
    "summary": jsonable(summaries),
}
(OUT / "gates_geometry_v3.json").write_text(json.dumps(frozen, indent=2))

# ------------------------------------------------------------- 5. report --
print()
print("thresholds changed from v2:")
for a in ASSETS:
    print("  %s %s" % (a, frozen["thresholds_changed_from_v2"][a] or "none"))
print()
print("correct face's worst view across sets (calib32 is the easier v1 envelope):")
for a in ASSETS:
    for k, v in variation[a].items():
        if v["development"] is None:
            continue
        print("  %s %-30s calib %.4f dev %.4f acc1 %.4f acc2 %.4f | range(dev,acc1) %s "
              "range(all3) %s" % (a, k, v["calibration32_easier_envelope"], v["development"],
                                  v["acceptance"], v["acceptance2"],
                                  v["range_dev_vs_acc1_(known_before_floor)"],
                                  v["range_dev_acc1_acc2"]))
print()
for asset in ASSETS:
    print("=== %s ===" % asset, flush=True)
    for split in SPLITS:
        s = summaries[split][asset]
        print("  %-12s positive %s (tightest %s %+.4f) | false accepts 2mm %s | "
              "frozen72 %s | other negatives passing %s" % (
                  split, s["positive"], s["positive_min_margin"][0].replace(
                      "silhouette_", "sil_").replace("occlusion_order_agreement", "order"),
                  s["positive_min_margin"][1], s["false_accepts_2mm"] or "none",
                  s["frozen72"],
                  [n for n in s["negatives_passing"]
                   if n not in s["false_accepts_2mm"] and n != "N_frozen72"] or "none"),
              flush=True)
    for name, _, _ in CONDITIONS:
        print("      %-18s " % name + "  ".join(
            "%s %-5s %s" % (sp[:4], verdicts[sp][asset][name],
                            ",".join(x.replace("silhouette_", "sil_").replace(
                                "occlusion_order_agreement", "order").replace(
                                "hole_alpha_p95", "hole") for x in attribution[sp][asset][name]))
            for sp in SPLITS), flush=True)
    print(flush=True)
print("total %.0f s; wrote %s" % (time.time() - t_all, OUT))
