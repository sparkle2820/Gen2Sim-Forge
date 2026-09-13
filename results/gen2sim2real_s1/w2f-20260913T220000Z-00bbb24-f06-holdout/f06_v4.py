"""F06, v4: the occlusion-order WORST-VIEW tier is report-only; verify on a
third fresh split.

What the second acceptance split (v3, /root/f06_v3) showed:

  * A01's correct face was REJECTED on acceptance2 by
    ``occlusion_order_agreement_min`` (margin -0.0105).  Its worst-view order
    over three equally hard, disjoint view sets is 0.914 / 0.886 / 0.818 --
    a spread of 0.10 -- while its cross-view MEAN moves by 0.017.  The v3
    floor (0.05) was aimed at a near-perfect positive and did nothing here:
    twice A01's deficit was already 0.17.
  * A07's frozen72 PASSED the same tier on development and acceptance 1 and
    FAILED it on acceptance2 by 0.0016.  Same statistic, same instability.
  * Of every negative on every split, exactly two were caught by that tier
    ALONE: A01 rot_x 2 deg on development (it escapes on both acceptance
    sets anyway) and A07 frozen72 on acceptance2 (the coin flip above).
    Every 2 mm offset, on every split, is also caught by a mean tier or by
    the IoU worst tier.

Why the statistic is unstable: per-view occlusion-order agreement is a
fraction over that view's interior depth-edge pixels, and the worst view is
the one with the fewest or most grazing edge pixels -- a few hundred, just
above MIN_DEPTH_EDGE_PX -- so its value is noise-dominated by construction.
The gross failure this tier was meant to catch, a flattened interior, is
already a FAIL through the CANDIDATE_MISSING status before any threshold is
read.  The tier therefore adds noise and no detection.

v4 rule, declared before acceptance3 was planned:

  worst tier   silhouette_iou      1 - max(2*(1-P_min), FLOOR)   (as v3)
               silhouette_edge     2*P_max px                    (as v3)
               hole_alpha          min(1, max(2*P_max, FLOOR))   (as v3)
               occlusion_order     REPORT-ONLY (inf)             (changed)
  mean tier    unchanged from v2/v3 (midpoint between P_dense and the
               (1,1,1)/sqrt(3) 2 mm offset on development)

acceptance3 is planned after this rule was written, rendered here, and is
the only split below that nothing about v4 has ever been chosen against.
"""
import hashlib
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
from appearance_gsplat_artifact import (  # noqa: E402
    COLOR_DIRECT_RGB, colors_for_rasterization, file_sha256, load_gsplat_npz)
from appearance_gsplat_adapter import (  # noqa: E402
    PROJECTION_MUJOCO_FOVY, camera_spec_to_gsplat)
from appearance_renderer import CameraSpec, FrameStamp  # noqa: E402
from gsplat_renderer import ensure_backend, place_gaussians  # noqa: E402

RUN = Path("/root/stage1a_run")
OUT = Path("/root/f06_v4")
OUT.mkdir(exist_ok=True)
GATE_MODULE = Path("/root/ConvexWarp-MJ/pipeline/appearance/appearance_geometry_gate.py")
DIAG = {a["asset_id"]: a["bbox_diag_m"] for a in
        json.loads((RUN / "import_report.json").read_text())["assets"]}
V1 = json.loads(Path("/root/geom_gate/gates_geometry.json").read_text())
V3 = json.loads(Path("/root/f06_v3/gates_geometry_v3.json").read_text())
DEV = "cuda"
ensure_backend()

# ------------------------------------------------------------- declared --
FLOOR = 0.05
ACC3 = {"n": 24, "phase_deg": 149.0, "step_deg": 113.0, "polar_offset": 0.75,
        "base_index": 6000}

ASSETS = ("A01", "A04", "A07")
SPLITS = ("development", "acceptance", "acceptance2", "acceptance3")
FRESH = "acceptance3"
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


def plan_split(asset, split, spec):
    centre, base_r = asset_centre(asset)
    n = spec["n"]
    cams = []
    for i in range(n):
        t = (i + spec["polar_offset"]) / n
        polar = 15.0 + 100.0 * t
        az = (spec["phase_deg"] + i * spec["step_deg"]) % 360.0
        radius = base_r * (0.70 if i % 2 else 1.35)
        pr, azr = math.radians(polar), math.radians(az)
        eye = centre + radius * np.array(
            [math.sin(pr) * math.cos(azr), math.sin(pr) * math.sin(azr), math.cos(pr)])
        cams.append({
            "camera_index": spec["base_index"] + i, "split": split,
            "tag": "%s_polar%.1f_az%.1f_r%.2f" % (split, polar, az, 0.70 if i % 2 else 1.35),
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
    path = RUN / ("camera_%s_%s.json" % (split, asset))
    path.write_text(json.dumps({
        "schema": "stage1a_camera_plan_v1", "convention": plan.CONVENTION,
        "split": split, "count": len(cams),
        "note": ("third F06 acceptance set, planned AFTER the v4 rule was written and "
                 "never used to choose anything; same envelope as development and the "
                 "other acceptance sets (polar 15-115 deg, shells 0.70x/1.35x), azimuth "
                 "phase %.0f deg step %.0f deg, polar offset %.2f" % (
                     spec["phase_deg"], spec["step_deg"], spec["polar_offset"])),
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
def fit_thresholds_v4(P, N):
    mid = lambda a, b: r4((a + b) / 2.0)  # noqa: E731
    deficit = lambda pmin: max(2.0 * (1.0 - pmin), FLOOR)  # noqa: E731
    thr = {
        # --- worst tier: gross failure only, floored, not fitted to any negative
        "silhouette_iou_min": r4(1.0 - deficit(P["silhouette_iou_min"])),
        "silhouette_edge_p95_px_max": r4(2.0 * P["silhouette_edge_p95_px_max"]),
        "occlusion_order_agreement_min": float("inf"),      # report-only (v4)
        "depth_edge_p95_px_max": float("inf"),
        "depth_edge_views_min": 8,
        # --- mean tier: the 2 mm requirement, midpoint rule as in v1/v2/v3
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
    cams, centre = plan_split(asset, FRESH, ACC3)
    secs = render_gt(asset, cams, centre, conv, FRESH)
    d3 = view_dirs(asset, FRESH)
    separation[asset] = {"render_seconds": round(secs, 1)}
    for other in ("development", "acceptance", "acceptance2", "test"):
        separation[asset]["min_deg_to_" + other] = round(
            min_separation_deg(d3, view_dirs(asset, other)), 2)
    print("%s %s: %d views rendered in %.1f s; nearest existing view: %s" % (
        FRESH, asset, len(cams), secs,
        {k[len("min_deg_to_"):]: v for k, v in separation[asset].items()
         if k.startswith("min_deg_to_")}), flush=True)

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
(OUT / "f06_scores_v4.json").write_text(json.dumps(jsonable(scores), indent=1))

# ------------------------------------------------- 3. fit on development --
thresholds = {a: fit_thresholds_v4(scores["development"][a]["P_dense"],
                                   scores["development"][a][FIT_NEG]) for a in ASSETS}


def failed(res):
    return sorted(k for k, v in res["subgates"].items() if v["verdict"] == "FAIL")


TIERS = [("silhouette_iou_min", "silhouette_iou_min", "below"),
         ("silhouette_iou_mean_min", "silhouette_iou_mean", "below"),
         ("occlusion_order_agreement_min", "occlusion_order_agreement_min", "below"),
         ("occlusion_order_agreement_mean_min", "occlusion_order_agreement_mean", "below"),
         ("hole_alpha_p95_max", "hole_alpha_p95_max", "above"),
         ("hole_alpha_p95_mean_max", "hole_alpha_p95_mean", "above"),
         ("silhouette_edge_p95_px_max", "silhouette_edge_p95_px_max", "above")]
verdicts, attribution, margins = {}, {}, {}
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

# cross-set variation of the correct face: worst view vs mean, side by side
variation = {}
for asset in ASSETS:
    variation[asset] = {}
    for k in ("silhouette_iou_min", "silhouette_iou_mean",
              "occlusion_order_agreement_min", "occlusion_order_agreement_mean",
              "hole_alpha_p95_max", "hole_alpha_p95_mean"):
        vals = {s: scores[s][asset]["P_dense"][k] for s in SPLITS}
        same = [v for v in vals.values() if v is not None and np.isfinite(v)]
        variation[asset][k] = jsonable({
            **vals, "range_over_4_sets": (r4(max(same) - min(same)) if same else None)})

# ------------------------------------------------------------- 4. freeze --
code_md5 = hashlib.md5(GATE_MODULE.read_bytes()).hexdigest()
frozen = {
    "schema": "stage1a_geometry_gates_v4",
    "supersedes": V3["schema"],
    "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "requirement": "reject a 2 mm rigid offset of the rendering face",
    "aggregation": {
        "mean_tier": V3["aggregation"]["mean_tier"],
        "worst_tier": ("worst single view; gross-failure check only, NOT fitted to any "
                       "negative: silhouette_iou 1-max(2(1-P_min), FLOOR), silhouette_edge "
                       "2*P_max px, hole_alpha min(1, max(2*P_max, FLOOR)); "
                       "occlusion_order_agreement worst view is REPORT-ONLY"),
        "why": V3["aggregation"]["why"],
        "why_floor": V3["aggregation"]["why_floor"],
        "why_order_worst_is_report_only": (
            "v3 on acceptance2: A01's correct face was rejected by order_min (-0.0105); "
            "its worst-view order over three equally hard disjoint sets is "
            "0.914/0.886/0.818 (spread 0.10) while its mean moves 0.017.  A07's frozen72 "
            "passed that tier on two sets and failed it on the third by 0.0016.  The "
            "per-view fraction is computed over a few hundred interior edge pixels on "
            "the worst view and is noise-dominated; the gross failure it targeted -- a "
            "flattened interior -- is already a FAIL through CANDIDATE_MISSING.  Every "
            "2 mm offset on every split was also caught by a mean tier or the IoU worst "
            "tier; only A01 rot_x (development) and A07 frozen72 (acceptance2) depended "
            "on it alone."),
    },
    "report_only": {**V3["report_only"],
                    "occlusion_order_agreement_min": "worst view unstable across view "
                                                     "sets; see why_order_worst_is_report_only"},
    "fitted_on": "development (32 views/asset, indices 3000+)",
    "verified_on": [
        "acceptance (24 views, indices 2000+; looked at under v2 and v3)",
        "acceptance2 (24 views, indices 5000+; looked at under v3 -- the v4 rule was "
        "chosen after seeing it)",
        "acceptance3 (24 views, indices 6000+; planned after the v4 rule was written; "
        "the clean holdout for v4)"],
    "thresholds_per_asset": {a: jsonable(thresholds[a]) for a in ASSETS},
    "thresholds_changed_from_v3": {
        a: {k: {"v3": V3["thresholds_per_asset"][a].get(k), "v4": jsonable(thresholds[a][k])}
            for k in thresholds[a]
            if jsonable(thresholds[a][k]) != V3["thresholds_per_asset"][a].get(k)}
        for a in ASSETS},
    "provenance": {**provenance, "gate_module_md5": code_md5,
                   "code_commit": "main 00bbb24 (gate module unchanged since; identified "
                                  "by gate_module_md5)",
                   "fit_negative": FIT_NEG, "floor": FLOOR, "acceptance3_plan": ACC3,
                   "acceptance3_view_separation_deg": separation,
                   "conditions": [c[0] for c in CONDITIONS]},
    "calibration": {a: {n: jsonable(scores["development"][a][n]) for n in
                        ("P_dense", FIT_NEG, "N_frozen72")} for a in ASSETS},
    "positive_variation_across_sets": variation,
    "verdicts": jsonable(verdicts),
    "failed_subgates": attribution,
    "margins": jsonable(margins),
    "summary": jsonable(summaries),
}
(OUT / "gates_geometry_v4.json").write_text(json.dumps(frozen, indent=2))

# ------------------------------------------------------------- 5. report --
print()
print("thresholds changed from v3:")
for a in ASSETS:
    print("  %s %s" % (a, frozen["thresholds_changed_from_v3"][a] or "none"))
print()
print("correct face across the four same-envelope sets: worst view vs mean")
for a in ASSETS:
    for k, v in variation[a].items():
        if v["development"] is None:
            continue
        print("  %s %-32s " % (a, k) + "  ".join("%s %.4f" % (s[:4], v[s]) for s in SPLITS)
              + "  | range %.4f" % v["range_over_4_sets"])
print()
short = lambda x: x.replace("silhouette_", "sil_").replace(  # noqa: E731
    "occlusion_order_agreement", "order").replace("hole_alpha_p95", "hole")
for asset in ASSETS:
    print("=== %s ===" % asset, flush=True)
    for split in SPLITS:
        s = summaries[split][asset]
        print("  %-12s positive %s (tightest %s %+.4f) | false accepts 2mm %s | "
              "frozen72 %s | other negatives passing %s" % (
                  split, s["positive"], short(s["positive_min_margin"][0]),
                  s["positive_min_margin"][1], s["false_accepts_2mm"] or "none",
                  s["frozen72"],
                  [n for n in s["negatives_passing"]
                   if n not in s["false_accepts_2mm"] and n != "N_frozen72"] or "none"),
              flush=True)
    for name, _, _ in CONDITIONS:
        print("      %-18s " % name + "  ".join(
            "%s %-5s %s" % (sp[:4] + sp[-1:] if sp.startswith("acceptance") else sp[:4],
                            verdicts[sp][asset][name],
                            ",".join(short(x) for x in attribution[sp][asset][name]))
            for sp in SPLITS), flush=True)
    print(flush=True)
print("total %.0f s; wrote %s" % (time.time() - t_all, OUT))
