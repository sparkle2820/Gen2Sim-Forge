"""F06, closure: re-freeze the geometry gate with a two-tier aggregation.

What w2d established (results/gen2sim2real_s1/w2d-*/decision.md): a 2 mm rigid
offset degrades almost every view a little and no view a lot, and the worst
view over a wide distribution is decided by the hardest geometry, which is
about as hard for a correct face as for a displaced one.  A worst-only gate
fitted to 2 mm is therefore a coin flip once the views get harder -- 100%
false rejects with the frozen thresholds, false accepts after refitting.

The fix is a second tier.  ``judge`` now reads, per metric, a worst-view
threshold AND a cross-view-mean threshold, and each is fitted to the failure
shape it can actually see:

  MEAN tier   the 2 mm requirement.  Midpoint between the correct face's mean
              and the (1,1,1)/sqrt(3) 2 mm offset's mean, on the DEVELOPMENT
              split -- the same rule and the same perturbation as the v1
              freeze, applied to the statistic that carries the signal.

  WORST tier  a gross-failure check only.  The worst view may be at most
              twice as far from perfect as the correct face's own worst
              development view: IoU/order  1 - 2*(1 - P_min),
              edge  2*P_max,  hole alpha  min(1, 2*P_max).  This is the
              convention the v1 file already used for silhouette_edge,
              applied uniformly; it is not fitted to any negative.

Everything is fitted on the development split and verified ONCE on the
acceptance split.  Both splits are scored for every condition so the numbers
behind the verdicts are in the JSON, not just the verdicts.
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
from appearance_geometry_gate import (  # noqa: E402
    GATED_METRICS, TIER_KEYS, WORSE_WHEN, aggregate, evaluate_view, judge)
from appearance_gsplat_artifact import (  # noqa: E402
    COLOR_DIRECT_RGB, colors_for_rasterization, file_sha256, load_gsplat_npz)
from appearance_gsplat_adapter import (  # noqa: E402
    PROJECTION_MUJOCO_FOVY, camera_spec_to_gsplat)
from appearance_renderer import CameraSpec, FrameStamp  # noqa: E402
from gsplat_renderer import ensure_backend, place_gaussians  # noqa: E402

RUN = Path("/root/stage1a_run")
OUT = Path("/root/f06_close")
OUT.mkdir(exist_ok=True)
GATE_MODULE = Path("/root/ConvexWarp-MJ/pipeline/appearance/appearance_geometry_gate.py")
DIAG = {a["asset_id"]: a["bbox_diag_m"] for a in
        json.loads((RUN / "import_report.json").read_text())["assets"]}
V1 = json.loads(Path("/root/geom_gate/gates_geometry.json").read_text())
DEV = "cuda"
ensure_backend()

ASSETS = ("A01", "A04", "A07")
SPLITS = ("development", "acceptance")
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
def fit_thresholds(P, N):
    """The v2 rule, from development-split aggregates only.

    P: aggregate of the correct face.  N: aggregate of the 2 mm (1,1,1)
    offset.  Returns a thresholds dict for ``judge``.
    """
    mid = lambda a, b: r4((a + b) / 2.0)  # noqa: E731
    thr = {
        # --- worst tier: gross failure only, not fitted to any negative
        "silhouette_iou_min": r4(1.0 - 2.0 * (1.0 - P["silhouette_iou_min"])),
        "silhouette_edge_p95_px_max": r4(2.0 * P["silhouette_edge_p95_px_max"]),
        "occlusion_order_agreement_min": r4(
            1.0 - 2.0 * (1.0 - P["occlusion_order_agreement_min"])),
        "depth_edge_p95_px_max": float("inf"),
        "depth_edge_views_min": 8,
        # --- mean tier: the 2 mm requirement, midpoint rule as in v1
        "silhouette_iou_mean_min": mid(P["silhouette_iou_mean"], N["silhouette_iou_mean"]),
        "occlusion_order_agreement_mean_min": mid(P["occlusion_order_agreement_mean"],
                                                  N["occlusion_order_agreement_mean"]),
    }
    if P["views_with_holes"] and np.isfinite(P["hole_alpha_p95_max"]):
        thr["hole_alpha_p95_max"] = r4(min(1.0, 2.0 * P["hole_alpha_p95_max"]))
        thr["hole_alpha_p95_mean_max"] = mid(P["hole_alpha_p95_mean"], N["hole_alpha_p95_mean"])
    else:
        thr["hole_alpha_p95_max"] = float("inf")
    return thr


# ------------------------------------------------------------------ scoring --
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
(OUT / "f06_scores_v2.json").write_text(json.dumps(jsonable(scores), indent=1))

# ------------------------------------------------------- fit on development --
thresholds = {a: fit_thresholds(scores["development"][a]["P_dense"],
                                scores["development"][a][FIT_NEG]) for a in ASSETS}


def which_tier(res):
    """Which sub-gates failed, for attribution."""
    return sorted(k for k, v in res["subgates"].items() if v["verdict"] == "FAIL")


verdicts, attribution = {}, {}
for split in SPLITS:
    verdicts[split], attribution[split] = {}, {}
    for asset in ASSETS:
        verdicts[split][asset], attribution[split][asset] = {}, {}
        for name, _, _ in CONDITIONS:
            res = judge(scores[split][asset][name], thresholds[asset])
            verdicts[split][asset][name] = res["verdict"]
            attribution[split][asset][name] = which_tier(res)


def summary(split):
    out = {}
    for asset in ASSETS:
        v = verdicts[split][asset]
        negs_2mm = [n for n in v if n.startswith("N_shift_") and n.endswith("_2mm")]
        out[asset] = {
            "positive": v["P_dense"],
            "positive_failures": judge(scores[split][asset]["P_dense"],
                                       thresholds[asset])["failures"],
            "false_reject": v["P_dense"] != "PASS",
            "false_accepts_2mm": [n for n in negs_2mm if v[n] == "PASS"],
            "negatives_passing": [n for n in v if n != "P_dense" and v[n] == "PASS"],
            "frozen72": v["N_frozen72"],
        }
    return out


summaries = {s: summary(s) for s in SPLITS}

# ------------------------------------------------------------------ freeze --
code_md5 = hashlib.md5(GATE_MODULE.read_bytes()).hexdigest()
try:
    commit = subprocess.check_output(["git", "-C", "/root/ConvexWarp-MJ", "rev-parse",
                                      "--short", "HEAD"], text=True).strip()
except Exception:  # noqa: BLE001
    commit = "unknown"
frozen = {
    "schema": "stage1a_geometry_gates_v2",
    "supersedes": V1.get("schema", "stage1a_geometry_gates_v1"),
    "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "requirement": "reject a 2 mm rigid offset of the rendering face",
    "aggregation": {
        "mean_tier": ("cross-view mean of each metric over the measurable views; "
                      "fitted as the midpoint between P_dense and %s on the "
                      "DEVELOPMENT split" % FIT_NEG),
        "worst_tier": ("worst single view; gross-failure check only, NOT fitted to "
                       "any negative: at most twice as far from perfect as P_dense's "
                       "own worst development view (IoU/order 1-2(1-P_min), edge "
                       "2*P_max, hole alpha min(1, 2*P_max))"),
        "why": ("w2d: a 2 mm offset degrades 16-23 of 24 views slightly and no view "
                "much; the worst view is decided by the hardest geometry, which is "
                "as hard for a correct face as for a displaced one"),
    },
    "report_only": {
        "depth_edge_p95_px": V1["report_only"]["depth_edge_p95_px"],
        "silhouette_edge_p95_px_mean": ("silhouette edge does not separate 2 mm "
                                        "(v1 note); worst tier kept as gross check"),
    },
    "fitted_on": "development (32 views/asset, indices 3000+, polar 15-115 deg, "
                 "shells 0.70x/1.35x)",
    "verified_on": "acceptance (24 views/asset, indices 2000+, same envelope, "
                   "disjoint views); verified once, after the fit",
    "thresholds_per_asset": {a: jsonable(thresholds[a]) for a in ASSETS},
    "provenance": {**provenance, "gate_module_md5": code_md5, "code_commit": commit,
                   "fit_negative": FIT_NEG, "conditions": [c[0] for c in CONDITIONS]},
    "calibration": {a: {n: jsonable(scores["development"][a][n]) for n in
                        ("P_dense", FIT_NEG, "N_frozen72")} for a in ASSETS},
    "verdicts": jsonable(verdicts),
    "failed_subgates": attribution,
    "summary": jsonable(summaries),
}
(OUT / "gates_geometry_v2.json").write_text(json.dumps(frozen, indent=2))

# ------------------------------------------------------------------ report --
for asset in ASSETS:
    t = thresholds[asset]
    print("=== %s ===" % asset, flush=True)
    print("  thresholds  IoU min %.4f | IoU mean min %.4f | order min %.4f | "
          "order mean min %.4f | hole max %s | hole mean max %s" % (
              t["silhouette_iou_min"], t["silhouette_iou_mean_min"],
              t["occlusion_order_agreement_min"], t["occlusion_order_agreement_mean_min"],
              t["hole_alpha_p95_max"], t.get("hole_alpha_p95_mean_max", "-")), flush=True)
    for split in SPLITS:
        P = scores[split][asset]["P_dense"]
        N = scores[split][asset][FIT_NEG]
        print("  %-12s P IoU mean %.4f min %.4f | N111 IoU mean %.4f min %.4f" % (
            split, P["silhouette_iou_mean"], P["silhouette_iou_min"],
            N["silhouette_iou_mean"], N["silhouette_iou_min"]), flush=True)
        s = summaries[split][asset]
        print("  %-12s positive %s%s | false accepts 2mm %s | other negatives passing %s"
              % (split, s["positive"],
                 "" if not s["positive_failures"] else " <- " + "; ".join(
                     s["positive_failures"])[:70],
                 s["false_accepts_2mm"] or "none",
                 [n for n in s["negatives_passing"]
                  if n not in s["false_accepts_2mm"]] or "none"), flush=True)
        for name, _, _ in CONDITIONS:
            print("      %-18s %-6s %s" % (name, verdicts[split][asset][name],
                                          ",".join(attribution[split][asset][name])),
                  flush=True)
    print(flush=True)
print("total %.0f s; wrote %s and %s" % (time.time() - t_all, OUT / "f06_scores_v2.json",
                                         OUT / "gates_geometry_v2.json"))
