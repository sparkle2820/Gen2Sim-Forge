"""Calibrate the silhouette / depth-edge / occlusion gate against real faces.

Discipline, stated before any number is produced: thresholds are set from a
REQUIREMENT -- what misalignment the gate must catch -- and then existing
artifacts are measured against them.  Thresholds are never loosened to make a
current artifact pass; if an artifact fails, that is a finding about the
artifact, not a reason to move the line.

The requirement: a dual-face asset exists so the rendering face and the physics
face are the same object in one frame.  A 2 mm rigid offset is about the
tolerance of a grasp, so 2 mm is the misalignment the gate must reject.

Conditions per asset:
  P_dense       300-view fit, the best rendering face this line can currently
                produce (S3 round: +2.7 to +4.0 dB over the frozen fit)
  N_frozen72    the shipped 72-view artifact -- not a synthetic negative but a
                real one, and whether it passes is itself the question
  N_shift_*     P_dense translated by 0.5 / 1 / 2 / 5 mm
  N_scale_*     P_dense scaled by 1.005 / 1.01 / 1.02 / 1.05
  N_rot_*       P_dense rotated about the object's Z by 0.5 / 1 / 2 / 5 deg

The sweep exists to locate each metric's DETECTION FLOOR, so the thresholds can
be justified by measurement instead of taste.
"""
import json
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
import stage1a_gs_r0 as gs  # noqa: E402
from appearance_gsplat_artifact import file_sha256, load_gsplat_npz_v1  # noqa: E402
from appearance_geometry_gate import aggregate, evaluate_view  # noqa: E402

RUN = Path("/root/stage1a_run")
OUT = Path("/root/geom_gate")
OUT.mkdir(exist_ok=True)
DEV = gs.DEVICE
gs.ensure_gsplat_cuda()
ASSETS = ("A04", "A01", "A07")
DIAG = {a["asset_id"]: a["bbox_diag_m"] for a in
        json.loads((RUN / "import_report.json").read_text())["assets"]
        if "bbox_diag_m" in a}


def load_dense_images(asset):
    payload = json.loads((RUN / ("camera_traindense_%s.json" % asset)).read_text())
    d = RUN / "conditioning_dense" / asset / "orig"
    out = []
    for cam in payload["cameras"]:
        name = "cam%03d" % cam["camera_index"]
        img = np.asarray(Image.open(d / "rgb" / (name + ".png")), dtype=np.float32) / 255.0
        if img.shape[2] == 4:
            img = img[:, :, :3]
        m = np.asarray(Image.open(d / "mask" / (name + ".png"))) > 127
        out.append(img * m[..., None])
    return out


def train_dense(asset, iters):
    _, cams = gs.load_camera_inputs(RUN, asset, "traindense")
    imgs = load_dense_images(asset)
    pts, colors = gs.init_points_from_depth(RUN, asset, 150000)
    n = pts.shape[0]
    diag = 0.2
    params = [
        pts.clone().requires_grad_(True),
        torch.tensor([1.0, 0.0, 0.0, 0.0], device=DEV).repeat(n, 1).requires_grad_(True),
        torch.log(torch.full((n, 3), diag / (n ** 0.5) * 2.0, device=DEV)).requires_grad_(True),
        torch.logit(torch.full((n,), 0.7, device=DEV)).requires_grad_(True),
        colors.clone().requires_grad_(True),
    ]
    opt = torch.optim.Adam([
        {"params": params[0], "lr": 1.6e-4 * diag}, {"params": params[1], "lr": 1e-3},
        {"params": params[2], "lr": 5e-3}, {"params": params[3], "lr": 5e-2},
        {"params": params[4], "lr": 2.5e-3},
    ])
    gt = [torch.tensor(i, device=DEV) for i in imgs]
    for it in range(iters):
        k = it % len(gt)
        loss = torch.nn.functional.l1_loss(gs.render_gsplat(params, [cams[k]])[0], gt[k])
        loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
    return {
        "means": params[0].detach().cpu().numpy().astype(np.float32),
        "quats": torch.nn.functional.normalize(params[1].detach(), dim=-1).cpu().numpy().astype(np.float32),
        "scales": torch.exp(params[2].detach()).cpu().numpy().astype(np.float32),
        "opac": torch.sigmoid(params[3].detach()).cpu().numpy().astype(np.float32),
        "rgb": params[4].detach().cpu().numpy().astype(np.float32),
    }


def load_artifact(asset):
    p = RUN / "compile_outputs" / asset / "gs_r0.npz"
    a = load_gsplat_npz_v1(p, expected_sha256=file_sha256(p))
    return {"means": a.means_splat_m, "quats": a.quats_wxyz, "scales": a.scales_m,
            "opac": a.opacities, "rgb": a.sh_coefficients[:, 0, :]}


def qmul(a, b):
    """Hamilton product, wxyz, broadcasting a over b."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    return np.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], axis=1).astype(np.float32)


def perturb(g, kind, amount):
    """Rigid or similarity perturbation of the rendering face only."""
    out = {k: v.copy() for k, v in g.items()}
    centre = g["means"].mean(axis=0)
    if kind == "shift":
        out["means"] = g["means"] + (amount / np.sqrt(3.0)).astype(np.float32)
    elif kind == "scale":
        out["means"] = (centre + (g["means"] - centre) * amount).astype(np.float32)
        out["scales"] = (g["scales"] * amount).astype(np.float32)
    elif kind == "rot":
        t = np.radians(amount)
        c, s = np.cos(t), np.sin(t)
        R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        out["means"] = (centre + (g["means"] - centre) @ R.T).astype(np.float32)
        out["quats"] = qmul(np.array([np.cos(t / 2), 0.0, 0.0, np.sin(t / 2)]), g["quats"])
    else:
        raise ValueError(kind)
    return out


def render_geometry(g, cams):
    """Alpha and expected depth at each camera, on the CPU as numpy."""
    from gsplat import rasterization
    means = torch.tensor(np.ascontiguousarray(g["means"]), device=DEV)
    quats = torch.tensor(np.ascontiguousarray(g["quats"]), device=DEV)
    scales = torch.tensor(np.ascontiguousarray(g["scales"]), device=DEV)
    opac = torch.tensor(np.ascontiguousarray(g["opac"]), device=DEV)
    rgb = torch.tensor(np.ascontiguousarray(g["rgb"]), device=DEV)
    viewmats = torch.stack([torch.tensor(np.asarray(c.viewmat_world_to_camera),
                                         dtype=torch.float32) for c in cams]).to(DEV)
    Ks = torch.stack([torch.tensor(np.asarray(c.K), dtype=torch.float32)
                      for c in cams]).to(DEV)
    with torch.no_grad():
        out, alphas, _ = rasterization(
            means, quats, scales, opac, rgb, viewmats, Ks,
            cams[0].width, cams[0].height, near_plane=0.01, far_plane=10.0,
            render_mode="RGB+ED")
    return (alphas[..., 0].cpu().numpy(), out[..., 3].cpu().numpy())


def mesh_views(asset):
    payload = json.loads((RUN / ("camera_test_%s.json" % asset)).read_text())["cameras"]
    d = RUN / "conditioning" / asset / "orig"
    masks, depths = [], []
    for cam in payload:
        name = "cam%03d" % cam["camera_index"]
        masks.append(np.asarray(Image.open(d / "mask" / (name + ".png"))) > 127)
        depths.append(np.load(d / "depth" / (name + ".npy")))
    return masks, depths


CONDITIONS = ([("P_dense", None, None), ("N_frozen72", None, None)]
              + [("N_shift_%gmm" % a, "shift", a / 1000.0) for a in (0.5, 1, 2, 5)]
              + [("N_scale_%g%%" % (a * 100), "scale", 1.0 + a) for a in (0.005, 0.01, 0.02, 0.05)]
              + [("N_rot_%gdeg" % a, "rot", a) for a in (0.5, 1, 2, 5)])

results = {}
for asset in ASSETS:
    t0 = time.time()
    cache = OUT / ("gs_dense_%s.npz" % asset)
    if cache.exists():
        dense = dict(np.load(cache))
    else:
        dense = train_dense(asset, int(round(2000 * 300 / 72)))
        np.savez(cache, **dense)
    frozen = load_artifact(asset)
    _, cams = gs.load_camera_inputs(RUN, asset, "test")
    masks, depths = mesh_views(asset)
    scale_m = DIAG[asset]
    print("=== %s  (bbox diag %.4f m, %d test views, dense fit %.0f s) ===" % (
        asset, scale_m, len(cams), time.time() - t0), flush=True)
    print("  %-16s %9s %10s %11s %10s %10s" % (
        "condition", "IoU min", "sil p95", "dedge p95", "hole a95", "order min"), flush=True)

    rows = {}
    for name, kind, amount in CONDITIONS:
        g = frozen if name == "N_frozen72" else (
            dense if kind is None else perturb(dense, kind, amount))
        alpha, depth = render_geometry(g, cams)
        views = [evaluate_view(alpha[i], depth[i], masks[i], depths[i], scale_m)
                 for i in range(len(cams))]
        agg = aggregate(views)
        rows[name] = agg
        print("  %-16s %9.4f %10.3f %11.3f %10.4f %10.4f" % (
            name, agg["silhouette_iou_min"], agg["silhouette_edge_p95_px_max"],
            agg["depth_edge_p95_px_max"], agg["hole_alpha_p95_max"],
            agg["occlusion_order_agreement_min"]), flush=True)
    results[asset] = {"bbox_diag_m": scale_m, "conditions": rows}
    print(flush=True)
    Path("/root/geom_gate/calibration.json").write_text(json.dumps(results, indent=2))

print("wrote /root/geom_gate/calibration.json", flush=True)
