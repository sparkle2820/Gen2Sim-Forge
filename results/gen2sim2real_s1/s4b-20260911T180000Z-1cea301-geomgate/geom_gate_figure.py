"""Show what the geometry gate sees: physics face vs rendering face.

One row per asset.  The worst-scoring test view is chosen, because the gate is
a worst-case promise and an average view would not show what it rejects.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy import ndimage

sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline")
sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline/appearance")
import _modpath  # noqa: F401
_modpath.setup()
import stage1a_gs_r0 as gs  # noqa: E402
from appearance_gsplat_artifact import file_sha256, load_gsplat_npz_v1  # noqa: E402
from appearance_geometry_gate import (  # noqa: E402
    evaluate_view, judged_hole_mask, outer_contour)

RUN = Path("/root/stage1a_run")
DEV = gs.DEVICE
gs.ensure_gsplat_cuda()
DIAG = {a["asset_id"]: a["bbox_diag_m"] for a in
        json.loads((RUN / "import_report.json").read_text())["assets"]}
GATES = json.loads(Path("/root/geom_gate/gates_geometry.json").read_text())
TILE = 512


def render(g, cams):
    from gsplat import rasterization
    t = lambda k: torch.tensor(np.ascontiguousarray(g[k]), device=DEV)  # noqa: E731
    viewmats = torch.stack([torch.tensor(np.asarray(c.viewmat_world_to_camera),
                                         dtype=torch.float32) for c in cams]).to(DEV)
    Ks = torch.stack([torch.tensor(np.asarray(c.K), dtype=torch.float32) for c in cams]).to(DEV)
    with torch.no_grad():
        out, alphas, _ = rasterization(
            t("means"), t("quats"), t("scales"), t("opac"), t("rgb"), viewmats, Ks,
            cams[0].width, cams[0].height, near_plane=0.01, far_plane=10.0,
            render_mode="RGB+ED")
    return alphas[..., 0].cpu().numpy(), out[..., 3].cpu().numpy()


def crop_box(mask, pad=0.20):
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return 0, 0, mask.shape[1], mask.shape[0]
    cy, cx = (ys.min() + ys.max()) / 2.0, (xs.min() + xs.max()) / 2.0
    half = max(ys.ptp(), xs.ptp()) * (0.5 + pad)
    h, w = mask.shape
    half = min(max(half, 24), cy, cx, h - cy, w - cx)
    return int(cx - half), int(cy - half), int(cx + half), int(cy + half)


def crop(a, b):
    return a[b[1]:b[3], b[0]:b[2]]


def tile(arr, lines, colour=(255, 255, 255)):
    img = Image.fromarray(arr).resize((TILE, TILE), Image.NEAREST)
    d = ImageDraw.Draw(img)
    for i, t in enumerate(lines):
        d.text((9, 8 + 15 * i), t, fill=(0, 0, 0))
        d.text((8, 7 + 15 * i), t, fill=colour)
    return img


def banner(w, lines):
    img = Image.new("RGB", (w, 10 + 16 * len(lines)), (16, 16, 18))
    d = ImageDraw.Draw(img)
    for i, t in enumerate(lines):
        d.text((10, 5 + 16 * i), t, fill=(235, 235, 240))
    return img


rows = []
for asset in ("A04", "A01", "A07"):
    scale_m = DIAG[asset]
    thr = GATES["thresholds_per_asset"][asset]
    _, cams = gs.load_camera_inputs(RUN, asset, "test")
    payload = json.loads((RUN / ("camera_test_%s.json" % asset)).read_text())["cameras"]
    d = RUN / "conditioning" / asset / "orig"
    masks = [np.asarray(Image.open(d / "mask" / ("cam%03d.png" % c["camera_index"]))) > 127
             for c in payload]
    depths = [np.load(d / "depth" / ("cam%03d.npy" % c["camera_index"])) for c in payload]

    dense = dict(np.load("/root/geom_gate/gs_dense_%s.npz" % asset))
    p = RUN / "compile_outputs" / asset / "gs_r0.npz"
    a = load_gsplat_npz_v1(p, expected_sha256=file_sha256(p))
    frozen = {"means": a.means_splat_m, "quats": a.quats_wxyz, "scales": a.scales_m,
              "opac": a.opacities, "rgb": a.sh_coefficients[:, 0, :]}

    ad, dd = render(dense, cams)
    af, df = render(frozen, cams)
    # the view where the shipped artifact is worst -- what the gate rejects on
    ious = [evaluate_view(af[i], df[i], masks[i], depths[i], scale_m)["silhouette_iou"]
            for i in range(len(cams))]
    v = int(np.nanargmin(ious))
    md, mk = depths[v], masks[v]
    box = crop_box(mk)
    mdense = evaluate_view(ad[v], dd[v], mk, md, scale_m)
    mfroz = evaluate_view(af[v], df[v], mk, md, scale_m)

    def overlay(alpha):
        """Mesh outline in green over the GS silhouette; disagreement in red."""
        gsm = alpha >= 0.5
        base = np.zeros(mk.shape + (3,), np.uint8)
        base[gsm] = (70, 70, 78)
        base[gsm & ~ndimage.binary_fill_holes(mk)] = (235, 60, 60)   # GS outside the object
        base[ndimage.binary_fill_holes(mk) & ~gsm] = (60, 110, 235)  # object with no GS
        base[outer_contour(mk)] = (90, 235, 110)
        holes = judged_hole_mask(mk)
        if holes.any():
            base[holes & gsm] = (255, 190, 40)                        # hole filled in
        return base

    row = Image.new("RGB", (TILE * 4, TILE), (16, 16, 18))
    for k, (arr, lines) in enumerate([
        (np.where(mk, (np.clip((md - np.nanmin(md[mk])) /
                               max(np.ptp(md[mk]), 1e-6), 0, 1) * 200 + 40), 0
                  ).astype(np.uint8)[..., None].repeat(3, 2),
         ["physics face", "mesh depth + silhouette", "%s  test view %d" % (asset, v)]),
        (overlay(ad[v]), ["rendering face: 300-view (gate PASS)",
                          "IoU %.4f  (>= %.4f)" % (mdense["silhouette_iou"],
                                                   thr["silhouette_iou_min"]),
                          "order %.4f  (>= %.4f)" % (mdense["occlusion_order_agreement"],
                                                     thr["occlusion_order_agreement_min"])]),
        (overlay(af[v]), ["rendering face: shipped 72-view (gate FAIL)",
                          "IoU %.4f  (>= %.4f)" % (mfroz["silhouette_iou"],
                                                   thr["silhouette_iou_min"]),
                          "order %.4f  (>= %.4f)" % (mfroz["occlusion_order_agreement"],
                                                     thr["occlusion_order_agreement_min"])]),
        (np.stack([np.where(mk, np.clip(np.abs(dd[v] - md) / (0.05 * scale_m), 0, 1), 0) * 255,
                   np.zeros_like(md),
                   np.where(mk, np.clip(np.abs(df[v] - md) / (0.05 * scale_m), 0, 1), 0) * 255],
                  axis=-1).astype(np.uint8),
         ["depth error INSIDE the silhouette", "red = 300-view   blue = shipped 72-view",
          "black outside: the mesh has no depth there"]),
    ]):
        row.paste(tile(crop(arr, box), lines), (k * TILE, 0))
    rows.append(row)

sheet = Image.new("RGB", (TILE * 4, TILE * 3 + 58), (16, 16, 18))
sheet.paste(banner(TILE * 4, [
    "Geometry gate: does what the policy SEES sit where what it TOUCHES is?",
    "green = mesh outline   red = GS outside the object   blue = object with no GS   "
    "yellow = through-hole filled in",
    "worst test view per asset; the PASS/FAIL verdict is over all 32 views, "
    "so a single view can look better than the verdict"]), (0, 0))
for i, r in enumerate(rows):
    sheet.paste(r, (0, 58 + i * TILE))
sheet.save("/root/geom_gate/geometry_gate_overview.png")
print("wrote /root/geom_gate/geometry_gate_overview.png")
