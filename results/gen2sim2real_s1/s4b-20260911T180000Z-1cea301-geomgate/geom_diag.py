"""Why does the POSITIVE control fail three of five metrics?

Either the best rendering face this line can build really is that wrong, or the
metrics measure something other than what they claim.  Three specific
hypotheses, each with a decisive check:

H1  The GS fills the mug's handle hole with BLACK gaussians.  Training
    composites ground truth onto black and scores L1 on RGB alone, so
    "transparent" and "opaque black" are indistinguishable to the loss.  If so,
    alpha inside the hole is high AND the rendered colour there is ~black --
    a real defect, invisible to PSNR, which is exactly what a geometry gate is
    for.
H2  The silhouette chamfer p95 is dominated by isolated floater blobs far from
    the outline, not by outline error -- which would make it a floater detector
    wearing a silhouette detector's name.
H3  The GS interior depth-edge map is noise, so its chamfer saturates and
    carries no signal.  Check the edge pixel counts on both sides, and whether
    restricting to high alpha and median-smoothing recovers a usable map.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline")
sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline/appearance")
import _modpath  # noqa: F401
_modpath.setup()
import stage1a_gs_r0 as gs  # noqa: E402
from appearance_geometry_gate import (  # noqa: E402
    chamfer_p95_px, edge_map, interior_depth_edges, through_hole_mask)

RUN = Path("/root/stage1a_run")
gs.ensure_gsplat_cuda()
DEV = gs.DEVICE
DIAG = {a["asset_id"]: a["bbox_diag_m"] for a in
        json.loads((RUN / "import_report.json").read_text())["assets"]}


def render(asset, cams):
    from gsplat import rasterization
    g = np.load("/root/geom_gate/gs_dense_%s.npz" % asset)
    t = lambda k: torch.tensor(np.ascontiguousarray(g[k]), device=DEV)  # noqa: E731
    viewmats = torch.stack([torch.tensor(np.asarray(c.viewmat_world_to_camera),
                                         dtype=torch.float32) for c in cams]).to(DEV)
    Ks = torch.stack([torch.tensor(np.asarray(c.K), dtype=torch.float32) for c in cams]).to(DEV)
    with torch.no_grad():
        out, alphas, _ = rasterization(
            t("means"), t("quats"), t("scales"), t("opac"), t("rgb"), viewmats, Ks,
            cams[0].width, cams[0].height, near_plane=0.01, far_plane=10.0,
            render_mode="RGB+ED")
    return (out[..., :3].cpu().numpy(), alphas[..., 0].cpu().numpy(),
            out[..., 3].cpu().numpy())


asset = "A04"
scale_m = DIAG[asset]
_, cams = gs.load_camera_inputs(RUN, asset, "test")
payload = json.loads((RUN / ("camera_test_%s.json" % asset)).read_text())["cameras"]
d = RUN / "conditioning" / asset / "orig"
masks = [np.asarray(Image.open(d / "mask" / ("cam%03d.png" % c["camera_index"]))) > 127
         for c in payload]
depths = [np.load(d / "depth" / ("cam%03d.npy" % c["camera_index"])) for c in payload]
rgb, alpha, gdepth = render(asset, cams)

print("=== H1: is the handle hole filled with black? ===")
for i in range(len(cams)):
    holes = through_hole_mask(masks[i])
    if holes.sum() < 30:
        continue
    a_in = alpha[i][holes]
    c_in = rgb[i][holes]
    print("  view %2d  hole_px=%4d  alpha mean=%.3f p95=%.3f   rendered RGB mean=%.4f max=%.4f"
          % (i, holes.sum(), a_in.mean(), np.percentile(a_in, 95),
             c_in.mean(), c_in.max()))
    if i > 4:
        break

print("\n=== H2: is the silhouette chamfer driven by floaters far from the outline? ===")
for i in (0, 5, 10):
    gm = alpha[i] >= 0.5
    lab, n = ndimage.label(gm)
    sizes = ndimage.sum(gm, lab, range(1, n + 1))
    big = 1 + int(np.argmax(sizes)) if n else 0
    main = lab == big
    full = chamfer_p95_px(edge_map(gm), edge_map(masks[i]))
    main_only = chamfer_p95_px(edge_map(main), edge_map(masks[i]))
    print("  view %2d  components=%3d  largest=%6d px  other=%5d px | "
          "chamfer p95 all=%7.3f  largest-only=%6.3f"
          % (i, n, int(sizes.max()) if n else 0, int(gm.sum() - (sizes.max() if n else 0)),
             full, main_only))

print("\n=== H3: is the GS interior depth-edge map noise? ===")
print("  %-34s %10s %10s %11s" % ("variant", "mesh px", "gs px", "chamfer p95"))
for tag, amin, smooth, rel in (("as shipped (alpha>=.5, rel 2%)", 0.5, 0, 0.02),
                               ("alpha>=0.9", 0.9, 0, 0.02),
                               ("alpha>=0.9 + median3", 0.9, 3, 0.02),
                               ("alpha>=0.9 + median5", 0.9, 5, 0.02),
                               ("alpha>=0.9 + median5, rel 5%", 0.9, 5, 0.05)):
    mp, gp, ch, fwd = [], [], [], []
    for i in range(len(cams)):
        mv = masks[i] & (depths[i] > 0)
        em = interior_depth_edges(depths[i], mv, scale_m, rel)
        gd = gdepth[i]
        if smooth:
            gd = ndimage.median_filter(gd, size=smooth)
        gv = (alpha[i] >= amin) & (gd > 0)
        eg = interior_depth_edges(gd, gv, scale_m, rel)
        mp.append(em.sum()); gp.append(eg.sum())
        ch.append(chamfer_p95_px(eg, em))
        if em.any() and eg.any():
            # directed: does every REAL discontinuity have a GS one near it?
            fwd.append(float(np.percentile(
                ndimage.distance_transform_edt(~eg)[em], 95)))
    print("  %-34s %10.0f %10.0f %11.3f   directed mesh->gs p95 %.3f"
          % (tag, np.mean(mp), np.mean(gp), np.nanmax(ch),
             np.nanmax(fwd) if fwd else float("nan")))
