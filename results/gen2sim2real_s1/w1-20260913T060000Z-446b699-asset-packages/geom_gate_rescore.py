"""Re-score the three assets under the FIXED geometry gate.

The gate's verdict semantics changed: a candidate that lost structure the
reference has now FAILs instead of being reported as "not applicable".  Every
verdict recorded before that change was produced by the old semantics, so the
standing of the current artifacts is unknown until they are re-scored.  The
frozen thresholds are NOT touched -- they were calibrated under the old
semantics, and whether they need recalibrating is a separate question the audit
raises as F06.

Two candidates per asset, the same pair the gate was calibrated on:
  dense300     the 300-view fit, the best rendering face this line can build
  frozen72     the shipped artifact

The archived `gs_r0.npz` files predate the colour contract, so the loader
requires the encoding to be stated rather than guessed -- which is the new
contract doing its job.  `stage1a_gs_r0` writes direct linear RGB, established
in that module and in `appearance_gsplat_ply`.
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
from appearance_geometry_gate import (  # noqa: E402
    CANDIDATE_MISSING, ERROR, NOT_APPLICABLE, OK, aggregate, evaluate_view, judge)
from appearance_gsplat_artifact import (  # noqa: E402
    COLOR_DIRECT_RGB, colors_for_rasterization, file_sha256, load_gsplat_npz)

RUN = Path("/root/stage1a_run")
GATES = json.loads(Path("/root/geom_gate/gates_geometry.json").read_text())
DIAG = {a["asset_id"]: a["bbox_diag_m"] for a in
        json.loads((RUN / "import_report.json").read_text())["assets"]}
DEV = gs.DEVICE
gs.ensure_gsplat_cuda()


def frozen72(asset):
    p = RUN / "compile_outputs" / asset / "gs_r0.npz"
    art = load_gsplat_npz(p, expected_sha256=file_sha256(p),
                          assume_color_encoding=COLOR_DIRECT_RGB)
    colors, sh_degree = colors_for_rasterization(art)
    assert sh_degree is None, "this producer stores direct RGB"
    return {"means": art.means_splat_m, "quats": art.quats_wxyz,
            "scales": art.scales_m, "opac": art.opacities, "rgb": colors,
            "declared": art.color_encoding_declared}


def dense300(asset):
    g = dict(np.load("/root/geom_gate/gs_dense_%s.npz" % asset))
    g["declared"] = None
    return g


def render(g, cams):
    from gsplat import rasterization
    t = lambda k: torch.tensor(np.ascontiguousarray(g[k]), device=DEV)  # noqa: E731
    viewmats = torch.stack([torch.tensor(np.asarray(c.viewmat_world_to_camera),
                                         dtype=torch.float32) for c in cams]).to(DEV)
    Ks = torch.stack([torch.tensor(np.asarray(c.K), dtype=torch.float32)
                      for c in cams]).to(DEV)
    with torch.no_grad():
        out, alphas, _ = rasterization(
            t("means"), t("quats"), t("scales"), t("opac"), t("rgb"), viewmats, Ks,
            cams[0].width, cams[0].height, near_plane=0.01, far_plane=10.0,
            render_mode="RGB+ED")
    return alphas[..., 0].cpu().numpy(), out[..., 3].cpu().numpy()


def mesh_views(asset):
    payload = json.loads((RUN / ("camera_test_%s.json" % asset)).read_text())["cameras"]
    d = RUN / "conditioning" / asset / "orig"
    masks = [np.asarray(Image.open(d / "mask" / ("cam%03d.png" % c["camera_index"]))) > 127
             for c in payload]
    depths = [np.load(d / "depth" / ("cam%03d.npy" % c["camera_index"])) for c in payload]
    return masks, depths


report = {}
for asset in ("A04", "A01", "A07"):
    scale_m = DIAG[asset]
    thr = GATES["thresholds_per_asset"][asset]
    _, cams = gs.load_camera_inputs(RUN, asset, "test")
    masks, depths = mesh_views(asset)
    print("=== %s  (%d test views, bbox diag %.4f m) ===" % (asset, len(cams), scale_m),
          flush=True)
    report[asset] = {}
    for name, loader in (("dense300", dense300), ("frozen72", frozen72)):
        g = loader(asset)
        alpha, depth = render(g, cams)
        views = [evaluate_view(alpha[i], depth[i], masks[i], depths[i], scale_m)
                 for i in range(len(cams))]
        agg = aggregate(views)
        r = judge(agg, thr)
        report[asset][name] = {"verdict": r["verdict"], "failures": r["failures"],
                               "errors": r["errors"], "incomplete": r["incomplete"],
                               "vacuous": r["vacuous"],
                               "status_counts": agg["status_counts"],
                               "subgates": {k: v["verdict"]
                                            for k, v in r["subgates"].items()}}
        print("  %-9s verdict=%-10s %s" % (name, r["verdict"], ""), flush=True)
        for key, sub in r["subgates"].items():
            counts = agg["status_counts"][key]
            census = " ".join("%s=%d" % (s[:4].lower(), counts[s]) for s in
                              (OK, NOT_APPLICABLE, CANDIDATE_MISSING, ERROR)
                              if counts[s])
            detail = sub.get("reason", "")
            value = sub.get("value")
            shown = ("%.4f" % value) if isinstance(value, float) else ""
            print("      %-30s %-10s %-8s %-22s %s" % (
                key, sub["verdict"], shown, census, detail[:48]), flush=True)
    print(flush=True)

Path("/root/geom_gate/rescore.json").write_text(json.dumps(report, indent=2))
print("wrote /root/geom_gate/rescore.json")
