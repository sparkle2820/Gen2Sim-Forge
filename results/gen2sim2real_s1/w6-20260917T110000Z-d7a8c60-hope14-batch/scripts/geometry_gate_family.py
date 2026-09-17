#!/usr/bin/env python3
"""Does the v4 geometry-gate RULE hold on a fourteen-asset family?

The v4 thresholds in ``gates_geometry_v4.json`` are per asset, fitted on three
pilots (A01/A04/A07).  Audit F06 records that as the gate's open question:
thresholds calibrated on three objects are calibration-internal, and nothing
says the RULE that produced them generalises.  W6's third item is to extend the
calibration set, and the only way to do that honestly is to run the same rule
on every asset and look at whether it still separates a correct rendering face
from a 2 mm displaced one.

The rule, verbatim from ``f06_v4.py``:

    worst tier   silhouette_iou   1 - max(2*(1-P_min), FLOOR)      FLOOR = 0.05
                 silhouette_edge  2 * P_max px
                 hole_alpha       min(1, max(2*P_max, FLOOR))
                 occlusion order  report-only
    mean tier    midpoint between the positive and the 2 mm negative

Discipline kept from the original: thresholds are fitted on one view split and
the verdict is taken on a DISJOINT one.  The pilots used four splits built for
that purpose; a batch has the three the frozen plan writes, so this fits on
``dev`` (12 views) and judges on ``test`` (32 views).  Fitting and judging on
the same views would report a separation the gate did not earn.

The negative is the requirement the gate exists to enforce: a 2 mm rigid offset
of the rendering face, along [1,1,1]/sqrt(3), the same one v4 fitted against.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

_p = os.path.abspath(__file__)
while os.path.basename(_p) != "pipeline" and _p != "/":
    _p = os.path.dirname(_p)
sys.path.insert(0, _p)
from _modpath import setup_remote  # noqa: E402

setup_remote()

import stage1a_gs_r0 as gs  # noqa: E402
from appearance_geometry_gate import aggregate, evaluate_view, judge  # noqa: E402

FLOOR = 0.05
SHIFT_M = 0.002
SHIFT_DIR = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)


def r4(x):
    return float(np.round(float(x), 4))


def fit_thresholds_v4(P, N):
    """Verbatim from f06_v4.fit_thresholds_v4, so this measures the rule rather
    than a reimplementation of it."""
    def mid(a, b):
        return r4((a + b) / 2.0)

    def deficit(pmin):
        return max(2.0 * (1.0 - pmin), FLOOR)

    thr = {
        "silhouette_iou_min": r4(1.0 - deficit(P["silhouette_iou_min"])),
        "silhouette_edge_p95_px_max": r4(2.0 * P["silhouette_edge_p95_px_max"]),
        "occlusion_order_agreement_min": float("inf"),
        "depth_edge_p95_px_max": float("inf"),
        "depth_edge_views_min": 8,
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


def render_alpha_depth(splat: dict, cams, shift=None):
    from gsplat import rasterization

    dev = gs.DEVICE
    # float32 throughout: shifting by a float64 vector promotes this one array
    # and gsplat then refuses the mixed batch ("expected Double but found Float")
    means = np.ascontiguousarray(splat["means"], dtype=np.float32)
    if shift is not None:
        means = (means + shift[None, :].astype(np.float32)).astype(np.float32)
    t = lambda a: torch.tensor(  # noqa: E731
        np.ascontiguousarray(a, dtype=np.float32), device=dev)
    viewmats = torch.stack([torch.tensor(np.asarray(c.viewmat_world_to_camera),
                                         dtype=torch.float32) for c in cams]).to(dev)
    Ks = torch.stack([torch.tensor(np.asarray(c.K), dtype=torch.float32)
                      for c in cams]).to(dev)
    with torch.no_grad():
        out, alphas, _ = rasterization(
            t(means), t(splat["quats"]), t(splat["scales"]), t(splat["opac"]),
            t(splat["rgb"]), viewmats, Ks, cams[0].width, cams[0].height,
            near_plane=0.01, far_plane=10.0, render_mode="RGB+ED")
    return alphas[..., 0].cpu().numpy(), out[..., 3].cpu().numpy()


def mesh_views(run_dir: Path, asset: str, split: str):
    cams = json.loads((run_dir / f"camera_{split}_{asset}.json").read_text())["cameras"]
    d = run_dir / "conditioning" / asset / "orig"
    masks = [np.asarray(Image.open(d / "mask" / ("cam%03d.png" % c["camera_index"]))) > 127
             for c in cams]
    depths = [np.load(d / "depth" / ("cam%03d.npy" % c["camera_index"])) for c in cams]
    return masks, depths


def score(run_dir: Path, asset: str, split: str, splat, scale_m, shift=None):
    _, cams = gs.load_camera_inputs(run_dir, asset, split)
    alphas, depths = render_alpha_depth(splat, cams, shift)
    masks, mdepths = mesh_views(run_dir, asset, split)
    views = [evaluate_view(alphas[i], depths[i], masks[i], mdepths[i], scale_m)
             for i in range(len(cams))]
    return aggregate(views)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--assets", default="")
    ap.add_argument("--fit-split", default="dev")
    ap.add_argument("--judge-split", default="test")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    gs.ensure_gsplat_cuda()
    report = json.loads((run_dir / "import_report.json").read_text())
    diag = {a["asset_id"]: a["bbox_diag_m"] for a in report["assets"]}
    app = {r["asset_id"]: r for r in
           json.loads((run_dir / "batch" / "appearance.json").read_text())["assets"]}
    ids = ([a.strip() for a in args.assets.split(",") if a.strip()]
           or [a for a in sorted(app) if app[a].get("ok")])

    out = {"schema": "gen2sim2real_geometry_gate_family_v1",
           "rule": "v4 (f06_v4.fit_thresholds_v4), FLOOR=%.2f" % FLOOR,
           "negative": "rigid offset %.1f mm along [1,1,1]/sqrt(3)" % (SHIFT_M * 1000),
           "fit_split": args.fit_split, "judge_split": args.judge_split,
           "discipline": "thresholds fitted on the fit split, verdicts taken on the "
                         "disjoint judge split",
           "assets": {}}
    print("%-5s %9s %9s %9s %9s  %-8s %-8s %s" % (
        "asset", "P_iou_m", "N_iou_m", "P_ord_m", "N_ord_m", "positive", "negative", "note"))
    for aid in ids:
        t0 = time.time()
        try:
            splat = dict(np.load(app[aid]["npz"]))
            scale_m = diag[aid]
            P_fit = score(run_dir, aid, args.fit_split, splat, scale_m)
            N_fit = score(run_dir, aid, args.fit_split, splat, scale_m, SHIFT_M * SHIFT_DIR)
            thr = fit_thresholds_v4(P_fit, N_fit)
            P_j = score(run_dir, aid, args.judge_split, splat, scale_m)
            N_j = score(run_dir, aid, args.judge_split, splat, scale_m, SHIFT_M * SHIFT_DIR)
            vp, vn = judge(P_j, thr), judge(N_j, thr)
            row = {
                "thresholds": {k: (None if v == float("inf") else v) for k, v in thr.items()},
                "fit": {"positive": {k: P_fit[k] for k in
                                     ("silhouette_iou_min", "silhouette_iou_mean",
                                      "occlusion_order_agreement_mean")},
                        "negative": {k: N_fit[k] for k in
                                     ("silhouette_iou_min", "silhouette_iou_mean",
                                      "occlusion_order_agreement_mean")}},
                "judge": {"positive_verdict": vp["verdict"],
                          "positive_failures": vp.get("failures", []),
                          "negative_verdict": vn["verdict"],
                          "negative_failures": vn.get("failures", []),
                          "positive_metrics": {k: P_j[k] for k in
                                               ("silhouette_iou_min", "silhouette_iou_mean",
                                                "occlusion_order_agreement_mean")},
                          "negative_metrics": {k: N_j[k] for k in
                                               ("silhouette_iou_min", "silhouette_iou_mean",
                                                "occlusion_order_agreement_mean")}},
                "separates": vp["verdict"] == "PASS" and vn["verdict"] != "PASS",
                "seconds": round(time.time() - t0, 1),
            }
            out["assets"][aid] = row
            print("%-5s %9.4f %9.4f %9.4f %9.4f  %-8s %-8s %s" % (
                aid, P_fit["silhouette_iou_mean"], N_fit["silhouette_iou_mean"],
                P_fit["occlusion_order_agreement_mean"], N_fit["occlusion_order_agreement_mean"],
                vp["verdict"], vn["verdict"],
                "separates" if row["separates"] else "DOES NOT SEPARATE"), flush=True)
        except Exception as exc:
            out["assets"][aid] = {"error": "%s: %s" % (type(exc).__name__, exc)}
            print("%-5s ERROR %s" % (aid, exc), flush=True)

    ok = [a for a, r in out["assets"].items() if r.get("separates")]
    bad = [a for a, r in out["assets"].items() if not r.get("separates")]
    out["summary"] = {"separates": sorted(ok), "does_not_separate": sorted(bad),
                      "n_separating": len(ok), "n_total": len(out["assets"])}
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nthe v4 rule separates a 2 mm offset on %d of %d assets" % (len(ok), len(out["assets"])))
    if bad:
        print("  does not separate: %s" % ", ".join(bad))
    print("wrote %s" % args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
