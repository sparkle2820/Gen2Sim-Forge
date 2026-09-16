#!/usr/bin/env python3
"""H1c-3: diagnose the 003_cracker_box c2v outliers — union interior-cavity hypothesis."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mjcf_surfaces as MS

H1C1 = Path("<relay>/embodied-data/scratch/h1c1-20260916T130518Z")
H1C2_W = Path("<relay>/embodied-data/scratch/h1c2-20260916T133438Z")
YCB_BASE = Path("<relay>/embodied-data/derived/ycb/h1b1b-20260916T081919Z/mjcf")

N = 20000
SEED = 0
OUTLIER_MM = 5.0

REAL = ["003_cracker_box", "024_bowl", "037_scissors", "025_mug",
        "akita_promoted", "akita_libero_original"]
SYNTH = ["good", "filled", "missing", "box_split2", "box_split8"]


def load_samples():
    samples = {}
    mjcfs = {
        "003_cracker_box": YCB_BASE / "003_cracker_box/ycb_003_cracker_box.xml",
        "024_bowl": YCB_BASE / "024_bowl/ycb_024_bowl.xml",
        "037_scissors": YCB_BASE / "037_scissors/ycb_037_scissors.xml",
        "025_mug": H1C2_W / "h1a/mjcf/025_mug/ycb_025_mug.xml",
        "akita_promoted": H1C2_W / "akita_promoted/akita_black_bowl.xml",
        "akita_libero_original": H1C2_W / "akita_libero_original/akita_black_bowl.xml",
    }
    for name, xml in mjcfs.items():
        s = MS.surfaces_from_mjcf(xml)
        samples[name] = {"visual": s["visual"], "parts": s["parts"], "source": str(xml)}
    synth_visual = trimesh.load(H1C1 / "synth/shell_1mm.obj", force="mesh", process=False)
    box_visual = trimesh.load(H1C1 / "synth/solid_box.obj", force="mesh", process=False)
    for name in ("good", "filled", "missing"):
        samples[name] = {"visual": synth_visual,
                         "parts": [trimesh.load(p, force="mesh", process=False)
                                   for p in sorted((H1C1 / "parts" / name).glob("part_*.obj"))],
                         "source": str(H1C1 / "parts" / name)}
    for name in ("box_split2", "box_split8"):
        samples[name] = {"visual": box_visual,
                         "parts": [trimesh.load(p, force="mesh", process=False)
                                   for p in sorted((H1C2_W / "parts" / name).glob("part_*.obj"))],
                         "source": str(H1C2_W / "parts" / name)}
    return samples


def quantiles(v):
    v = np.asarray(v, dtype=float)
    return {"p50_mm": float(np.percentile(v, 50) * 1000),
            "p95_mm": float(np.percentile(v, 95) * 1000),
            "max_mm": float(np.max(v) * 1000)}


def v2c_distances(visual, parts, n=N, seed=SEED):
    pts, _ = trimesh.sample.sample_surface(visual, n, seed=seed)
    best = np.full(len(pts), np.inf)
    for p in parts:
        _, d, _ = trimesh.proximity.closest_point(p, pts)
        best = np.minimum(best, d)
    return pts, best


def union_outer_shell(mesh):
    """Split a union mesh; drop components whose bbox is fully inside another
    component's bbox while one of their vertices lies inside that component."""
    comps = list(mesh.split(only_watertight=False))
    if len(comps) <= 1:
        return mesh, [None] * len(comps), comps
    bboxes = [c.bounds for c in comps]
    drop = []
    for i, ci in enumerate(comps):
        lo_i, hi_i = bboxes[i]
        enclosed = None
        for j, cj in enumerate(comps):
            if i == j:
                continue
            lo_j, hi_j = bboxes[j]
            if np.all(lo_j <= lo_i + 1e-9) and np.all(hi_j >= hi_i - 1e-9):
                if bool(np.any(cj.contains(ci.vertices))):
                    enclosed = j
                    break
        drop.append(enclosed)
    keep = [i for i, e in enumerate(drop) if e is None]
    if not keep:
        return mesh, drop, comps
    outer = trimesh.util.concatenate([comps[i] for i in keep])
    return outer, drop, comps


def component_table(union_mesh, name, drop, comps):
    rows = []
    for idx, c in enumerate(comps):
        lo, hi = c.bounds
        rows.append({
            "sample": name,
            "n_components": len(comps),
            "comp": idx,
            "area_mm2": round(float(c.area) * 1e6, 6),
            "extents_mm": [round(float(x) * 1000, 6) for x in c.extents],
            "bbox_min_mm": [round(float(x) * 1000, 6) for x in lo],
            "bbox_max_mm": [round(float(x) * 1000, 6) for x in hi],
            "is_outer": drop[idx] is None,
            "enclosed_by": drop[idx],
        })
    return rows


def run_a1(samples, out):
    """Outlier localisation for 003_cracker_box."""
    s = samples["003_cracker_box"]
    visual, parts = s["visual"], s["parts"]
    union, method, failed = MS.union_exterior(parts)
    if union is None:
        union = trimesh.util.concatenate(parts)
        method = "fallback_concat"
    pts, fidx = trimesh.sample.sample_surface(union, N, seed=SEED)
    _, dist, _ = trimesh.proximity.closest_point(visual, pts)
    lo, hi = visual.bounds
    center = (lo + hi) / 2.0
    inside = np.all((pts >= lo - 1e-12) & (pts <= hi + 1e-12), axis=1)
    signed = np.min(np.minimum(pts - lo, hi - pts), axis=1)
    normals = np.asarray(union.face_normals)[fidx]
    to_center = center[None, :] - pts
    tn = np.linalg.norm(to_center, axis=1)
    dot = np.einsum("ij,ij->i", normals, to_center) / np.maximum(tn, 1e-12)
    mask = dist > (OUTLIER_MM / 1000.0)
    n_out = int(mask.sum())
    frac_inside = float(inside[mask].mean()) if n_out else float("nan")
    frac_far = float((signed[mask] >= (OUTLIER_MM / 1000.0)).mean()) if n_out else float("nan")
    frac_inward = float((dot[mask] > 0).mean()) if n_out else float("nan")
    diag = {
        "union_method": method, "failed_parts": failed, "n_union_faces": int(len(union.faces)),
        "n_samples": N, "seed": SEED, "outlier_threshold_mm": OUTLIER_MM,
        "n_outliers": n_out,
        "frac_inside_visual_bbox": frac_inside,
        "frac_ge_5mm_from_bbox_surface": frac_far,
        "frac_patch_normal_points_inward": frac_inward,
        "visual_bbox_min_mm": (lo * 1000).tolist(),
        "visual_bbox_max_mm": (hi * 1000).tolist(),
    }
    # face-level: how much of the union surface is >5 mm from the visual surface,
    # and which connected component does it belong to?
    cen = union.triangles_center
    _, df, _ = trimesh.proximity.closest_point(visual, cen)
    fa = union.area_faces
    farf = df > (OUTLIER_MM / 1000.0)
    diag["far_faces"] = int(farf.sum())
    diag["far_face_area_mm2"] = round(float(fa[farf].sum()) * 1e6, 4)
    diag["far_face_area_frac"] = round(float(fa[farf].sum() / union.area), 6)
    diag["far_face_z_quantiles_mm"] = [
        round(float(np.percentile(cen[farf][:, 2] * 1000, q)), 3) for q in (0, 50, 95, 100)]
    comps_f = trimesh.graph.connected_components(union.face_adjacency,
                                                 nodes=np.arange(len(union.faces)))
    comps_f = sorted(comps_f, key=lambda c: -fa[c].sum())
    diag["far_face_by_component"] = [
        {"comp": k, "faces": int(len(c)), "area_mm2": round(float(fa[c].sum()) * 1e6, 2),
         "far_faces": int(farf[c].sum()), "far_area_mm2": round(float(fa[c][farf[c]].sum()) * 1e6, 2)}
        for k, c in enumerate(comps_f[:3])]
    idx = np.flatnonzero(mask)
    idx = idx[np.argsort(-dist[idx])][:2000]
    with (out / "outliers_003.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["x_mm", "y_mm", "z_mm", "dist_to_visual_mm",
                    "inside_visual_bbox", "dist_to_bbox_surface_mm", "normal_dot_inward"])
        for i in idx:
            w.writerow([round(float(v) * 1000, 6) for v in pts[i]] +
                       [round(float(dist[i]) * 1000, 6), int(inside[i]),
                        round(float(signed[i]) * 1000, 6), round(float(dot[i]), 6)])
    return diag


def run_a2(samples, out):
    """Union connectivity structure for every sample."""
    all_rows = []
    structure = {}
    for name in REAL + SYNTH:
        union, method, failed = MS.union_exterior(samples[name]["parts"])
        if union is None:
            union = trimesh.util.concatenate(samples[name]["parts"])
            method = "fallback_concat"
        outer, drop, comps = union_outer_shell(union)
        rows = component_table(union, name, drop, comps)
        all_rows.extend(rows)
        n_inner = sum(1 for d in drop if d is not None)
        structure[name] = {"method": method, "failed_parts": failed,
                           "n_components": len(comps), "n_inner_shells": n_inner,
                           "components": rows}
    with (out / "union_structure.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["sample", "n_components", "comp", "area_mm2",
                                           "extents_mm", "bbox_min_mm", "bbox_max_mm",
                                           "is_outer", "enclosed_by"])
        w.writeheader()
        w.writerows(all_rows)
    return structure


def run_a2b(samples, out):
    """Pairwise gaps between the 003 parts."""
    parts = samples["003_cracker_box"]["parts"]
    rows = []
    for i in range(len(parts)):
        for j in range(i + 1, len(parts)):
            a, b = parts[i], parts[j]
            sa, _ = trimesh.sample.sample_surface(a, 5000, seed=SEED)
            sb, _ = trimesh.sample.sample_surface(b, 5000, seed=SEED)
            _, dab, _ = trimesh.proximity.closest_point(b, sa)
            _, dba, _ = trimesh.proximity.closest_point(a, sb)
            rows.append({
                "part_a": i, "part_b": j,
                "min_gap_mm": round(float(min(dab.min(), dba.min())) * 1000, 6),
                "a_inside_b_ratio": round(float(b.contains(sa).mean()), 6),
                "b_inside_a_ratio": round(float(a.contains(sb).mean()), 6),
            })
    with (out / "pairwise_gaps_003.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["part_a", "part_b", "min_gap_mm",
                                           "a_inside_b_ratio", "b_inside_a_ratio"])
        w.writeheader()
        w.writerows(rows)
    return rows


def run_a3(samples, out, structure):
    """Re-measure every sample with the outer-shell union."""
    rows = []
    for name in REAL + SYNTH:
        s = samples[name]
        print("distance_v3", name, flush=True)
        try:
            _, v2c = v2c_distances(s["visual"], s["parts"])
            union, method, failed = MS.union_exterior(s["parts"])
            if union is None:
                raise RuntimeError("union failed")
            cpts_old, _ = trimesh.sample.sample_surface(union, N, seed=SEED)
            _, c2v_old, _ = trimesh.proximity.closest_point(s["visual"], cpts_old)
            outer, drop, comps = union_outer_shell(union)
            cpts_new, _ = trimesh.sample.sample_surface(outer, N, seed=SEED)
            _, c2v_new, _ = trimesh.proximity.closest_point(s["visual"], cpts_new)
            vq, oq, nq = quantiles(v2c), quantiles(c2v_old), quantiles(c2v_new)
            bil_old = max(vq["p95_mm"], oq["p95_mm"])
            bil_new = max(vq["p95_mm"], nq["p95_mm"])
            row = {
                "sample": name, "method": method, "failed_parts": failed,
                "parts": len(s["parts"]), "n_components": len(comps),
                "n_inner_shells": sum(1 for d in drop if d is not None),
                "v2c_p50_mm": round(vq["p50_mm"], 6), "v2c_p95_mm": round(vq["p95_mm"], 6),
                "v2c_max_mm": round(vq["max_mm"], 6),
                "c2v_old_p50_mm": round(oq["p50_mm"], 6), "c2v_old_p95_mm": round(oq["p95_mm"], 6),
                "c2v_old_max_mm": round(oq["max_mm"], 6),
                "c2v_new_p50_mm": round(nq["p50_mm"], 6), "c2v_new_p95_mm": round(nq["p95_mm"], 6),
                "c2v_new_max_mm": round(nq["max_mm"], 6),
                "bilateral_old_p95_mm": round(bil_old, 6),
                "bilateral_new_p95_mm": round(bil_new, 6),
                "change_pct": round((bil_new - bil_old) / max(bil_old, 1e-12) * 100.0, 6),
            }
        except Exception as exc:
            row = {"sample": name, "error": f"{type(exc).__name__}: {exc}"}
        rows.append(row)
    with (out / "distance_v3.csv").open("w", newline="") as fh:
        keys = sorted({k for r in rows for k in r})
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    samples = load_samples()
    a1 = run_a1(samples, out)
    print("A1 done", flush=True)
    structure = run_a2(samples, out)
    print("A2 done", flush=True)
    gaps = run_a2b(samples, out)
    print("A2b done", flush=True)
    rows = run_a3(samples, out, structure)
    print("A3 done", flush=True)
    summary = {
        "parameters": {"n": N, "seed": SEED, "outlier_mm": OUTLIER_MM,
                       "union": "manifold3d batch_boolean Add",
                       "outer_shell": "drop components whose bbox is enclosed by another component"},
        "a1_outliers_003": a1,
        "a2_structure": {k: {kk: vv for kk, vv in v.items() if kk != "components"}
                         for k, v in structure.items()},
        "a2b_pairwise_gaps_003": gaps,
        "distance_v3": rows,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
