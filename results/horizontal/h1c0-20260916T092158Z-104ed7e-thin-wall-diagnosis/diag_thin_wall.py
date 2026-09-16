#!/usr/bin/env python3
"""Diagnose thin-wall containment failures without changing the gate code."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import trimesh

import sys
sys.path.insert(0, "<relay>/cwmj-horizontal/pipeline/assets")
import coacd_solid_metrics as CSM

OFFSETS = (0.01, 0.005, 0.002, 0.001)
N_PROBE = 2000
BANDS = 10


def label_for(path: Path) -> str:
    if path.parent.name == "google_16k":
        return path.parent.parent.name
    if path.parent.name in ("white_bowl", "plate"):
        return f"{path.parent.name}"
    return path.stem


def topology_stats(path: Path) -> dict:
    mesh = trimesh.load(path, force="mesh", process=True)
    edges = mesh.edges_sorted
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    return {
        "watertight": bool(mesh.is_watertight),
        "boundary_edges": int(np.count_nonzero(counts == 1)),
        "nonmanifold_edges": int(np.count_nonzero(counts > 2)),
        "body_count": int(mesh.body_count),
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "diag_mm": float(np.linalg.norm(mesh.extents) * 1000.0),
    }


def first_hit_distance(mesh: trimesh.Trimesh, origins: np.ndarray,
                       directions: np.ndarray) -> np.ndarray:
    locations, index_ray, _ = mesh.ray.intersects_location(
        ray_origins=origins, ray_directions=directions, multiple_hits=False)
    out = np.full(len(origins), np.inf, dtype=float)
    if len(index_ray):
        out[index_ray] = np.linalg.norm(locations - origins[index_ray], axis=1)
    return out


def diagnose(path: Path) -> tuple[list[dict], list[dict], dict]:
    mesh = trimesh.load(path, force="mesh", process=False)
    label = label_for(path)
    topo = topology_stats(path)
    scan_rows = []
    for frac in OFFSETS:
        rep = CSM.containment_agreement(mesh, n_probe=N_PROBE, offset_frac=frac, seed=0)
        scan_rows.append({
            "sample": label, "path": str(path), "offset_frac": frac,
            "outward_correct": rep["outward_correct"],
            "inward_correct": rep["inward_correct"],
            "agreement": rep["agreement"],
            "offset_mm": rep["offset_m"] * 1000.0,
        })

    # Reproduce the 0.01 sampling exactly, then measure local wall thickness.
    frac = 0.01
    pts, face_idx = trimesh.sample.sample_surface(mesh, N_PROBE, seed=0)
    normals = np.asarray(mesh.face_normals, dtype=np.float64)[face_idx]
    step = float(np.linalg.norm(mesh.extents)) * frac
    inward = np.asarray(pts, dtype=np.float64) - normals * step
    in_ok = mesh.contains(inward)
    recon_inward = float(np.mean(in_ok))
    expected_inward = next(r["inward_correct"] for r in scan_rows if r["offset_frac"] == frac)
    if abs(recon_inward - expected_inward) > 1e-12:
        raise RuntimeError(f"{label}: reproduced inward {recon_inward} != {expected_inward}")

    ray_origins = np.asarray(pts, dtype=np.float64) - normals * 1e-6
    thickness = first_hit_distance(mesh, ray_origins, -normals)
    wrong = ~in_ok
    thin_wrong = wrong & np.isfinite(thickness) & (thickness < step)
    wall_below_step_frac = float(np.mean(thin_wrong[wrong])) if np.any(wrong) else 0.0

    lo, hi = mesh.bounds
    z_edges = np.linspace(lo[2], hi[2], BANDS + 1)
    band_rows = []
    for i in range(BANDS):
        if i == BANDS - 1:
            mask = (pts[:, 2] >= z_edges[i]) & (pts[:, 2] <= z_edges[i + 1])
        else:
            mask = (pts[:, 2] >= z_edges[i]) & (pts[:, 2] < z_edges[i + 1])
        if not np.any(mask):
            band_rows.append({"sample": label, "band": i, "n": 0,
                              "inward_rate": None, "wall_median_mm": None,
                              "wall_p10_mm": None, "z_lo_mm": z_edges[i] * 1000,
                              "z_hi_mm": z_edges[i + 1] * 1000})
            continue
        t = thickness[mask]
        finite = t[np.isfinite(t)]
        band_rows.append({
            "sample": label, "band": i, "n": int(mask.sum()),
            "inward_rate": float(np.mean(in_ok[mask])),
            "wall_median_mm": float(np.median(finite) * 1000) if finite.size else None,
            "wall_p10_mm": float(np.percentile(finite, 10) * 1000) if finite.size else None,
            "z_lo_mm": z_edges[i] * 1000, "z_hi_mm": z_edges[i + 1] * 1000,
        })
    for row in scan_rows:
        if row["offset_frac"] == frac:
            row["wall_below_step_frac"] = wall_below_step_frac
            row["step_mm"] = step * 1000.0
        else:
            row["wall_below_step_frac"] = None
            row["step_mm"] = row["offset_mm"]
    return scan_rows, band_rows, {"sample": label, "path": str(path), **topo,
                                  "inward_reproduced": recon_inward,
                                  "wall_below_step_frac": wall_below_step_frac,
                                  "step_mm": step * 1000.0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--meshes", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    scan = []
    bands = []
    topo = []
    errors = []
    for raw in args.meshes:
        path = Path(raw)
        try:
            s, b, t = diagnose(path)
            scan.extend(s); bands.extend(b); topo.append(t)
            print("ok", path, flush=True)
        except Exception as exc:  # noqa: BLE001
            errors.append({"path": str(path), "error": f"{type(exc).__name__}: {exc}"})
            print("ERROR", path, type(exc).__name__, exc, flush=True)
    (out / "diag.json").write_text(json.dumps(
        {"scan": scan, "bands": bands, "topology": topo, "errors": errors}, indent=2))
    with (out / "diag.csv").open("w", newline="") as fh:
        fieldnames = ["sample", "path", "offset_frac", "offset_mm", "step_mm",
                      "outward_correct", "inward_correct", "agreement",
                      "wall_below_step_frac"]
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for row in scan:
            w.writerow({k: row.get(k) for k in fieldnames})
    with (out / "diag_bands.csv").open("w", newline="") as fh:
        fieldnames = ["sample", "band", "n", "inward_rate", "wall_median_mm",
                      "wall_p10_mm", "z_lo_mm", "z_hi_mm"]
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader(); w.writerows(bands)
    print("wrote", out / "diag.json", out / "diag.csv", out / "diag_bands.csv")


if __name__ == "__main__":
    main()
