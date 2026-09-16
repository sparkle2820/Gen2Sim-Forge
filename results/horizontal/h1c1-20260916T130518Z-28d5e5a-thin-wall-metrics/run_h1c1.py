#!/usr/bin/env python3
"""Run H1c-1 diagnostics over synthetic, YCB and LIBERO meshes."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import trimesh

import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import thin_wall_metrics as TWM


def visual_records(synth: Path, samples: Path):
    out = {}
    for name in ("shell_1mm", "shell_3mm", "shell_1mm_open", "solid_box"):
        out[name] = synth / f"{name}.obj"
    for oid in ("003_cracker_box", "024_bowl", "025_mug", "037_scissors"):
        out[oid] = samples / "ycb" / oid / oid / "google_16k" / "textured.obj"
    out["akita_black_bowl"] = samples / "libero" / "akita_black_bowl.obj"
    out["white_bowl"] = samples / "libero" / "white_bowl" / "model.obj"
    out["plate"] = samples / "libero" / "plate" / "model.obj"
    return out


def part_records(parts: Path):
    return {
        "good": parts / "good",
        "filled": parts / "filled",
        "missing": parts / "missing",
        "003_cracker_box": parts / "003_cracker_box",
        "024_bowl": parts / "024_bowl",
        "025_mug": parts / "025_mug",
        "037_scissors": parts / "037_scissors",
        "akita_black_bowl": parts / "akita_black_bowl",
    }


def load_parts(path: Path):
    files = sorted(path.glob("part_*.obj"))
    if not files:
        raise FileNotFoundError(f"no parts in {path}")
    return [trimesh.load(p, force="mesh", process=False) for p in files]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", required=True)
    ap.add_argument("--samples", required=True)
    ap.add_argument("--parts", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    synth, samples, parts_root, out = map(Path, (args.synth, args.samples, args.parts, args.out))
    out.mkdir(parents=True, exist_ok=True)
    visuals = visual_records(synth, samples)
    parts = part_records(parts_root)
    truth = {
        "shell_1mm": 1.0, "shell_3mm": 3.0, "shell_1mm_open": 1.0, "solid_box": None,
    }
    thickness_rows = []
    adaptive_rows = []
    meshes = {}
    for name, path in visuals.items():
        print("thickness", name, flush=True)
        mesh = trimesh.load(path, force="mesh", process=False)
        meshes[name] = mesh
        pts, face_idx = trimesh.sample.sample_surface(mesh, 2000, seed=0)
        normals = np.asarray(mesh.face_normals, dtype=float)[face_idx]
        t, stats = TWM.local_thickness(mesh, pts, normals)
        finite = t[np.isfinite(t)]
        thickness_rows.append({
            "sample": name, "path": str(path), "truth_mm": truth.get(name),
            "median_mm": float(np.median(finite) * 1000) if finite.size else None,
            "p10_mm": float(np.percentile(finite, 10) * 1000) if finite.size else None,
            "p90_mm": float(np.percentile(finite, 90) * 1000) if finite.size else None,
            "nan_frac": stats["nan_frac"], "only_plus_frac": stats["only_plus_frac"],
            "only_minus_frac": stats["only_minus_frac"], "epsilon_m": stats["epsilon_m"],
        })
        try:
            a = TWM.adaptive_containment(mesh)
            a.update({"sample": name, "path": str(path)})
            adaptive_rows.append(a)
        except Exception as exc:
            adaptive_rows.append({"sample": name, "path": str(path),
                                  "error": f"{type(exc).__name__}: {exc}"})

    distance_rows = []
    for name, pdir in parts.items():
        if name not in visuals:
            continue
        print("distance", name, flush=True)
        try:
            plist = load_parts(pdir)
            d = TWM.surface_distance(meshes[name], plist)
            distance_rows.append({"sample": name, "parts": len(plist), "parts_dir": str(pdir),
                                  **{f"v2c_{k}": v for k, v in d["visual_to_collision"].items()},
                                  **{f"c2v_{k}": v for k, v in d["collision_to_visual"].items()},
                                  "bilateral_p95_mm": d["bilateral_p95_mm"],
                                  "bilateral_p95_normalized": d["bilateral_p95_normalized"],
                                  "kept_collision_samples": d["kept_collision_samples"],
                                  "diag_mm": d["diag_mm"]})
        except Exception as exc:
            distance_rows.append({"sample": name, "parts_dir": str(pdir),
                                  "error": f"{type(exc).__name__}: {exc}"})

    with (out / "thickness.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(thickness_rows[0].keys()))
        w.writeheader(); w.writerows(thickness_rows)
    with (out / "adaptive.csv").open("w", newline="") as fh:
        keys = sorted({k for row in adaptive_rows for k in row})
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader(); w.writerows(adaptive_rows)
    with (out / "distance.csv").open("w", newline="") as fh:
        keys = sorted({k for row in distance_rows for k in row})
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader(); w.writerows(distance_rows)
    summary = {
        "parameters": {
            "local_thickness_epsilon": "1e-5 * bbox diagonal",
            "n_probe": 2000, "seed": 0, "base_frac": 0.01, "k": 0.5,
            "surface_distance_n": 20000,
        },
        "thickness": thickness_rows, "adaptive": adaptive_rows,
        "distance": distance_rows,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
