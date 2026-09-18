#!/usr/bin/env python3
"""H1a-3 D: the hull-gap concavity proxy, with the planner's synthetic anchors."""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import trimesh
from trimesh import proximity, sample

N_POINTS = 20000
SEED = 0


def hull_gap(mesh, n=N_POINTS, seed=SEED):
    """Distance from hull-surface points to the mesh, divided by the diagonal.

    Direction matters: hull -> mesh. The other way round cannot see a dent at
    all (every mesh point lies on or inside its own hull, so the distance is ~0
    for a thin shell too).
    """
    hull = mesh.convex_hull
    try:
        pts, _ = sample.sample_surface_even(hull, n, seed=seed)
        mode = "even"
        if len(pts) < n // 2:
            pts, _ = sample.sample_surface(hull, n, seed=seed)
            mode = "uniform"
    except Exception:                                               # noqa: BLE001
        pts, _ = sample.sample_surface(hull, n, seed=seed)
        mode = "uniform"
    dist = np.abs(proximity.closest_point(mesh, pts)[1])
    diag = float(np.linalg.norm(mesh.extents))
    return {"p50": float(np.percentile(dist, 50)) / diag,
            "p95": float(np.percentile(dist, 95)) / diag,
            "max": float(dist.max()) / diag,
            "npts": int(len(pts)), "mode": mode}


def one(args):
    oid, path = args
    start = time.time()
    row = {"id": oid, "p50": None, "p95": None, "max": None, "npts": 0,
           "mode": "", "diagonal_mm": None, "seconds": None, "error": ""}
    try:
        mesh = trimesh.load(path, force="mesh", process=True)
        gap = hull_gap(mesh)
        row.update(gap)
        row["diagonal_mm"] = float(np.linalg.norm(mesh.extents)) * 1000
        row["watertight"] = bool(mesh.is_watertight)
    except Exception as exc:                                        # noqa: BLE001
        row["error"] = f"{type(exc).__name__}: {exc}"
        row["traceback"] = traceback.format_exc()[-400:]
    row["seconds"] = round(time.time() - start, 3)
    return row


def synthetic(n=1000):
    """The planner's anchor shapes, built locally so their scale is not assumed."""
    out = {}
    out["solid_cube"] = trimesh.creation.box(extents=(0.06, 0.06, 0.06))
    out["sphere"] = trimesh.creation.icosphere(subdivisions=4, radius=0.03)
    try:
        out["cup_wall"] = trimesh.creation.annulus(r_min=0.028, r_max=0.03, height=0.06)
    except Exception:                                               # noqa: BLE001
        pass
    bowl = trimesh.creation.icosphere(subdivisions=4, radius=0.05)
    keep = bowl.triangles_center[:, 2] < 0
    half = bowl.submesh([np.flatnonzero(keep)], repair=False)
    if isinstance(half, (list, tuple)):
        half = half[0]
    out["hemisphere_shell"] = half
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--triage", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    work = Path(args.work)

    ids = [r["id"] for r in csv.DictReader(Path(args.triage).open())]
    payload = []
    for oid in ids:
        hits = sorted((work / "extracted" / oid).glob("**/textured.obj"))
        payload.append((oid, str(hits[0]) if hits else str(work / "extracted" / oid / "_missing.obj")))
    with ProcessPoolExecutor(max_workers=max(1, args.jobs)) as ex:
        rows = list(ex.map(one, payload))

    anchors = {}
    for name, mesh in synthetic().items():
        try:
            anchors[name] = hull_gap(mesh)
        except Exception as exc:                                    # noqa: BLE001
            anchors[name] = {"error": f"{type(exc).__name__}: {exc}"}
    (out / "synthetic_anchors.json").write_text(json.dumps(anchors, indent=2))
    print("=== synthetic anchors (mine) ===")
    for name, gap in anchors.items():
        if "error" in gap:
            print("  %-20s ERROR %s" % (name, gap["error"][:60]))
        else:
            print("  %-20s watertight=%-5s p50=%.4f p95=%.4f" %
                  (name, "", gap["p50"], gap["p95"]))

    columns = ["id", "p50", "p95", "max", "npts", "mode", "diagonal_mm",
               "watertight", "seconds", "error"]
    with (out / "concavity.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow(row)
    failed = [r["id"] for r in rows if r["error"]]
    degraded = [r["id"] for r in rows if r["mode"] == "uniform"]
    print(f"rows={len(rows)} failed={len(failed)} degraded_to_uniform={len(degraded)}")
    print("failed:", failed)
    (out / "concavity_summary.json").write_text(json.dumps(
        {"n_points": N_POINTS, "seed": SEED, "rows": len(rows),
         "failed": failed, "degraded_to_uniform": degraded,
         "synthetic_anchors": anchors}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
