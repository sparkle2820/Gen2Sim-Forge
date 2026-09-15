"""Validate the coverage instrument, then use it to measure A07's cavity.

Part 1 -- controls. A probe that reports "0.00% outside, 0.00 mm worst" for
every setting has to be shown capable of reporting a defect at all:

  shrink5   hulls scaled 0.95 about their own centroids -> the surface MUST
            protrude by roughly 5% of the local radius (a few mm here)
  onepart   only the first hull kept -> most of the surface MUST be outside

If either control comes back clean the probe is broken and nothing it said
about the real decompositions counts.

Part 2 -- cavity clearance. For a point outside a convex hull, max over faces
of (p-o).n is a LOWER bound on the distance to that hull, so

    clearance(p) = min over hulls of that quantity

is a conservative free radius: the largest sphere centred at p that is provably
collision-free. Walking it down the bowl's axis gives the profile a finger
actually sees. My earlier cavity probe used a zero-radius ray (`contains` on
axis points) and reported the cavity OPEN where w1c's physics probe reported it
BLOCKED by 12.3 mm -- a finite-width finger is the obvious candidate for that
disagreement, and this measures it.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import trimesh

MESH = Path("/root/stage1a_run/canonical_asset/A07/canonical.obj")
N_SAMPLES = 200_000


def planes(h: trimesh.Trimesh):
    n = np.asarray(h.face_normals)
    o = np.asarray(h.vertices)[np.asarray(h.faces)[:, 0]]
    return n, np.einsum("fj,fj->f", n, o)


def protrusion(pts: np.ndarray, hulls) -> np.ndarray:
    best = np.full(len(pts), np.inf)
    for h in hulls:
        n, d = planes(h)
        np.minimum(best, ((pts @ n.T) - d[None, :]).max(axis=1), out=best)
    return best


def shrunk(hulls, f=0.95):
    out = []
    for h in hulls:
        g = h.copy()
        c = g.vertices.mean(axis=0)
        g.vertices = c + (g.vertices - c) * f
        out.append(g)
    return out


def main() -> int:
    sweep_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/root/a07_sweep2")
    mesh = trimesh.load(MESH, process=False, force="mesh")
    lo, hi = mesh.bounds
    pts = np.asarray(trimesh.sample.sample_surface(mesh, N_SAMPLES, seed=0)[0])

    base = sorted((sweep_dir / "baseline_rm_t05_pr50").glob("part_*.obj"))
    hulls = [trimesh.load(f, process=False, force="mesh") for f in base]

    print("== controls (baseline, 4 hulls) ==")
    for name, hh in (("as-shipped", hulls),
                     ("shrink5   ", shrunk(hulls, 0.95)),
                     ("onepart   ", hulls[:1])):
        pr = protrusion(pts, hh)
        print(f"  {name}  outside={100*(pr>1e-4).mean():6.2f}%  "
              f"worst={pr.max()*1000:+7.2f}mm  p99={np.percentile(pr,99)*1000:+7.2f}mm")

    # bowl axis: XY centroid of the top 10% of the surface (the rim)
    top = pts[pts[:, 2] > float(hi[2]) - 0.1 * float(hi[2] - lo[2])]
    cx, cy = float(top[:, 0].mean()), float(top[:, 1].mean())
    print(f"\n== cavity clearance on the bowl axis (cx={cx:+.4f} cy={cy:+.4f}) ==")

    zs = np.linspace(float(hi[2]), float(lo[2]), 200)
    axis = np.stack([np.full_like(zs, cx), np.full_like(zs, cy), zs], axis=1)
    rows = []
    for tag in sorted(p.name for p in sweep_dir.iterdir() if p.is_dir()):
        files = sorted((sweep_dir / tag).glob("part_*.obj"))
        if not files:
            continue
        hh = [trimesh.load(f, process=False, force="mesh") for f in files]
        cl = protrusion(axis, hh)          # >0 = free radius, <=0 = inside a hull
        depth_free = {}
        for r in (0.0, 0.005, 0.010):      # finger half-width, m
            ok = np.nonzero(cl > r)[0]
            depth_free[r] = float(zs[ok[-1]]) if ok.size else float(hi[2])
        inner_floor = float(zs[np.nonzero(cl > 0.0)[0][-1]]) if (cl > 0).any() else float(hi[2])
        print(f"{tag:22s} hulls={len(hh):3d}  lowest z reachable by a sphere of r="
              f"0mm:{(depth_free[0.0]-float(lo[2]))*1000:6.1f}  "
              f"5mm:{(depth_free[0.005]-float(lo[2]))*1000:6.1f}  "
              f"10mm:{(depth_free[0.010]-float(lo[2]))*1000:6.1f}  (mm above outer floor)")
        rows.append({"tag": tag, "hulls": len(hh),
                     "axis_xy": [cx, cy],
                     "lowest_free_mm_above_floor": {
                         f"r{int(r*1000)}mm": (depth_free[r] - float(lo[2])) * 1000
                         for r in depth_free},
                     "clearance_profile_mm": [
                         {"z_mm_above_floor": (float(z) - float(lo[2])) * 1000,
                          "clearance_mm": float(c) * 1000}
                         for z, c in zip(zs[::10], cl[::10])]})
    (sweep_dir / "cavity_clearance.json").write_text(json.dumps(rows, indent=1))
    print(f"\nwrote {sweep_dir/'cavity_clearance.json'}")
    # the mesh's own cavity, for reference
    mp = protrusion(axis, [mesh.convex_hull])
    print(f"mesh outer height = {(float(hi[2])-float(lo[2]))*1000:.1f} mm")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
