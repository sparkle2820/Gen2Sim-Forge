"""Is the canonical volume a valid reference at all?

build_asset_packages reported that density inference would give 4.28x and 4.60x
the benchmark mass for A04 and A07.  That ratio is hull_volume / mesh_volume,
so it only means "overlapping parts double-count" if mesh_volume is itself a
valid volume.  The Stage1 CoACD round recorded all three inputs as
watertight=False, and trimesh's volume for a non-watertight mesh is the signed
divergence integral over an open surface -- not a volume.

So: check watertightness, and compare against a reference that does not depend
on it (the convex hull of the whole mesh, and the voxel-filled volume).
"""
import sys
from pathlib import Path

import numpy as np
import trimesh

CANON = Path("/root/stage1a_run/canonical_asset")
COACD = Path("/root/coacd_stage1/assets")
HULL_DIR = {"A01": "canonical-43248c4c33", "A04": "canonical-40bf35bd2b",
            "A07": "canonical-5a6ff19153"}

print("%-6s %11s %8s %13s %13s %13s %9s" % (
    "asset", "watertight", "hulls", "mesh vol", "hull sum", "whole-hull", "sum/whole"))
for asset, d in HULL_DIR.items():
    mesh = trimesh.load(CANON / asset / "canonical.obj", process=False, force="mesh")
    parts = [trimesh.load(p, process=False, force="mesh")
             for p in sorted((COACD / d).glob("part_*.obj"))]
    hull_sum = float(sum(abs(p.volume) for p in parts))
    whole_hull = float(abs(mesh.convex_hull.volume))
    print("%-6s %11s %8d %13.3e %13.3e %13.3e %9.3f" % (
        asset, mesh.is_watertight, len(parts), float(abs(mesh.volume)),
        hull_sum, whole_hull, hull_sum / whole_hull))

print("\nthe convex hull of the whole mesh is an upper bound on any convex")
print("decomposition's true occupied volume: parts that merely convexify cannot")
print("exceed it, so sum/whole > 1 is evidence of parts overlapping each other.")

print("\npairwise overlap of the CoACD parts (A04, A07):")
for asset in ("A04", "A07"):
    parts = [trimesh.load(p, process=False, force="mesh")
             for p in sorted((COACD / HULL_DIR[asset]).glob("part_*.obj"))]
    rng = np.random.default_rng(0)
    lo = np.min([p.bounds[0] for p in parts], axis=0)
    hi = np.max([p.bounds[1] for p in parts], axis=0)
    pts = rng.uniform(lo, hi, size=(60000, 3))
    inside = np.zeros(len(pts), dtype=int)
    for p in parts:
        inside += p.contains(pts).astype(int)
    box = float(np.prod(hi - lo))
    occupied = float((inside >= 1).mean()) * box
    counted = float(inside.sum()) / len(pts) * box
    multi = float((inside >= 2).mean()) * box
    print("  %-4s union %.3e  summed %.3e  counted-more-than-once %.3e (%.1f%% of union)"
          % (asset, occupied, counted, multi,
             100.0 * multi / max(occupied, 1e-12)))
