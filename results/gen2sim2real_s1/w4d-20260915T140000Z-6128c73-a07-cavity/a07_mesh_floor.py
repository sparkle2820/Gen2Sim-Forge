"""How deep can a finger-sized sphere reach into A07's cavity on the TRUE mesh?

Every CoACD setting converges to about +6 mm above the geometric inner floor for
a 5 mm sphere, no matter how many hulls. A limit that does not move with the
approximation is suspicious: it may belong to the object, not the decomposition.
The bowl's wall curves inward toward the base, so a sphere of finite radius must
stop above the floor even against the exact surface.

This measures that floor: the free radius on the bowl axis against the visual
mesh itself, via nearest-surface distance (the exact free radius for a point in
the open cavity). If the mesh's own limit is close to +6 mm, then an 11-hull
decomposition is already at the object's ceiling and the cavity check's 3.3 mm
tolerance is measuring something the geometry cannot deliver.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh

MESH = Path("/root/stage1a_run/canonical_asset/A07/canonical.obj")


def main() -> int:
    mesh = trimesh.load(MESH, process=False, force="mesh")
    lo, hi = mesh.bounds
    pts = np.asarray(trimesh.sample.sample_surface(mesh, 100_000, seed=0)[0])
    top = pts[pts[:, 2] > float(hi[2]) - 0.1 * float(hi[2] - lo[2])]
    cx, cy = float(top[:, 0].mean()), float(top[:, 1].mean())
    locs, _, _ = mesh.ray.intersects_location(
        ray_origins=np.array([[cx, cy, float(hi[2]) + 0.05]]),
        ray_directions=np.array([[0.0, 0.0, -1.0]]))
    inner_floor = float(np.max(locs[:, 2])) if len(locs) else float(lo[2])

    zs = np.linspace(float(hi[2]), inner_floor, 200)
    axis = np.stack([np.full_like(zs, cx), np.full_like(zs, cy), zs], axis=1)
    pq = trimesh.proximity.ProximityQuery(mesh)
    _, dist, _ = pq.on_surface(axis)          # exact free radius inside the cavity

    print(f"axis ({cx:+.4f},{cy:+.4f})  inner floor "
          f"{(inner_floor-float(lo[2]))*1000:.1f} mm above outer floor")
    print(f"{'z above inner floor':>20} {'free radius':>12}")
    for z, d in list(zip(zs, dist))[::20]:
        print(f"{(z-inner_floor)*1000:>18.1f}mm {d*1000:>10.2f}mm")
    print()
    rows = {}
    for r in (0.0, 0.005, 0.006):
        ok = np.nonzero(dist > r)[0]
        z = float(zs[ok[-1]]) if ok.size else float(hi[2])
        rows[f"r{int(r*1000)}mm"] = (z - inner_floor) * 1000
        print(f"sphere r={r*1000:.0f}mm reaches to {(z-inner_floor)*1000:+6.1f} mm "
              f"above the inner floor ON THE TRUE MESH")
    Path("/root/a07_mesh_floor.json").write_text(json.dumps(
        {"axis_xy": [cx, cy],
         "inner_floor_mm_above_outer": (inner_floor - float(lo[2])) * 1000,
         "true_mesh_reach_mm_above_inner_floor": rows}, indent=1))
    print("\nCoACD best measured: +6.4 mm (11 hulls, t=0.02, pr200); shipped +12.0 mm")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
