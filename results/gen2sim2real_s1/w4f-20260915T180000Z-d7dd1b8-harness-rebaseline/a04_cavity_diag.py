"""A04's cavity check now FAILs at -13.4 mm. Is the probe sinking, or is the
geometry hollow underneath?

A negative error means the probe's underside came to rest BELOW the mesh's own
cavity floor. Two very different things do that: the hulls could leave a void
under the mug's inside bottom, or the probe could be penetrating a hull it is
resting on. The geometric clearance profile settles it without any solver: walk
the cavity axis and find the lowest point where a sphere of the probe's radius
is still outside every hull. That is where a rigid probe MUST stop. If physics
stopped it lower, the difference is penetration, not geometry.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, "/root/a07_testrepo/pipeline/env")
from physics_acceptance import cavity_floor_z  # noqa: E402

PKG = Path("/root/asset_packages")
R = 0.008


def planes(h):
    n = np.asarray(h.face_normals)
    o = np.asarray(h.vertices)[np.asarray(h.faces)[:, 0]]
    return n, np.einsum("fj,fj->f", n, o)


def clearance(pts, hulls):
    best = np.full(len(pts), np.inf)
    for h in hulls:
        n, d = planes(h)
        np.minimum(best, ((pts @ n.T) - d[None, :]).max(axis=1), out=best)
    return best


def main() -> int:
    for asset in ("A04", "A07"):
        pkg = json.loads((PKG / asset / "package.json").read_text())
        mesh = trimesh.load(pkg["physics"]["canonical_mesh"]["path"],
                            process=False, force="mesh")
        hulls = [trimesh.load(h["path"], process=False, force="mesh")
                 for h in pkg["physics"]["collision_hulls"]]
        lo, hi = mesh.bounds
        floor = cavity_floor_z(mesh.vertices, mesh.faces)
        cx, cy = floor["axis_xy"]
        zs = np.linspace(float(hi[2]), float(lo[2]) - 0.02, 500)
        axis = np.stack([np.full_like(zs, cx), np.full_like(zs, cy), zs], axis=1)
        cl = clearance(axis, hulls)
        ok = np.nonzero(cl > R)[0]
        geom_rest = float(zs[ok[-1]]) if ok.size else float(hi[2])
        # where the hull union's top surface is on that axis
        inside = np.nonzero(cl <= 0)[0]
        hull_top = float(zs[inside[0]]) if inside.size else float("nan")
        print(f"{asset}:")
        print(f"   mesh cavity floor  {(floor['inner_floor_z']-float(lo[2]))*1000:7.2f} mm "
              f"above the outer floor   (depth {floor['depth']*1000:.1f} mm)")
        print(f"   highest hull material on the axis "
              f"{(hull_top-float(lo[2]))*1000:7.2f} mm")
        print(f"   an r={R*1000:.0f}mm sphere must stop with its centre at "
              f"{(geom_rest-float(lo[2]))*1000:7.2f} mm  -> effective floor "
              f"{(geom_rest-R-floor['inner_floor_z'])*1000:+7.2f} mm from the mesh's")
    print("\nphysics reported: A04 -13.4 mm, A07 +5.3 mm (corrected floor)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
