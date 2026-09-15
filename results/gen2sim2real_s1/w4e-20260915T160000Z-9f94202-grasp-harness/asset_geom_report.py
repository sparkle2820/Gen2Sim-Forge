"""What the three assets' collision geometry actually is, on the validated ruler.

W4d showed the width statistic w1c used was biased and that the coverage test
(is any surface point outside every hull?) is not, once its controls pass. A01
is decomposed into a SINGLE hull and fails every one of the 18 grasp poses, so
the first question is whether that hull is a faithful stand-in for the object or
a convex lid over a concave shape.

Two numbers per asset, both with the sign that matters:

  under  fraction of the visual surface OUTSIDE every hull, and the worst
         protrusion -- collision geometry missing where the object is
  over   distance from points sampled on the HULL surface to the nearest point
         of the visual surface -- collision geometry present where the object
         is not, which is what makes a gripper touch air

`over` is the one that explains a phantom grasp or a phantom collision, and
neither w1c nor W4d measured it.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh

PKG = Path("/root/asset_packages")
N = 100_000


def planes(h):
    n = np.asarray(h.face_normals)
    o = np.asarray(h.vertices)[np.asarray(h.faces)[:, 0]]
    return n, np.einsum("fj,fj->f", n, o)


def protrusion(pts, hulls):
    best = np.full(len(pts), np.inf)
    for h in hulls:
        n, d = planes(h)
        np.minimum(best, ((pts @ n.T) - d[None, :]).max(axis=1), out=best)
    return best


def main() -> int:
    out = []
    for asset in ("A01", "A04", "A07"):
        pkg = json.loads((PKG / asset / "package.json").read_text())
        mesh = trimesh.load(pkg["physics"]["canonical_mesh"]["path"],
                            process=False, force="mesh")
        hulls = [trimesh.load(h["path"], process=False, force="mesh")
                 for h in pkg["physics"]["collision_hulls"]]
        lo, hi = mesh.bounds
        ext = (hi - lo) * 1000

        surf = np.asarray(trimesh.sample.sample_surface(mesh, N, seed=0)[0])
        under = protrusion(surf, hulls)

        # sample the hull union's surface, then measure how far it is from the object
        hull_pts = []
        areas = np.array([float(h.area) for h in hulls])
        share = (areas / areas.sum() * N).astype(int)
        for h, k in zip(hulls, share):
            if k > 0:
                hull_pts.append(np.asarray(trimesh.sample.sample_surface(h, k, seed=0)[0]))
        hull_pts = np.vstack(hull_pts)
        # drop hull points that lie inside another hull -- they are interior seams
        keep = protrusion(hull_pts, hulls) > -1e-6
        hull_pts = hull_pts[keep]
        _, over, _ = trimesh.proximity.ProximityQuery(mesh).on_surface(hull_pts)

        vol_h = float(sum(abs(h.volume) for h in hulls))
        vol_c = float(abs(mesh.convex_hull.volume))
        print(f"{asset}  hulls={len(hulls):2d}  extents={ext[0]:6.1f}x{ext[1]:6.1f}x"
              f"{ext[2]:6.1f} mm  watertight={mesh.is_watertight}")
        print(f"      under: {100*(under>1e-4).mean():5.2f}% of surface outside, "
              f"worst {under.max()*1000:+6.2f} mm")
        print(f"      over : hull surface to object  mean {over.mean()*1000:6.2f} mm, "
              f"p99 {np.percentile(over,99)*1000:6.2f} mm, max {over.max()*1000:6.2f} mm")
        print(f"      volume: hulls {vol_h*1e6:8.1f} cm^3, mesh convex hull "
              f"{vol_c*1e6:8.1f} cm^3, ratio {vol_h/vol_c:5.3f}")
        out.append({"asset": asset, "hulls": len(hulls),
                    "extents_mm": ext.tolist(), "watertight": bool(mesh.is_watertight),
                    "under": {"frac_outside": float((under > 1e-4).mean()),
                              "worst_mm": float(under.max() * 1000)},
                    "over": {"mean_mm": float(over.mean() * 1000),
                             "p99_mm": float(np.percentile(over, 99) * 1000),
                             "max_mm": float(over.max() * 1000)},
                    "hull_volume_cm3": vol_h * 1e6,
                    "mesh_convex_hull_volume_cm3": vol_c * 1e6})
    Path("/root/asset_geom_report.json").write_text(json.dumps(out, indent=1))
    print("\nwrote /root/asset_geom_report.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
