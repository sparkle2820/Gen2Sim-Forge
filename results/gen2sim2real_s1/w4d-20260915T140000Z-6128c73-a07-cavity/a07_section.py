"""Is A07's rim deficit physical, or an artifact of measuring width by vertices?

w1c measured "hull width" as the spread of hull VERTICES inside a height slab and
compared it against the same statistic on a 42522-face mesh. The mesh has dense
vertices there; a convex hull has sparse ones, and the widest point of a convex
cross-section generally lies on an edge, not at a vertex. The statistic is
therefore biased against the hulls by construction, and that bias has never been
measured.

This measures the same widths two ways on the same geometry:

  vertex-slab   -- w1c's rule, reproduced verbatim (vertices within +/-fh of z)
  cross-section -- the true cross-section at that height, via a plane section,
                   exact for dense and sparse meshes alike

Both take the UNION over hulls: all hull vertices stacked for the vertex rule,
all hull section points stacked for the section rule. (A first pass took the max
over individual hulls for the section rule, which made many-small-hull settings
look absurdly narrow; that was a bug in the metric, not a property of the
geometry.)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import trimesh

MESH = Path("/root/stage1a_run/canonical_asset/A07/canonical.obj")
AZ = (0.0, 30.0, 60.0, 90.0, 120.0, 150.0)


def vertex_slab_pts(vertices: np.ndarray, z: float, fh: float) -> np.ndarray:
    sel = np.abs(vertices[:, 2] - z) <= fh
    return vertices[sel] if sel.sum() >= 8 else vertices


def section_points(mesh: trimesh.Trimesh, z: float) -> np.ndarray:
    try:
        sec = mesh.section(plane_origin=[0.0, 0.0, z], plane_normal=[0.0, 0.0, 1.0])
    except Exception:  # noqa: BLE001
        return np.zeros((0, 3))
    if sec is None:
        return np.zeros((0, 3))
    return np.asarray(sec.vertices)


def extent_of(pts: np.ndarray, u: np.ndarray) -> float:
    if len(pts) == 0:
        return 0.0
    proj = pts @ u
    return float(proj.max() - proj.min())


def main() -> int:
    sweep_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/root/a07_sweep2")
    mesh = trimesh.load(MESH, process=False, force="mesh")
    lo, hi = mesh.bounds
    height_z = float(hi[2] - lo[2])
    fh = max(height_z * 0.2, 0.008)

    tags = sorted(p.name for p in sweep_dir.iterdir() if p.is_dir())
    print(f"{'setting':22s} {'hulls':>5} {'h':>4} "
          f"{'vtx mesh':>9} {'vtx hull':>9} {'vtx exc%':>9} | "
          f"{'sec mesh':>9} {'sec hull':>9} {'sec exc%':>9} {'sec mm':>9}")
    out = []
    for tag in tags:
        hull_files = sorted((sweep_dir / tag).glob("part_*.obj"))
        if not hull_files:
            continue
        hulls = [trimesh.load(f, process=False, force="mesh") for f in hull_files]
        allv = np.vstack([h.vertices for h in hulls])
        for hf in (0.5, 0.7):
            grasp_z = max(0.002 + height_z * hf, fh + 0.003)
            z_mesh = grasp_z - (-float(lo[2]) + 0.002)
            mesh_sec = section_points(mesh, z_mesh)
            parts = [p for p in (section_points(h, z_mesh) for h in hulls) if len(p)]
            hull_sec = np.vstack(parts) if parts else np.zeros((0, 3))
            mv_pts = vertex_slab_pts(mesh.vertices, z_mesh, fh)
            hv_pts = vertex_slab_pts(allv, z_mesh, fh)
            worst_v = worst_s = None
            for az in AZ:
                u = np.array([math.cos(math.radians(az)), math.sin(math.radians(az)), 0.0])
                mv, hv = extent_of(mv_pts, u), extent_of(hv_pts, u)
                ms, hs = extent_of(mesh_sec, u), extent_of(hull_sec, u)
                if worst_v is None or (hv - mv) > worst_v[1]:
                    worst_v = (mv, hv - mv, hv)
                if worst_s is None or (hs - ms) > worst_s[1]:
                    worst_s = (ms, hs - ms, hs)
            mv, ev, hv = worst_v
            ms, es, hs = worst_s
            pv = 100 * ev / mv if mv else float("nan")
            ps = 100 * es / ms if ms else float("nan")
            print(f"{tag:22s} {len(hulls):>5} {hf:>4.1f} "
                  f"{mv:>9.4f} {hv:>9.4f} {pv:>8.1f}% | "
                  f"{ms:>9.4f} {hs:>9.4f} {ps:>8.1f}% {es*1000:>8.1f}mm")
            out.append({"tag": tag, "hulls": len(hulls), "height_fraction": hf,
                        "vertex_slab": {"mesh_m": mv, "hull_m": hv,
                                        "excess_m": ev, "excess_pct": pv},
                        "cross_section": {"mesh_m": ms, "hull_m": hs,
                                          "excess_m": es, "excess_pct": ps}})
    (sweep_dir / "section_vs_vertex.json").write_text(json.dumps(out, indent=1))
    print(f"\nwrote {sweep_dir/'section_vs_vertex.json'}")
    print("vtx = w1c rule (vertices in slab); sec = true cross-section; both union over hulls")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
