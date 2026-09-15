"""Does the voxel grid put the dome on A01's face, and does resolution remove it?

A01's gripped face bulges 0.858 mm over 44.6 mm. The object is 82.9 mm long and
CoACD preprocesses it at `preprocess_resolution=50` because the canonical mesh
is not watertight -- about 1.66 mm per voxel, the same order as the dome. If the
grid is the cause, raising the resolution should flatten the face; if the dome
survives, it belongs to the mesh and the fix is elsewhere.

The raw mesh's own convex hull is measured too, as the floor: for an object
whose CoACD result is a single hull with exactly the bounding box's volume, that
hull is what a perfect decomposition would return.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import trimesh

MESH = Path("/root/stage1a_run/canonical_asset/A01/canonical.obj")
OUT = Path("/root/a01_dome")


def dome(hull: trimesh.Trimesh, u=np.array([1.0, 0, 0]), tol_deg=10.0):
    n = np.asarray(hull.face_normals)
    sel = np.degrees(np.arccos(np.clip(n @ u, -1, 1))) < tol_deg
    if sel.sum() == 0:
        return None
    p = np.asarray(hull.vertices)[np.unique(np.asarray(hull.faces)[sel].ravel())]
    c = p.mean(axis=0)
    _, _, vt = np.linalg.svd(p - c)
    nrm = vt[2] if np.dot(vt[2], u) > 0 else -vt[2]
    d = (p - c) @ nrm
    ext = float(np.linalg.norm(np.ptp(p - np.outer(d, nrm), axis=0)))
    return {"facets": int(sel.sum()), "patch_mm": ext * 1000,
            "dome_mm": float(d.max() - d.min()) * 1000,
            "rms_mm": float(np.sqrt((d ** 2).mean())) * 1000}


def main() -> int:
    import coacd
    OUT.mkdir(parents=True, exist_ok=True)
    mesh = trimesh.load(MESH, process=False, force="mesh")
    print(f"A01 mesh {len(mesh.vertices)} verts, watertight={mesh.is_watertight}, "
          f"extents {np.round((mesh.bounds[1]-mesh.bounds[0])*1000,1)} mm")
    ch = mesh.convex_hull
    r = dome(ch)
    print(f"{'raw mesh convex hull':28s} hulls=  1          "
          f"patch {r['patch_mm']:6.1f} mm  dome {r['dome_mm']:6.3f} mm  "
          f"rms {r['rms_mm']:6.3f} mm  vol {abs(ch.volume)*1e6:7.2f} cm^3")

    base = dict(threshold=0.05, max_convex_hull=-1, preprocess_mode="auto",
                preprocess_resolution=50, resolution=2000, mcts_nodes=20,
                mcts_iterations=150, mcts_max_depth=3, seed=0,
                real_metric=True, merge=True, max_ch_vertex=256,
                apx_mode="ch", decimate=False, extrude=False,
                extrude_margin=0.01, pca=False)
    rows = []
    for tag, params in (("shipped_pr50", dict(base)),
                        ("pr75", {**base, "preprocess_resolution": 75}),
                        ("pr100", {**base, "preprocess_resolution": 100})):
        d = OUT / tag
        d.mkdir(exist_ok=True)
        t0 = time.perf_counter()
        parts = coacd.run_coacd(coacd.Mesh(mesh.vertices, mesh.faces), **params)
        secs = time.perf_counter() - t0
        hulls = []
        for i, (v, f) in enumerate(parts):
            h = trimesh.Trimesh(vertices=np.asarray(v), faces=np.asarray(f), process=False)
            h.export(d / f"part_{i:03d}.obj")
            hulls.append(h)
        best = max((dome(h) for h in hulls if dome(h)), key=lambda x: x["patch_mm"])
        vol = sum(abs(h.volume) for h in hulls)
        print(f"{tag:28s} hulls={len(hulls):3d} {secs:6.1f}s  "
              f"patch {best['patch_mm']:6.1f} mm  dome {best['dome_mm']:6.3f} mm  "
              f"rms {best['rms_mm']:6.3f} mm  vol {vol*1e6:7.2f} cm^3")
        rows.append({"tag": tag, "params": params, "hulls": len(hulls),
                     "seconds": secs, "face": best, "volume_cm3": vol * 1e6})
    (OUT / "dome.json").write_text(json.dumps(
        {"raw_convex_hull": r, "raw_convex_hull_volume_cm3": abs(ch.volume) * 1e6,
         "rows": rows}, indent=1))
    print(f"\nwrote {OUT/'dome.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
