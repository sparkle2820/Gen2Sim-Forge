"""What exactly makes the Hunyuan3D meshes non-watertight?

`fill_holes` changed neither their Euler number nor their volume, so the defect is not
a boundary loop.  trimesh calls a mesh watertight only when every edge has exactly two
faces, so the candidates are: more than one connected component, edges shared by more
than two faces, or degenerate faces.  Euler 4 / -3 / 6 against 2 for a closed genus-0
surface is a small enough discrepancy that naming it should be possible.

This names it, and tests the one repair that follows from each diagnosis.
"""
from __future__ import annotations

import glob
import json

import numpy as np
import trimesh


def biggest(p):
    sc = trimesh.load(p, process=False)
    g = list(sc.geometry.values()) if isinstance(sc, trimesh.Scene) else [sc]
    m = max((x for x in g if isinstance(x, trimesh.Trimesh)), key=lambda x: len(x.faces))
    m = m.copy()
    m.merge_vertices()
    return m


def diag(m, label):
    e = m.edges_sorted
    uniq, counts = np.unique(e, axis=0, return_counts=True)
    boundary = int((counts == 1).sum())
    nonmanifold = int((counts > 2).sum())
    comps = m.split(only_watertight=False)
    degenerate = int((~m.nondegenerate_faces()).sum())
    dup = int(len(m.faces) - len(np.unique(np.sort(m.faces, axis=1), axis=0)))
    print("  %-22s V %7d  F %7d  euler %6d  components %3d  boundary-edges %5d  "
          "non-manifold-edges %5d  degenerate %4d  duplicate-faces %4d"
          % (label, len(m.vertices), len(m.faces), m.euler_number, len(comps),
             boundary, nonmanifold, degenerate, dup), flush=True)
    return {"vertices": int(len(m.vertices)), "faces": int(len(m.faces)),
            "euler": int(m.euler_number), "components": len(comps),
            "boundary_edges": boundary, "nonmanifold_edges": nonmanifold,
            "degenerate_faces": degenerate, "duplicate_faces": dup,
            "component_face_counts": sorted((len(c.faces) for c in comps), reverse=True)[:6],
            "watertight": bool(m.is_watertight),
            "volume_cm3": float(abs(m.volume) * 1e6)}


def main() -> int:
    out = []
    for p in sorted(glob.glob("/root/hy3d_gen/tomato_sauce_seed*.glb")):
        name = p.rsplit("/", 1)[1]
        print("== %s" % name, flush=True)
        m = biggest(p)
        m.apply_scale({"tomato_sauce_seed42.glb": 0.048273348711362976,
                       "tomato_sauce_seed43.glb": 0.0465878094682901,
                       "tomato_sauce_seed44.glb": 0.04772791846578998}[name])
        rec = {"file": p, "as_loaded": diag(m, "as loaded")}

        # repair 1: keep only the largest connected component
        comps = m.split(only_watertight=False)
        big = max(comps, key=lambda c: len(c.faces)) if len(comps) > 1 else m.copy()
        rec["largest_component"] = diag(big, "largest component")

        # repair 2: on top of that, drop degenerate/duplicate faces and re-fill
        f = big.copy()
        f.update_faces(f.nondegenerate_faces())
        f.update_faces(f.unique_faces())
        f.remove_unreferenced_vertices()
        trimesh.repair.fill_holes(f)
        trimesh.repair.fix_normals(f)
        rec["cleaned"] = diag(f, "cleaned + filled")
        out.append(rec)
        print(flush=True)
    json.dump(out, open("/root/hy3d_gen/topodiag.json", "w"), indent=1)
    n = sum(r["cleaned"]["watertight"] for r in out)
    print("cleaned meshes watertight: %d of %d" % (n, len(out)))
    if n:
        v = np.array([r["cleaned"]["volume_cm3"] for r in out if r["cleaned"]["watertight"]])
        print("their volumes: %s cm^3, spread %.2f (%.1f%% of mean); benchmark 236.98 raw"
              % ([round(x, 2) for x in v], v.max() - v.min(), 100 * (v.max() - v.min()) / v.mean()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
