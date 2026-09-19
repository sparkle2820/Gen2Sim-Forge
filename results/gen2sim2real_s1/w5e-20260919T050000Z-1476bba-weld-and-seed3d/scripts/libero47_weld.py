"""Re-check `asset_gates.check_watertight`'s baseline claim under the correct weld.

The gate's docstring says:

    ⚠ The VISUAL mesh is deliberately not gated on closure. Measured on the
    baseline: 0 of 47 LIBERO object meshes are watertight, so a gate on the
    visual mesh would refuse LIBERO itself.

That number decides a gate's design, and it was almost certainly measured the way
everything else in this line was -- with `trimesh`'s default `merge_vertices()`, which
does not merge vertices a mesh duplicated at identical coordinates to carry separate
UV or normal data.  Every UV seam then reads as a pair of boundary edges.  On
`tomato_sauce` that was the difference between "not watertight, Euler 69, 3718 boundary
edges" and "watertight, Euler 2, zero boundary edges".

This counts every LIBERO object mesh both ways.
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import trimesh

ROOTS = ["/root/openvla-oft/LIBERO/libero/libero/assets/stable_hope_objects",
         "/root/openvla-oft/LIBERO/libero/libero/assets/stable_scanned_objects",
         "/root/openvla-oft/LIBERO/libero/libero/assets/turbosquid_objects"]
OUT = "/root/libero47_weld.json"


def load(path):
    sc = trimesh.load(path, process=False)
    g = list(sc.geometry.values()) if isinstance(sc, trimesh.Scene) else [sc]
    g = [x for x in g if isinstance(x, trimesh.Trimesh) and len(x.faces)]
    if not g:
        return None
    return max(g, key=lambda x: len(x.faces)).copy()


def measure(m):
    _, c = np.unique(m.edges_sorted, axis=0, return_counts=True)
    return {"vertices": int(len(m.vertices)), "faces": int(len(m.faces)),
            "watertight": bool(m.is_watertight), "euler": int(m.euler_number),
            "boundary_edges": int((c == 1).sum()),
            "nonmanifold_edges": int((c > 2).sum())}


def main() -> int:
    paths = []
    for r in ROOTS:
        paths += sorted(glob.glob(os.path.join(r, "*", "textured.obj")))
        paths += sorted(glob.glob(os.path.join(r, "*", "*.obj")))
    seen, uniq = set(), []
    for p in paths:
        d = os.path.dirname(p)
        if d in seen or "_col" in os.path.basename(p) or "/collision/" in p:
            continue
        seen.add(d)
        uniq.append(p)
    print("found %d candidate object meshes under %d roots" % (len(uniq), len(ROOTS)),
          flush=True)

    rows = []
    for p in uniq:
        m = load(p)
        if m is None:
            continue
        a = m.copy(); a.merge_vertices()
        b = m.copy(); b.merge_vertices(merge_tex=True, merge_norm=True)
        rec = {"path": p, "name": os.path.basename(os.path.dirname(p)),
               "default_weld": measure(a), "position_weld": measure(b)}
        rows.append(rec)
        print("%-28s default: wt=%-5s euler %6d boundary %6d | position: wt=%-5s "
              "euler %6d boundary %6d  V %d->%d"
              % (rec["name"], rec["default_weld"]["watertight"], rec["default_weld"]["euler"],
                 rec["default_weld"]["boundary_edges"], rec["position_weld"]["watertight"],
                 rec["position_weld"]["euler"], rec["position_weld"]["boundary_edges"],
                 rec["default_weld"]["vertices"], rec["position_weld"]["vertices"]),
              flush=True)
        sys.stdout.flush()

    n = len(rows)
    wa = sum(r["default_weld"]["watertight"] for r in rows)
    wb = sum(r["position_weld"]["watertight"] for r in rows)
    print("\n=== watertight under the DEFAULT weld:  %d of %d" % (wa, n))
    print("=== watertight under the POSITION weld: %d of %d" % (wb, n))
    eul2 = sum(r["position_weld"]["euler"] == 2 for r in rows)
    print("=== closed genus-0 (Euler 2) under the position weld: %d of %d" % (eul2, n))
    json.dump({"n": n, "watertight_default_weld": wa, "watertight_position_weld": wb,
               "euler2_position_weld": eul2, "rows": rows}, open(OUT, "w"), indent=1)
    print("wrote %s" % OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
