"""Topology of the Seed3D 2.0 mesh, on the same measures as the other two generators."""
import sys

import numpy as np
import trimesh

for p in sys.argv[1:]:
    sc = trimesh.load(p, process=False)
    g = list(sc.geometry.values()) if isinstance(sc, trimesh.Scene) else [sc]
    m = max(g, key=lambda x: len(x.faces)).copy()
    m.merge_vertices()
    _, c = np.unique(m.edges_sorted, axis=0, return_counts=True)
    # split() gets the process OOM-killed on a mesh with hundreds of thousands of
    # boundary edges (measured on TRELLIS.2 output), so it is gated on the cheap count
    if int((c == 1).sum()) > 1000:
        comps, sizes = [m], ["split skipped: too many boundary edges"]
    else:
        comps = m.split(only_watertight=False)
        sizes = sorted((len(x.faces) for x in comps), reverse=True)[:5]
    print("%-34s geoms %d  faces %7d  wt=%-5s euler %6d  boundary %6d  nonmanifold %5d  "
          "components %3d %s  extents %s"
          % (p.rsplit("/", 1)[-1], len(g), len(m.faces), m.is_watertight, m.euler_number,
             int((c == 1).sum()), int((c > 2).sum()), len(comps), sizes,
             [round(float(v), 4) for v in (m.bounds[1] - m.bounds[0])]), flush=True)
