"""Is the decimated mesh really open, or just unmerged?

Every decimation target came back `watertight=False` on both assets, while the
same call on an icosphere stayed closed. A decimator that returns duplicated
vertices produces exactly that signature: the surface is intact but no two
triangles share a vertex index, so every edge looks like a boundary.
`merge_vertices` distinguishes the two cases -- it cannot close a real hole.
"""
import numpy as np, trimesh
from pathlib import Path

for tag in ("benchmark", "generated"):
    ref = trimesh.load("/root/w5_phys/%s/canonical.obj" % tag, process=False, force="mesh")
    print("%-10s reference %7d v %7d f wt=%s euler=%d"
          % (tag, len(ref.vertices), len(ref.faces), ref.is_watertight, ref.euler_number), flush=True)
    for tgt in (200000, 60000, 20000, 5000):
        if tgt >= len(ref.faces):
            continue
        d = ref.simplify_quadric_decimation(face_count=tgt)
        raw = (len(d.vertices), len(d.faces), d.is_watertight, d.euler_number)
        m = d.copy(); m.merge_vertices()
        mg = (len(m.vertices), len(m.faces), m.is_watertight, m.euler_number)
        pr = d.copy(); pr.process(validate=True); trimesh.repair.fill_holes(pr)
        print("   %6d  raw %7dv %7df wt=%-5s euler=%-6d | merged %7dv %7df wt=%-5s euler=%-6d | +fill_holes wt=%-5s euler=%d"
              % (tgt, *raw, *mg, pr.is_watertight, pr.euler_number), flush=True)
