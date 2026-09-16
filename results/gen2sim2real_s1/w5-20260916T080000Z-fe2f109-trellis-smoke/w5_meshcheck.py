"""What does TRELLIS.2 actually hand to the physicalisation step?

W5 step 2 makes `manifold3d` watertight repair a HARD gate, because W5b prints
the mesh. Whether that gate is a formality or the main event depends on what
comes out of the generator, and that has never been measured here -- the three
LIBERO scans already in the asset packages are all non-watertight, so it should
not be assumed either way.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import trimesh


def main() -> int:
    out = []
    for p in sorted(Path("/root/w5_trellis").glob("sample_*.glb"),
                    key=lambda q: q.stat().st_size):   # cheapest first
        scene = trimesh.load(str(p), process=False)
        geoms = (list(scene.geometry.values())
                 if isinstance(scene, trimesh.Scene) else [scene])
        for i, m in enumerate(geoms):
            if not isinstance(m, trimesh.Trimesh):
                continue
            ext = (m.bounds[1] - m.bounds[0])
            print("%-26s geom%d  %8d verts %8d faces  extents=%s"
                  % (p.name, i, len(m.vertices), len(m.faces),
                     [round(float(v), 3) for v in ext]), flush=True)
            # `split()` is deliberately NOT called: on the 14 M-face 1024 mesh it
            # ran past 11 minutes with nothing to show, and the component count
            # is not what the watertight gate turns on
            wt = bool(m.is_watertight)
            print("    watertight=%s" % wt, flush=True)
            rec = {"file": p.name, "glb_bytes": p.stat().st_size,
                   "geometry": i, "vertices": int(len(m.vertices)),
                   "faces": int(len(m.faces)), "watertight": wt,
                   "winding_consistent": bool(m.is_winding_consistent),
                   "volume_cm3": float(abs(m.volume) * 1e6) if wt else None,
                   "euler_number": int(m.euler_number),
                   "extents": [float(v) for v in ext]}
            print("    winding=%s euler=%s volume_cm3=%s"
                  % (rec["winding_consistent"], rec["euler_number"],
                     rec["volume_cm3"]), flush=True)
            out.append(rec)
    Path("/root/w5_trellis/meshcheck.json").write_text(json.dumps(out, indent=1))
    print("\nwrote /root/w5_trellis/meshcheck.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
