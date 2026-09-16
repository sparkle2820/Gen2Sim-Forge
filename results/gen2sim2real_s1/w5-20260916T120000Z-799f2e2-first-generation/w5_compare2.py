"""Re-check topology after merging duplicate vertices.

The first pass loaded with `process=False` and reported the benchmark asset as
non-watertight with Euler 28588 -- which is exactly its face count, because
85764 = 3 x 28588: the OBJ stores every triangle with its own three vertices, as
texture-mapped exports do. That is a triangle soup, and a triangle soup is
trivially "not watertight" no matter what the surface is. Merging first is the
only way the question means anything.
"""
import json
from pathlib import Path

import numpy as np
import trimesh

GT = Path("/root/openvla-oft/LIBERO/libero/libero/assets/stable_hope_objects/"
          "tomato_sauce/textured.obj")
GEN = Path("/root/w5_gen")


def biggest(p):
    sc = trimesh.load(str(p), process=False)
    g = list(sc.geometry.values()) if isinstance(sc, trimesh.Scene) else [sc]
    return max((x for x in g if isinstance(x, trimesh.Trimesh)),
               key=lambda x: len(x.faces))


def row(name, m):
    before = (int(len(m.vertices)), int(len(m.faces)),
              bool(m.is_watertight), int(m.euler_number))
    m = m.copy()
    m.merge_vertices()
    after = (int(len(m.vertices)), int(len(m.faces)),
             bool(m.is_watertight), int(m.euler_number))
    print("%-34s raw %8dv %8df wt=%-5s euler=%-7d | merged %8dv %8df "
          "wt=%-5s euler=%-7d" % (name, *before, *after), flush=True)
    return {"name": name, "raw": before, "merged": after}


def main():
    rows = [row("libero tomato_sauce (truth)", biggest(GT))]
    for p in sorted(GEN.glob("tomato_sauce_seed*.glb")):
        rows.append(row(p.stem, biggest(p)))
    Path("/root/w5_gen/topology.json").write_text(json.dumps(rows, indent=1))
    print("\nwrote /root/w5_gen/topology.json")


if __name__ == "__main__":
    main()
