"""Component structure of every arm, before deciding what counts as a stray.

"Keep the largest connected component" is safe for a mesh whose extra components are
1-32 faces of debris.  It is wrong for one whose parts are all real: the benchmark's
own visual mesh came back at 2.40 cm^3 under that rule, because LIBERO's textured.obj
is several genuine pieces and the biggest is not the whole can.

So the rule has to be "drop NEGLIGIBLE components", with the threshold read off the
data rather than assumed.
"""
from __future__ import annotations

import sys

import trimesh

ARMS = [
    ("benchmark", "/root/openvla-oft/LIBERO/libero/libero/assets/stable_hope_objects/"
                  "tomato_sauce/textured.obj"),
    ("t2_43", "/root/w5_gen/tomato_sauce_seed43.glb"),
    ("hy_42", "/root/hy3d_gen/tomato_sauce_seed42.glb"),
    ("hy_43", "/root/hy3d_gen/tomato_sauce_seed43.glb"),
    ("hy_44", "/root/hy3d_gen/tomato_sauce_seed44.glb"),
]


def biggest(p):
    sc = trimesh.load(p, process=False)
    g = list(sc.geometry.values()) if isinstance(sc, trimesh.Scene) else [sc]
    m = max((x for x in g if isinstance(x, trimesh.Trimesh)), key=lambda x: len(x.faces))
    m = m.copy()
    m.merge_vertices()
    return m


for tag, p in ARMS:
    m = biggest(p)
    comps = m.split(only_watertight=False)
    sizes = sorted((len(c.faces) for c in comps), reverse=True)
    total = len(m.faces)
    print("%-10s faces %8d  components %3d  sizes %s%s"
          % (tag, total, len(comps), sizes[:6], " ..." if len(sizes) > 6 else ""))
    print("             share of faces in the largest: %.4f%%; second largest: %.4f%%"
          % (100.0 * sizes[0] / total, 100.0 * (sizes[1] / total if len(sizes) > 1 else 0)))
    sys.stdout.flush()
