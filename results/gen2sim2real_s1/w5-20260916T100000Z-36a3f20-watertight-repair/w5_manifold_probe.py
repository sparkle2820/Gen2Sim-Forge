"""Why does the manifold union come back empty instead of complaining?

`trimesh.boolean.union([mesh], engine="manifold", check_volume=False)` returned a
0-face mesh in 0.1 s for all three inputs. An empty result that does not raise is
the worst of both: the caller gets something mesh-shaped and the pipeline carries
on. This asks manifold3d directly what it thinks of the input.
"""
import sys

import numpy as np
import trimesh

p = sys.argv[1]
scene = trimesh.load(p, process=False)
geoms = list(scene.geometry.values()) if isinstance(scene, trimesh.Scene) else [scene]
m = max((g for g in geoms if isinstance(g, trimesh.Trimesh)), key=lambda g: len(g.faces))
print("input: %d verts %d faces watertight=%s winding=%s"
      % (len(m.vertices), len(m.faces), m.is_watertight, m.is_winding_consistent))

import manifold3d
mesh_in = manifold3d.Mesh(np.ascontiguousarray(m.vertices, dtype=np.float32),
                          np.ascontiguousarray(m.faces, dtype=np.uint32))
man = manifold3d.Manifold(mesh_in)
print("manifold status:", man.status())
print("manifold num_tri:", man.num_tri(), " num_vert:", man.num_vert())
print("manifold volume:", man.volume() if man.num_tri() else None)
print("is_empty:", man.is_empty())

# what trimesh does with check_volume=True
try:
    u = trimesh.boolean.union([m.copy()], engine="manifold", check_volume=True)
    print("check_volume=True ->", len(u.faces), "faces")
except Exception as exc:
    print("check_volume=True raises:", type(exc).__name__, str(exc)[:200])
