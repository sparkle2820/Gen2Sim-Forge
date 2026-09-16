"""Voxel repair, with the grid transform actually applied.

`VoxelGrid.marching_cubes` returns the surface in GRID INDEX coordinates. The
first pass exported that directly, so the meshes came out ~64-384x too large and
the deviation table read 22 metres on a unit-box model. Topology (watertight,
Euler) is scale-invariant and those numbers stood; volume and distance were
meaningless. `vg.transform` puts it back in the model's frame.
"""
import sys, time
import numpy as np
import trimesh

d = int(sys.argv[1])
sc = trimesh.load("/root/w5_trellis/sample_512.glb", process=False)
g = list(sc.geometry.values()) if isinstance(sc, trimesh.Scene) else [sc]
m = max((x for x in g if isinstance(x, trimesh.Trimesh)), key=lambda x: len(x.faces))
t = time.perf_counter()
vg = m.voxelized(pitch=1.0 / d).fill()
r = vg.marching_cubes
r.apply_transform(vg.transform)
secs = time.perf_counter() - t
print("1/%-4d %6.1fs %8d faces watertight=%s euler=%d extents=%s volume=%.6f"
      % (d, secs, len(r.faces), r.is_watertight, r.euler_number,
         [round(float(v), 3) for v in (r.bounds[1] - r.bounds[0])],
         abs(r.volume)), flush=True)
r.export("/root/w5_trellis/repaired_512_%d.ply" % d)
