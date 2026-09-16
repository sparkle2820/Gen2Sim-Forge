"""Which fill actually makes the generated can solid rather than a shell?

The default `VoxelGrid.fill()` floods from outside and marks the rest as
interior. That needs the surface to be closed: the generated mesh has 4127
topological defects, so the flood leaks through them and only the surface voxels
survive -- a one-voxel shell, watertight by construction and 10x too light.

`orthographic` fills a voxel when it is between surface voxels along all three
axes, which does not depend on the surface being closed.
"""
import numpy as np, trimesh

for tag, p, s in (("benchmark",
                   "/root/openvla-oft/LIBERO/libero/libero/assets/stable_hope_objects/tomato_sauce/textured.obj", 0.01),
                  ("generated", "/root/w5_gen/tomato_sauce_seed43.glb", 0.0875762)):
    sc = trimesh.load(p, process=False)
    g = list(sc.geometry.values()) if isinstance(sc, trimesh.Scene) else [sc]
    m = max((x for x in g if isinstance(x, trimesh.Trimesh)), key=lambda x: len(x.faces))
    m = m.copy(); m.merge_vertices(); m.apply_scale(s)
    pitch = float(np.linalg.norm(m.bounds[1]-m.bounds[0]))/256
    bbox = float(np.prod(m.bounds[1]-m.bounds[0]))
    base = m.voxelized(pitch=pitch)
    print("%-10s bbox %.1f cm^3  surface voxels %d" % (tag, bbox*1e6, base.filled_count), flush=True)
    for method in ("base", "orthographic", "holes"):
        try:
            vg = m.voxelized(pitch=pitch).fill(method=method)
            r = vg.marching_cubes; r.apply_transform(vg.transform)
            print("   %-13s filled %8d  -> %8d faces wt=%-5s volume %7.2f cm^3 (%.0f%% of bbox)"
                  % (method, vg.filled_count, len(r.faces), r.is_watertight,
                     abs(r.volume)*1e6, 100*abs(r.volume)/bbox), flush=True)
        except Exception as e:
            print("   %-13s FAILED %s: %s" % (method, type(e).__name__, str(e)[:70]), flush=True)
