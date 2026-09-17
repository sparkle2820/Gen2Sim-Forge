#!/usr/bin/env python
"""W5 step 4/6: the rigid transform that takes G01 (TRELLIS frame, can axis z,
already metric via the registration scale 0.0875762) into LIBERO's
tomato_sauce object frame (textured.obj x 0.01, can axis y).

The registration round recorded only the recovered scale, not the matrix, so
it is recomputed here with scale fixed (the meshes are both metric).  The
generated can is ~5 mm taller than the benchmark; after ICP (centre-aligned)
the object is shifted along the can axis so the BOTTOMS coincide -- the object
frame's contact with the table is what LIBERO's init states and the
bottom_site encode, and a centre-aligned taller can would start 2.5 mm inside
the table.  Everything that enters the scene (visual mesh, hulls, splat) gets
this same T, so the two faces stay bound by one frame.
"""
import json
import numpy as np
import trimesh
from scipy.spatial import cKDTree

GEN = "/root/w5_appearance/source/G01/G01.obj"
PHYS = "/root/w5_phys/generated/canonical.obj"
BENCH = "/root/openvla-oft/LIBERO/libero/libero/assets/stable_hope_objects/tomato_sauce/textured.obj"
OUT = "/root/x2/T_bench_from_gen.json"

gen = trimesh.load(GEN, process=False, force="mesh")
bench = trimesh.load(BENCH, process=False, force="mesh"); bench.apply_scale(0.01)
print("gen extents mm", np.round(gen.extents * 1000, 1).tolist(), "bench", np.round(bench.extents * 1000, 1).tolist(), flush=True)
best = None
for seed in (0, 1, 2):
    np.random.seed(seed)
    M, cost = trimesh.registration.mesh_other(gen, bench, samples=3000, scale=False, icp_first=10, icp_final=60)
    det = float(np.linalg.det(M[:3, :3]))
    print("seed %d: icp cost %.3e det %.4f" % (seed, cost, det), flush=True)
    if det > 0 and (best is None or cost < best[1]):
        best = (M, cost)
M, cost = best
aligned = gen.copy(); aligned.apply_transform(M)
# bottom alignment along the benchmark's can axis (y)
shift_y = float(bench.bounds[0][1] - aligned.bounds[0][1])
T = np.eye(4); T[1, 3] = shift_y
T = T @ M
aligned = gen.copy(); aligned.apply_transform(T)
phys = trimesh.load(PHYS, process=False, force="mesh"); phys.apply_transform(T)
# nearest-vertex distances (upper bound) after alignment
d_gb = cKDTree(aligned.vertices).query(bench.vertices)[0] * 1000
d_bg = cKDTree(bench.vertices).query(aligned.vertices)[0] * 1000
rec = {"T_bench_from_gen": T.tolist(), "icp_cost": float(cost), "det": float(np.linalg.det(T[:3, :3])),
       "bottom_shift_along_y_mm": shift_y * 1000,
       "aligned_extents_mm": (aligned.extents * 1000).tolist(), "aligned_bounds_mm": (aligned.bounds * 1000).tolist(),
       "bench_bounds_mm": (bench.bounds * 1000).tolist(), "phys_aligned_bounds_mm": (phys.bounds * 1000).tolist(),
       "bench_to_gen_mm_mean_p95": [float(d_gb.mean()), float(np.percentile(d_gb, 95))],
       "gen_to_bench_mm_mean_p95": [float(d_bg.mean()), float(np.percentile(d_bg, 95))],
       "note": "rigid (scale fixed at 1: G01.obj is already metric); ICP centre alignment then bottom alignment along y"}
json.dump(rec, open(OUT, "w"), indent=1)
print("aligned extents mm", np.round(aligned.extents * 1000, 1).tolist(), "bounds y %.1f..%.1f (bench %.1f..%.1f)" % (
    aligned.bounds[0][1] * 1000, aligned.bounds[1][1] * 1000, bench.bounds[0][1] * 1000, bench.bounds[1][1] * 1000))
print("shift %.2f mm; bench->gen %.2f / p95 %.2f mm; gen->bench %.2f / p95 %.2f mm" % (
    shift_y * 1000, d_gb.mean(), np.percentile(d_gb, 95), d_bg.mean(), np.percentile(d_bg, 95)))
print("wrote", OUT)
