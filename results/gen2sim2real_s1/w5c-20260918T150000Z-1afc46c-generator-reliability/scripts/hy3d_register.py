"""Recover the metric scale of each Hunyuan3D mesh, the same way W5 did for TRELLIS.2.

Generative 3D models output a normalised mesh with no metric scale (plan risk 2).  W5
got TRELLIS.2's by ICP-registering each seed onto the LIBERO benchmark mesh and reading
the recovered scale (`w5_register.py`, `register.json`).  The competing generator has to
get its scale the same way or the volumes are not comparable.

Emits the ARMS json `w5c_s2_seeds.py` reads, so both generators meet the identical S2.
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time

import numpy as np
import trimesh

GT_OBJ = ("/root/openvla-oft/LIBERO/libero/libero/assets/stable_hope_objects/"
          "tomato_sauce/textured.obj")
GT_SCALE = 0.01
GEN_GLOB = "/root/hy3d_gen/tomato_sauce_seed*.glb"
OUT = "/root/hy3d_gen/register.json"


def biggest(p: str) -> trimesh.Trimesh:
    sc = trimesh.load(p, process=False)
    g = list(sc.geometry.values()) if isinstance(sc, trimesh.Scene) else [sc]
    m = max((x for x in g if isinstance(x, trimesh.Trimesh)), key=lambda x: len(x.faces))
    m = m.copy()
    m.merge_vertices()
    return m


def main() -> int:
    gt = biggest(GT_OBJ)
    gt.apply_scale(GT_SCALE)
    rows, arms = [], [["benchmark", GT_OBJ, GT_SCALE]]
    for p in sorted(glob.glob(GEN_GLOB)):
        gen = biggest(p)
        t = time.perf_counter()
        # same call W5 used: mesh_other aligns `gen` ONTO `gt`, solving for scale
        matrix, cost = trimesh.registration.mesh_other(gen, gt, samples=2000, scale=True,
                                                       icp_first=10, icp_final=50)
        secs = time.perf_counter() - t
        scale = float(abs(np.linalg.det(matrix[:3, :3])) ** (1.0 / 3.0))
        g = gen.copy()
        g.apply_transform(matrix)
        from scipy.spatial import cKDTree
        d_gt2g = cKDTree(g.vertices).query(gt.vertices)[0] * 1000.0
        d_g2gt = cKDTree(gt.vertices).query(g.vertices)[0] * 1000.0
        tag = "hy" + os.path.basename(p).split("seed")[1].split(".")[0]
        rec = {"tag": tag, "file": p, "align_s": round(secs, 1), "icp_cost": float(cost),
               "metres_per_unit_box": scale,
               "raw_watertight": bool(gen.is_watertight), "raw_euler": int(gen.euler_number),
               "raw_faces": int(len(gen.faces)),
               "aligned_extents_mm": [float(v) * 1000 for v in (g.bounds[1] - g.bounds[0])],
               "benchmark_extents_mm": [float(v) * 1000 for v in (gt.bounds[1] - gt.bounds[0])],
               "bench_to_gen_mm": {"mean": float(d_gt2g.mean()),
                                   "p99": float(np.percentile(d_gt2g, 99)),
                                   "max": float(d_gt2g.max())},
               "gen_to_bench_mm": {"mean": float(d_g2gt.mean()),
                                   "p99": float(np.percentile(d_g2gt, 99)),
                                   "max": float(d_g2gt.max())}}
        rows.append(rec)
        arms.append([tag, p, scale])
        print("%-8s icp %.2e  scale %.6f m/unit  raw wt=%-5s euler=%-7d  "
              "bench->gen %.2f/%.2f mm  gen->bench %.2f/%.2f mm"
              % (tag, cost, scale, gen.is_watertight, gen.euler_number,
                 rec["bench_to_gen_mm"]["mean"], rec["bench_to_gen_mm"]["p99"],
                 rec["gen_to_bench_mm"]["mean"], rec["gen_to_bench_mm"]["p99"]), flush=True)
    json.dump({"rows": rows, "arms": arms}, open(OUT, "w"), indent=1)
    print("\nARMS=" + json.dumps(arms))
    print("wrote " + OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
