#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""块数 → 内部净空 的扫描。在**临时目录**里分解，绝不碰活资产。

要证伪的假说：薄壁容器的代价来自「凸包比手工薄壁盒胖，内部净空被吃掉」。
若成立，净空应随块数单调上升（块越多越能贴合薄壁），
于是 cap 有最优值，且 C2（42 块）该比 C11（5 块）净空更好。
若净空与块数无关，假说被否。
"""
import os, sys, glob, json, time
import numpy as np, trimesh
sys.path.insert(0, "/root")
if os.environ.get("OMP_NUM_THREADS") != "1":
    sys.exit("必须 OMP_NUM_THREADS=1")
import libero_collision as LC
from libero_swap import object_dir, ASSETS, BACKUP

NZ, NA, NR = 24, 16, 60

def clearance_of(meshes):
    lo = np.min([m.bounds[0] for m in meshes], axis=0)
    hi = np.max([m.bounds[1] for m in meshes], axis=0)
    c = (lo + hi) / 2.0
    R = float(max(hi[0]-lo[0], hi[1]-lo[1])) / 2.0
    zs = np.linspace(lo[2]+(hi[2]-lo[2])*0.05, hi[2]-(hi[2]-lo[2])*0.05, NZ)
    ang = np.linspace(0, 2*np.pi, NA, endpoint=False); rs = np.linspace(0, R, NR)
    best = 0.0
    for z in zs:
        pts = np.array([[c[0]+r*np.cos(a), c[1]+r*np.sin(a), z] for a in ang for r in rs])
        solid = np.zeros(len(pts), bool)
        for m in meshes:
            try: solid |= m.contains(pts)
            except Exception: pass
        solid = solid.reshape(NA, NR)
        per = [rs[np.argmax(solid[k])] if solid[k].any() else rs[-1] for k in range(NA)]
        best = max(best, float(min(per)))
    return best

def run(name, caps):
    x = sorted(glob.glob(os.path.join(object_dir(name), "*.xml")))[0]
    bx = os.path.join(BACKUP, os.path.relpath(x, ASSETS))
    # 原件净空
    src = open("/root/c11_gate.py").read().split("rows = []")[0]
    ns = {}; exec(compile(src, "c11_gate", "exec"), ns)
    orig = clearance_of(ns["collider_meshes"](bx))
    vis = LC.visual_mesh_of(bx)
    print(f"{name}: 原件净空 {orig*1000:.1f} mm，视觉 {len(vis.faces)} 面")
    rows = [dict(cap=None, hulls=None, mm=round(orig*1000, 1), sec=0, tag="原件")]
    import coacd
    for cap in caps:
        t0 = time.time()
        m = vis.copy(); m.merge_vertices(merge_tex=True, merge_norm=True)
        cm = coacd.Mesh(np.asarray(m.vertices, float), np.asarray(m.faces, np.int32))
        parts = coacd.run_coacd(cm, threshold=0.05, seed=0, real_metric=False, merge=True,
                                max_convex_hull=cap, mcts_max_depth=5, mcts_nodes=40,
                                mcts_iterations=250, pca=True,
                                preprocess_resolution=50, resolution=2000)
        hulls = [trimesh.Trimesh(vertices=np.asarray(V), faces=np.asarray(F), process=False)
                 for V, F in parts]
        cl = clearance_of(hulls)
        vol = sum(float(h.volume) for h in hulls) * 1e6
        dt = time.time() - t0
        print(f"  cap={cap:3d} → {len(hulls):3d} 块  净空 {cl*1000:6.1f} mm "
              f"({100*(cl-orig)/orig:+6.1f}%)  体积 {vol:7.1f} cm3  {dt:.0f}s", flush=True)
        rows.append(dict(cap=cap, hulls=len(hulls), mm=round(cl*1000, 1),
                         vol_cm3=round(vol, 1), sec=round(dt, 1)))
    return rows

res = {}
for name in ["basket"]:
    res[name] = run(name, [5, 10, 20, 42, 80])
json.dump(res, open("/root/cap_sweep.json", "w"), ensure_ascii=False, indent=1)
print("\n写出 /root/cap_sweep.json")
