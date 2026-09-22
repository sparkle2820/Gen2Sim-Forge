#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""C12：按**实测内部净空**逐档路由的碰撞体。

与 C11 的区别：C11 用「原件基元数」当预算——那是诊断，工厂里没有原件可抄。
C12 只用**可在工厂内部测得的量**：把候选分解与原视觉网格的内部净空相比，
不达标就换下一档。符合横向「route on result, not on descriptors」的原则
（他们测过：最好的描述子只覆盖 19 件里的 12 件）。

判据：净空损失 <= TOL 即通过。原件不参与判定（工厂没有原件），
基准取**视觉网格本身**的净空——它才是资产的真实内腔。

阶梯从粗到细：块越多越能贴合薄壁，但机时也越贵，所以先便宜的。
"""
import os, sys, glob, json, time
import numpy as np, trimesh
import xml.etree.ElementTree as ET
if os.environ.get("OMP_NUM_THREADS") != "1":
    sys.exit("必须 OMP_NUM_THREADS=1")
sys.path.insert(0, "/root")
import libero_collision as LC
from libero_swap import CATS, object_dir, ASSETS, BACKUP

TOL = 0.10          # 净空损失容差
NZ, NA, NR = 20, 16, 50
LADDER = [("standard", 0.05, 42), ("mid", 0.02, 80), ("thin_wall", 0.01, 150)]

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

def decompose(vis, thr, cap):
    import coacd
    m = vis.copy(); m.merge_vertices(merge_tex=True, merge_norm=True)
    cm = coacd.Mesh(np.asarray(m.vertices, float), np.asarray(m.faces, np.int32))
    parts = coacd.run_coacd(cm, threshold=thr, seed=0, real_metric=False, merge=True,
                            max_convex_hull=cap, mcts_max_depth=5, mcts_nodes=40,
                            mcts_iterations=250, pca=True,
                            preprocess_resolution=50, resolution=2000)
    return [trimesh.Trimesh(vertices=np.asarray(V), faces=np.asarray(F), process=False)
            for V, F in parts]

CHOSEN = {}
def routed_parts(mesh, threshold, seed):
    """LC.rewrite 会调它；此处返回已选定档位的分解。"""
    thr, cap = CHOSEN["thr"], CHOSEN["cap"]
    import coacd
    mesh.merge_vertices(merge_tex=True, merge_norm=True)
    cm = coacd.Mesh(np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int32))
    return coacd.run_coacd(cm, threshold=thr, seed=seed, real_metric=False, merge=True,
                           max_convex_hull=cap, mcts_max_depth=5, mcts_nodes=40,
                           mcts_iterations=250, pca=True,
                           preprocess_resolution=50, resolution=2000)
LC.coacd_parts = routed_parts

rows = []
t00 = time.time()
targets = []
for name in CATS:
    for x in sorted(glob.glob(os.path.join(object_dir(name), "*.xml"))):
        targets.append((name, x))

for name, x in targets:
    bx = os.path.join(BACKUP, os.path.relpath(x, ASSETS))
    vis = LC.visual_mesh_of(bx)
    if vis is None:
        print(f"{os.path.basename(x)}: 无视觉 mesh，跳过"); continue
    ref = clearance_of([vis])          # 基准＝视觉网格自己的内腔
    pick, tried = None, []
    for tag, thr, cap in LADDER:
        t0 = time.time()
        hulls = decompose(vis, thr, cap)
        cl = clearance_of(hulls)
        loss = (ref - cl) / ref if ref > 1e-6 else 0.0
        tried.append(dict(tag=tag, thr=thr, cap=cap, hulls=len(hulls),
                          mm=round(cl*1000, 1), loss=round(loss, 4),
                          sec=round(time.time()-t0, 1)))
        print(f"  {os.path.basename(x):28s} {tag:10s} {len(hulls):4d} 块  "
              f"净空 {cl*1000:6.1f}/{ref*1000:6.1f} mm  损失 {loss*100:+5.1f}%  "
              f"{time.time()-t0:5.0f}s", flush=True)
        if ref < 1e-6 or loss <= TOL:
            pick = (tag, thr, cap); break
    if pick is None:
        pick = (LADDER[-1][0], LADDER[-1][1], LADDER[-1][2])
        print(f"  {os.path.basename(x):28s} 阶梯用尽 → 取最细档 {pick[0]}")
    CHOSEN["thr"], CHOSEN["cap"] = pick[1], pick[2]
    n = LC.rewrite(x, threshold=pick[1], seed=0, dry=False)
    rows.append(dict(xml=os.path.basename(x), obj=name, chosen=pick[0],
                     thr=pick[1], cap=pick[2], hulls=n,
                     ref_mm=round(ref*1000, 1), tried=tried))
    json.dump(rows, open("/root/c12_build.json", "w"), ensure_ascii=False, indent=1)

print(f"\n总耗时 {time.time()-t00:.0f}s")
from collections import Counter
print("档位分布:", dict(Counter(r["chosen"] for r in rows)))
print(f"凸包总数 {sum(r['hulls'] for r in rows)}（原始同口径 293，C2 458）")
