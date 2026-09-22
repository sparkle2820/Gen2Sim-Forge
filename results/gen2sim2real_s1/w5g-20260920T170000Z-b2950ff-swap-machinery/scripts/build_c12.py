#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""C12：按**净空收敛**逐档路由的碰撞体。

与 C11 的区别：C11 用「原件基元数」当预算——那是诊断，工厂里没有原件可抄。
与 C12 第一版的区别：第一版以「视觉网格自身净空」为门禁基准，
已被 §37 否掉（密封空壳会漏出假内腔、扁平敞口件上判据不适配）。

本版**不需要任何真值**：沿阶梯从粗到细跑，当相邻两档的可达净空之差
小于容差时即判收敛，取**较粗**的那一档（更省机时、块更少）。
理由：若再细一档也不再改变净空，说明粗档已经贴合到位。

符合横向「route on result, not on descriptors」（他们实测最好的描述子
只覆盖 19 件里的 12 件）。

净空用 v2 判据（clearance2.py）：只在从顶部可达的高度上量。
"""
import os, sys, glob, json, time
import numpy as np, trimesh
if os.environ.get("OMP_NUM_THREADS") != "1":
    sys.exit("必须 OMP_NUM_THREADS=1")
sys.path.insert(0, "/root")
import libero_collision as LC
from libero_swap import CATS, object_dir, ASSETS, BACKUP
from clearance2 import clearance

TOL_REL = 0.05      # 相邻两档净空相对变化 < 5% 即判收敛
TOL_ABS = 0.002     # 或绝对变化 < 2 mm（净空本身很小的件）
LADDER = [("standard", 0.05, 42), ("mid", 0.02, 80), ("thin_wall", 0.01, 150)]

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

CH = {}
def routed_parts(mesh, threshold, seed):
    import coacd
    mesh.merge_vertices(merge_tex=True, merge_norm=True)
    cm = coacd.Mesh(np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int32))
    return coacd.run_coacd(cm, threshold=CH["thr"], seed=seed, real_metric=False, merge=True,
                           max_convex_hull=CH["cap"], mcts_max_depth=5, mcts_nodes=40,
                           mcts_iterations=250, pca=True,
                           preprocess_resolution=50, resolution=2000)
LC.coacd_parts = routed_parts

targets = []
for name in CATS:
    for x in sorted(glob.glob(os.path.join(object_dir(name), "*.xml"))):
        targets.append((name, x))

rows = []; t00 = time.time()
for name, x in targets:
    bx = os.path.join(BACKUP, os.path.relpath(x, ASSETS))
    vis = LC.visual_mesh_of(bx)
    if vis is None:
        print(f"{os.path.basename(x)}: 无视觉 mesh，跳过"); continue
    tried, pick, prev = [], None, None
    for k, (tag, thr, cap) in enumerate(LADDER):
        t0 = time.time()
        hulls = decompose(vis, thr, cap)
        cl, reach = clearance(hulls)
        tried.append(dict(tag=tag, thr=thr, cap=cap, hulls=len(hulls),
                          mm=round(cl*1000, 1), reach=round(reach, 3),
                          sec=round(time.time()-t0, 1)))
        print(f"  {os.path.basename(x):28s} {tag:10s} {len(hulls):4d} 块  "
              f"净空 {cl*1000:6.1f} mm (可达 {reach*100:3.0f}%)  {time.time()-t0:5.0f}s", flush=True)
        if prev is not None:
            d = abs(cl - prev[0])
            if d < TOL_ABS or (prev[0] > 1e-6 and d / max(cl, prev[0]) < TOL_REL):
                pick = prev[1]                      # 收敛 → 取较粗的上一档
                print(f"     ↳ 收敛（Δ{d*1000:.1f} mm）→ 取较粗档 {pick[0]}")
                break
        prev = (cl, (tag, thr, cap))
    if pick is None:
        pick = LADDER[-1]
        print(f"     ↳ 阶梯用尽未收敛 → 取最细档 {pick[0]}")
    CH["thr"], CH["cap"] = pick[1], pick[2]
    n = LC.rewrite(x, threshold=pick[1], seed=0, dry=False)
    rows.append(dict(xml=os.path.basename(x), obj=name, chosen=pick[0],
                     thr=pick[1], cap=pick[2], hulls=n, tried=tried))
    json.dump(rows, open("/root/c12_build.json", "w"), ensure_ascii=False, indent=1)

from collections import Counter
print(f"\n总耗时 {time.time()-t00:.0f}s")
print("档位分布:", dict(Counter(r["chosen"] for r in rows)))
print(f"凸包总数 {sum(r['hulls'] for r in rows)}（原始同口径 293，C2 458）")
