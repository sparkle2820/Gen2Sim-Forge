#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""补跑 C11 漏掉的 2 个子件。

build_c11.py 每目录只取 sorted(glob)[0]，漏掉了 moka_pot_handle.xml 与
wine_bottle_red_main.xml。C2/C10 重建的是 20 件，不补这 2 件的话 C11 会
在那两块上保留原件碰撞体，反而更接近基线，污染对比。
"""
import os, sys, glob, json, time
import xml.etree.ElementTree as ET
if os.environ.get("OMP_NUM_THREADS") != "1":
    sys.exit("必须 OMP_NUM_THREADS=1")
sys.path.insert(0, "/root")
import numpy as np, trimesh
import libero_collision as LC
from libero_swap import object_dir, ASSETS, BACKUP

CAP = [42]
def capped_parts(mesh, threshold, seed):
    import coacd
    mesh.merge_vertices(merge_tex=True, merge_norm=True)
    cm = coacd.Mesh(np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int32))
    return coacd.run_coacd(cm, threshold=threshold, seed=seed, real_metric=False, merge=True,
                           max_convex_hull=CAP[0], mcts_max_depth=5, mcts_nodes=40,
                           mcts_iterations=250, pca=True, preprocess_resolution=50, resolution=2000)
LC.coacd_parts = capped_parts

def orig_prim_count(xml_path):
    bx = os.path.join(BACKUP, os.path.relpath(xml_path, ASSETS))
    t = ET.parse(bx); n = 0
    for g in t.getroot().iter("geom"):
        if g.get("group") == "1" or "visual" in (g.get("class") or ""): continue
        if g.get("group") == "0" or "collision" in (g.get("class") or ""): n += 1
    return n

EXTRA = [("moka_pot", "moka_pot_handle.xml"), ("wine_bottle", "wine_bottle_red_main.xml")]
rows = []
for obj, fn in EXTRA:
    x = os.path.join(object_dir(obj), fn)
    if not os.path.exists(x):
        print(f"{fn}: 不存在，跳过"); continue
    cap = max(1, orig_prim_count(x))
    CAP[0] = cap
    t0 = time.time()
    n = LC.rewrite(x, threshold=0.05, seed=0, dry=False)
    print(f"  ↳ {fn} cap={cap} 实得 {n} 块  {time.time()-t0:.0f}s", flush=True)
    rows.append(dict(xml=fn, cap=cap, hulls=n, secs=round(time.time()-t0, 1)))
json.dump(rows, open("/root/c11_extra.json", "w"), ensure_ascii=False, indent=1)
