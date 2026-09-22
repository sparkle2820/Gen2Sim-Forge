#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""C11：逐件把 CoACD 的 max_convex_hull 设成**该件原始碰撞体的基元数**。

为什么不是统一砍到一个小数字：原始件的基元数极不均匀——
butter 1 个 box，basket 5 个（1 底 + 4 墙），akita_black_bowl 40 个（围出弧形碗沿）。
统一 cap 会同时毁掉碗和放过篮子。原始件用的数量恰好等于功能形状所需，
所以「对齐复杂度预算」要逐件对齐。

这是**诊断不是配方**：工厂里没有原件可抄。
若对齐预算能挽回损失，生产问题就变成「预测预算」这个可解的子问题；
若挽不回，块数不是机制，这条线到此为止。
"""
import os, sys, glob, json, time
import xml.etree.ElementTree as ET

if os.environ.get("OMP_NUM_THREADS") != "1":
    sys.exit("必须以 OMP_NUM_THREADS=1 启动")

sys.path.insert(0, "/root")
import numpy as np
import trimesh
import libero_collision as LC
from libero_swap import CATS, object_dir, ASSETS, BACKUP

CAP = [42]          # 由主循环逐件改写

def capped_parts(mesh, threshold, seed):
    import coacd
    mesh.merge_vertices(merge_tex=True, merge_norm=True)
    cm = coacd.Mesh(np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int32))
    return coacd.run_coacd(cm, threshold=threshold, seed=seed,
                           real_metric=False, merge=True,
                           max_convex_hull=CAP[0], mcts_max_depth=5,
                           mcts_nodes=40, mcts_iterations=250, pca=True,
                           preprocess_resolution=50, resolution=2000)

LC.coacd_parts = capped_parts


def orig_prim_count(xml_path):
    bx = os.path.join(BACKUP, os.path.relpath(xml_path, ASSETS))
    t = ET.parse(bx); n = 0
    for g in t.getroot().iter("geom"):
        if g.get("group") == "1" or "visual" in (g.get("class") or ""):
            continue
        if g.get("group") == "0" or "collision" in (g.get("class") or ""):
            n += 1
    return n


def hull_volume(xml_path):
    """当前 XML 下所有 collision_coacd obj 的体积和（米制）。"""
    d = os.path.join(os.path.dirname(xml_path), "collision_coacd")
    v = 0.0
    for p in sorted(glob.glob(os.path.join(d, "*.obj"))):
        try:
            v += float(trimesh.load(p, force="mesh", process=False).volume)
        except Exception:
            pass
    return v


rows = []
t0 = time.time()
for name in CATS:
    xmls = sorted(glob.glob(os.path.join(object_dir(name), "*.xml")))
    if not xmls:
        print(f"{name}: 无 xml"); continue
    x = xmls[0]
    cap = max(1, orig_prim_count(x))
    CAP[0] = cap
    vis = LC.visual_mesh_of(x)
    vvol = float(vis.convex_hull.volume) if vis is not None else float("nan")
    t1 = time.time()
    try:
        n = LC.rewrite(x, threshold=0.05, seed=0, dry=False)
    except Exception as e:
        print(f"  {name}: 失败 {type(e).__name__}: {e}")
        rows.append(dict(name=name, cap=cap, hulls=None, err=str(e)))
        continue
    hv = hull_volume(x)
    rows.append(dict(name=name, cap=cap, hulls=n,
                     hull_vol_cm3=hv * 1e6, vis_hull_vol_cm3=vvol * 1e6,
                     secs=round(time.time() - t1, 1)))
    print(f"  ↳ cap={cap} 实得 {n} 块  凸包体积 {hv*1e6:.1f} cm3  {time.time()-t1:.0f}s", flush=True)

json.dump(rows, open("/root/c11_build.json", "w"), ensure_ascii=False, indent=1)
print(f"\n总耗时 {time.time()-t0:.0f}s")
print(f"\n{'对象':26s} {'原始基元':>7s} {'C11块数':>7s} {'C2块数(cap42)':>13s}")
print("-" * 60)
tot_cap = tot_hull = 0
for r in rows:
    if r.get("hulls") is None: continue
    tot_cap += r["cap"]; tot_hull += r["hulls"]
    print(f"{r['name']:26s} {r['cap']:7d} {r['hulls']:7d}")
print("-" * 60)
print(f"{'合计':26s} {tot_cap:7d} {tot_hull:7d}   （原始 257，C2 为 458）")
