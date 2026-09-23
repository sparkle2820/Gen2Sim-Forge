#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""D4c：视觉几何与贴图保持原件，只把碰撞体换成「从生成几何分解出来的那一份」。

要拆的事：D3a 里生成几何同时改变了两件事——
  (a) 策略看到的画面；(b) 从生成几何分解出的碰撞体。
两者修法完全不同（改生成器 vs 改分解），必须分开。

做法：对每个 msh，按 replace_visual 完全相同的方式把生成件 decimate/对齐/归一化
到该 msh 的原始包围盒，把这些网格合并后喂给 CoACD，产出的凸包写回 XML；
**视觉 msh 与贴图一律不动**。

这样 D4c 的碰撞体输入与 D3a 逐字节同源（含多部件对象的 N 份副本），
唯一差别是视觉与贴图保持原件。
"""
import os, sys, glob, json, time
import xml.etree.ElementTree as ET
if os.environ.get("OMP_NUM_THREADS") != "1":
    sys.exit("必须 OMP_NUM_THREADS=1")
sys.path.insert(0, "/root")
import numpy as np, trimesh
import libero_visual as LV
import libero_collision as LC
from libero_swap import object_dir
from msh_io import read_msh

SUB = json.load(open("/root/dose_subsets.json"))["D2a"]
print("D4c 子集（与 D2a / D3a 同）:", ", ".join(SUB))

def generated_mesh_for(xml_path):
    """按 replace_visual 的口径，把生成件对齐到该 XML 每个 msh 的包围盒后合并。"""
    d = os.path.dirname(xml_path)
    name = os.path.splitext(os.path.basename(xml_path))[0]
    src_path = f"/root/m1_painted/{name}/{name}_textured.obj"
    if not os.path.exists(src_path):
        return None
    root = ET.parse(xml_path).getroot()
    rels = [m.get("file") for m in root.iter("mesh")
            if (m.get("file") or "").endswith(".msh")]
    pieces = []
    for rel in rels:
        tgt = os.path.join(d, rel)
        if not os.path.exists(tgt):
            continue
        old = read_msh(tgt)
        ext = old["vert"].max(0) - old["vert"].min(0)
        ctr = (old["vert"].max(0) + old["vert"].min(0)) / 2
        src = trimesh.load(src_path, force="mesh", process=False)
        src, _ = LV.decimate(src, LV.MAX_FACES)
        src, _, _ = LV.align_axes(src, ext)
        m = LV.normalize_to(src, ext, per_axis=False)
        m.apply_translation(ctr)
        pieces.append(m)
    if not pieces:
        return None
    return trimesh.util.concatenate(pieces) if len(pieces) > 1 else pieces[0]

_CACHE = {}
_orig_vis = LC.visual_mesh_of
def patched_visual_mesh_of(xml_path):
    if xml_path not in _CACHE:
        _CACHE[xml_path] = generated_mesh_for(xml_path)
    m = _CACHE[xml_path]
    return m if m is not None else _orig_vis(xml_path)
LC.visual_mesh_of = patched_visual_mesh_of

rows = []; t0 = time.time()
for name in SUB:
    for x in sorted(glob.glob(os.path.join(object_dir(name), "*.xml"))):
        g = generated_mesh_for(x)
        if g is None:
            print(f"  {os.path.basename(x)}: 无生成产物，跳过"); continue
        t1 = time.time()
        n = LC.rewrite(x, threshold=0.05, seed=0, dry=False)
        print(f"  ↳ {os.path.basename(x):28s} 生成几何 {len(g.faces)} 面 → {n} 块  "
              f"{time.time()-t1:.0f}s", flush=True)
        rows.append(dict(xml=os.path.basename(x), obj=name, hulls=n,
                         src_faces=len(g.faces), secs=round(time.time()-t1, 1)))
json.dump(rows, open("/root/d4c_build.json", "w"), ensure_ascii=False, indent=1)
print(f"\n总耗时 {time.time()-t0:.0f}s，改写 {len(rows)} 个 XML，凸包合计 {sum(r['hulls'] for r in rows)}")
print("（视觉 msh 与贴图未动——D4c 的定义）")
