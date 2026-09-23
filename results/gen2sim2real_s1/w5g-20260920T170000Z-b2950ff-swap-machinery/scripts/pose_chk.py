#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""核验 §51 的推断：D4c 的碰撞体（生成件经 align_axes 对齐到原 msh 包围盒）
是否相对原视觉网格发生了姿态旋转/翻转。

量法：对齐后的生成网格 vs 原 msh，各做顶点 PCA，比较第一/第二主轴夹角；
另报 align_axes 返回的轴置换与是否发生置换。只读，不写任何资产。
"""
import os, sys, glob, json
import numpy as np, trimesh
import xml.etree.ElementTree as ET
sys.path.insert(0, "/root")
import libero_visual as LV
from libero_swap import object_dir, ASSETS, BACKUP
from msh_io import read_msh

SUB = json.load(open("/root/dose_subsets.json"))["D2a"]

def pca_axes(V):
    c = V - V.mean(0)
    _, _, vt = np.linalg.svd(c, full_matrices=False)
    return vt  # 行向量为主轴

def ang(a, b):
    d = abs(float(np.dot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b)))
    return float(np.degrees(np.arccos(min(1.0, d))))

print(f"{'msh':30s} {'置换':>8s} {'第1主轴夹角':>10s} {'第2主轴夹角':>10s}  尺寸比(生成/原, 各轴)")
print("-" * 96)
rows = []
for name in SUB:
    src_path = f"/root/m1_painted/{name}/{name}_textured.obj"
    xml = os.path.join(object_dir(name), name + ".xml")
    bxml = os.path.join(BACKUP, os.path.relpath(xml, ASSETS))
    root = ET.parse(bxml).getroot()
    for m in root.iter("mesh"):
        rel = m.get("file") or ""
        if not rel.endswith(".msh"): continue
        tgt = os.path.join(os.path.dirname(bxml), rel)
        if not os.path.exists(tgt): continue
        old = read_msh(tgt); V0 = np.asarray(old["vert"], float)
        ext = V0.max(0) - V0.min(0); ctr = (V0.max(0) + V0.min(0)) / 2
        src = trimesh.load(src_path, force="mesh", process=False)
        src, _ = LV.decimate(src, LV.MAX_FACES)
        src, perm, permuted = LV.align_axes(src, ext)
        g = LV.normalize_to(src, ext, per_axis=False); g.apply_translation(ctr)
        V1 = np.asarray(g.vertices, float)
        A0, A1 = pca_axes(V0), pca_axes(V1)
        a1, a2 = ang(A0[0], A1[0]), ang(A0[1], A1[1])
        ratio = (V1.max(0) - V1.min(0)) / np.maximum(ext, 1e-9)
        tag = "**转了**" if (a1 > 30 or a2 > 30) else ""
        print(f"{os.path.basename(rel):30s} {str(list(perm)):>8s} {a1:9.1f}° {a2:9.1f}°  "
              f"{ratio[0]:.2f} {ratio[1]:.2f} {ratio[2]:.2f}  {tag}")
        rows.append(dict(obj=name, msh=os.path.basename(rel), perm=[int(x) for x in perm],
                         permuted=bool(permuted), ang1=round(a1, 1), ang2=round(a2, 1),
                         ratio=[round(float(r), 3) for r in ratio]))
json.dump(rows, open("/root/d4c_pose_check.json", "w"), ensure_ascii=False, indent=1)
n_rot = sum(1 for r in rows if r["ang1"] > 30 or r["ang2"] > 30)
print(f"\n{len(rows)} 个 msh 中主轴夹角 > 30° 的：{n_rot}")
print("注：PCA 主轴对近似对称体（罐/杯）本身就不稳定，夹角大未必等于姿态错；"
      "但夹角小可以排除「转了 90°」这一种错位。")
