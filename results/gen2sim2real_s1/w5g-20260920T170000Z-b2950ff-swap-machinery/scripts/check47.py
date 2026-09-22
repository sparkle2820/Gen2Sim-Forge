#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""核实 asset_gates.py:337 的「0 of 47 LIBERO object meshes are watertight」。
口径：备份里非 articulated、非 scene 的自由物体 XML，各取其 group=1 视觉 mesh 合并后判水密。
"""
import os, sys, glob
import numpy as np, trimesh
sys.path.insert(0, "/root")
import libero_collision as LC
from libero_swap import BACKUP

xmls = []
for root, _, files in os.walk(BACKUP):
    if "articulated_objects" in root or "scenes" in root:
        continue
    for f in files:
        if f.endswith(".xml"):
            xmls.append(os.path.join(root, f))
xmls = sorted(xmls)
print(f"自由物体 XML：{len(xmls)} 个\n")

wt = []; nwt = []; skip = []
for x in xmls:
    try:
        m = LC.visual_mesh_of(x)
    except Exception as e:
        skip.append((os.path.basename(x), type(e).__name__)); continue
    if m is None:
        skip.append((os.path.basename(x), "无视觉 mesh")); continue
    (wt if m.is_watertight else nwt).append(
        (os.path.basename(x), len(m.faces), int(m.euler_number),
         int((m.edges_sorted.reshape(-1, 2).shape[0]) and 0)))

print(f"水密 {len(wt)} / 可判 {len(wt)+len(nwt)}   跳过 {len(skip)}")
if wt:
    print("\n水密的件:")
    for n, f, e, _ in wt: print(f"  {n:44s} {f:8d} 面  euler={e}")
else:
    print("\n（无水密件）")
if skip:
    print("\n跳过:")
    for n, r in skip[:10]: print(f"  {n:44s} {r}")
