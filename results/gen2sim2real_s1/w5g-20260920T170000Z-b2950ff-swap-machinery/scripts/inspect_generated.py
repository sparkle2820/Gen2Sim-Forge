# -*- coding: utf-8 -*-
"""生成资产进 LIBERO 之前的体检：面数、UV、包围盒、与目标 msh 的尺度关系。"""
import os, sys
import numpy as np, trimesh
sys.path.insert(0, "/root")
from msh_io import read_msh

SRC = "/root/hy3d_paint_smoke/tomato_sauce_textured.obj"
TGT = ("/root/openvla-oft/LIBERO/libero/libero/assets/"
       "stable_hope_objects/tomato_sauce/visual/textured_vis.msh")

print("=== 生成件")
for f in sorted(os.listdir(os.path.dirname(SRC))):
    p = os.path.join(os.path.dirname(SRC), f)
    print(f"   {f:40s} {os.path.getsize(p)/1024:8.1f} KB")

m = trimesh.load(SRC, force="mesh", process=False)
uv = getattr(getattr(m, "visual", None), "uv", None)
print(f"\n生成件: {len(m.vertices)} 顶点 / {len(m.faces)} 面  "
      f"UV={'有' if uv is not None else '无'}({0 if uv is None else len(uv)})")
print(f"  包围盒 {np.round(m.extents, 4)}  水密={m.is_watertight}")

t = read_msh(TGT)
ext = t['vert'].max(0) - t['vert'].min(0)
print(f"\n目标 msh: {len(t['vert'])} 顶点 / {len(t['face'])} 面")
print(f"  包围盒(原始单位) {np.round(ext, 4)}")
print(f"  XML scale 0.01 → 实际 {np.round(ext*0.01, 4)} m")

r = m.extents / np.where(ext == 0, 1, ext)
print(f"\n生成件/目标 各轴尺度比 {np.round(r, 4)}  （替换时会归一到目标包围盒）")
