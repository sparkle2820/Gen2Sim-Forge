# -*- coding: utf-8 -*-
"""用 milk 的生成件端到端验抽稀后的替换，并与不抽稀对照。

同时这是 tomato_sauce 之外的第二件真实生成资产替换——
替换链路此前只在一件上走通过，而那一件是 M0 手工调过的。
"""
import os, sys, time
import numpy as np
sys.path.insert(0, "/root")
from msh_io import read_msh
import libero_visual as LV

SRC = "/root/m1_slice/milk/milk_seed43.glb"
TGT = ("/root/openvla-oft/LIBERO/libero/libero/assets/"
       "stable_hope_objects/milk/visual/textured_vis.msh")
BK = "/root/swap_backup_milk"

before = read_msh(TGT)
ext0 = before["vert"].max(0) - before["vert"].min(0)
print(f"目标 msh: {len(before['vert'])} 顶点 / {len(before['face'])} 面  "
      f"包围盒 {np.round(ext0, 3)}")

for max_faces in (None, 40000):
    t0 = time.time()
    info = LV.replace_visual(SRC, TGT, per_axis=False, backup_dir=BK,
                             max_faces=max_faces)
    dt = time.time() - t0
    lab = "不抽稀" if max_faces is None else f"抽稀到 {max_faces//1000}k"
    print(f"  {lab:12s} 源 {info['faces_before_decimation']:7d} 面 → "
          f"写出 {info['faces']:6d} 面 / {info['vertices']:6d} 顶点  {dt:6.2f} s")
    a = read_msh(TGT)
    e = a["vert"].max(0) - a["vert"].min(0)
    print(f"{'':14s} 写回包围盒 {np.round(e, 3)}  "
          f"（目标 {np.round(ext0, 3)}，等比缩放故仅最紧轴相等）")

# 复原
import shutil
shutil.copy2(os.path.join(BK, os.path.basename(TGT)), TGT)
c = read_msh(TGT)
same = (len(c["vert"]) == len(before["vert"]) and len(c["face"]) == len(before["face"]))
print(f"\n已从 {BK} 复原：顶点/面数与原始一致 = {same}")
