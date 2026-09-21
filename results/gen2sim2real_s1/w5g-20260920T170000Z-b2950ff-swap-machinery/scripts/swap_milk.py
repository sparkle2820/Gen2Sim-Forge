# -*- coding: utf-8 -*-
"""把 milk 的生成件换进 LIBERO，走修复后的完整链路。

C3 验的是 tomato_sauce，而它的生成朝向恰好与目标一致，没走过主轴对齐。
milk 是第一件真正需要该修复的资产（长宽比 2.53:1:1.01 对 1:2.64:1.02），
所以这一次才是对 align_axes + decimate 的真检验。
"""
import os, shutil, sys
import numpy as np
sys.path.insert(0, "/root")
from msh_io import read_msh
import libero_visual as LV

SRC = "/root/m1_slice/milk/milk_seed43.glb"
D = "/root/openvla-oft/LIBERO/libero/libero/assets/stable_hope_objects/milk"
TGT = os.path.join(D, "visual", "textured_vis.msh")
BK = "/root/swap_backup_milk_live"

before = read_msh(TGT)
e0 = before["vert"].max(0) - before["vert"].min(0)
info = LV.replace_visual(SRC, TGT, per_axis=False, backup_dir=BK)
after = read_msh(TGT)
e1 = after["vert"].max(0) - after["vert"].min(0)
print("替换完成")
print(f"  源 {info['faces_before_decimation']} 面 → 抽稀后写出 {info['faces']} 面")
print(f"  轴置换 {info['axis_permutation']}  发生置换={info['axes_permuted']}")
print(f"  包围盒 {np.round(e0,3)} → {np.round(e1,3)}")
print(f"  实际尺寸 @scale0.0075  {np.round(e0*0.0075,4)} → {np.round(e1*0.0075,4)} m")
print(f"  备份 {BK}")
