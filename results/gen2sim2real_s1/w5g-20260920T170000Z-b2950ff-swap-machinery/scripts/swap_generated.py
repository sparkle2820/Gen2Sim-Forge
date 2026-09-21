# -*- coding: utf-8 -*-
"""M1 烟测：把一件真实生成资产换进 LIBERO 的视觉 msh。

至此为止所有工作都是恒等替换与碰撞体，**视觉替换链路从未用真实生成件跑通过**。
输入是 M0 阶段 Hunyuan3D 纹理栈的产物 tomato_sauce_textured.obj。

尺度选**等比**而非各轴独立：生成件与目标长宽比不同（归一后 1.00/0.859/0.781
对 1.00/1.246/1.056），各轴独立能精确匹配包围盒但会把形状拉变形，
而我们要评测的正是生成器产出的几何。等比后物体落在原包围盒内，
bottom/top/horizontal_radius 三个 site 仍然保守有效。
"""
import os, shutil, sys
import numpy as np, trimesh
sys.path.insert(0, "/root")
from msh_io import read_msh, write_msh
import libero_visual as LV

SRC = "/root/hy3d_paint_smoke/tomato_sauce_textured.obj"
D = "/root/openvla-oft/LIBERO/libero/libero/assets/stable_hope_objects/tomato_sauce"
TGT = os.path.join(D, "visual", "textured_vis.msh")
BK = "/root/swap_backup"

before = read_msh(TGT)
ext0 = before["vert"].max(0) - before["vert"].min(0)

info = LV.replace_visual(SRC, TGT, per_axis=False, backup_dir=BK)
after = read_msh(TGT)
ext1 = after["vert"].max(0) - after["vert"].min(0)

print("替换完成")
print(f"  顶点 {len(before['vert'])} → {len(after['vert'])}")
print(f"  面   {len(before['face'])} → {len(after['face'])}")
print(f"  包围盒(原始单位) {np.round(ext0,3)} → {np.round(ext1,3)}")
print(f"  实际尺寸 @scale0.01  {np.round(ext0*0.01,4)} → {np.round(ext1*0.01,4)} m")
print(f"  备份 {BK}")

# 贴图一并换掉，否则新几何配旧 UV 图会花
tex_src = "/root/hy3d_paint_smoke/tomato_sauce_textured.jpg"
tex_dst = os.path.join(D, "texture_map.png")
if os.path.exists(tex_src):
    os.makedirs(BK, exist_ok=True)
    if not os.path.exists(os.path.join(BK, "texture_map.png")):
        shutil.copy2(tex_dst, os.path.join(BK, "texture_map.png"))
    from PIL import Image
    Image.open(tex_src).save(tex_dst)
    print(f"  贴图已换：{tex_src} → {tex_dst}")
