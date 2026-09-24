#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""D3s 修正：Seed3D 的 100 万面网格在准备阶段用「保 UV 的二次误差抽稀」降到 4 万面。

为什么（§57 程序修订）：libero_visual.decimate() 用 trimesh 的 quadric 抽稀，**会丢掉 UV**，
mesh_to_msh_arrays() 随后静默退回平面投影 UV，贴图变成竖条纹。Hunyuan3D 上色产物恰好 4 万面、
从不触发抽稀，所以 D3a/D3r/D3h 不受影响；Seed3D 每件都触发。
在这里先降到 4 万面，构建时 decimate() 就不再动它，两家走同一条路。

依赖 pymeshlab（装在 /root/pylibs_pml，--target 安装，不改任何 conda 环境）。
原 100 万面的 obj 改名 <名>_full.obj 保留。
"""
import os, sys, glob, json, shutil, time
sys.path.insert(0, "/root/pylibs_pml")
import pymeshlab

ROOT = "/root/seed3d_d3s_painted"
TARGET = 40000
rows = []
for d in sorted(glob.glob(f"{ROOT}/*/")):
    name = os.path.basename(d.rstrip("/"))
    obj = os.path.join(d, f"{name}_textured.obj")
    full = os.path.join(d, f"{name}_full.obj")
    if not os.path.exists(full):
        shutil.move(obj, full)
    t0 = time.time()
    ms = pymeshlab.MeshSet()
    ms.load_new_mesh(full)
    n0 = ms.current_mesh().face_number()
    # 贴图接缝约束会让一遍降不到位（第一次跑：碗停在 49 508、摩卡壶停在 104 428），
    # 多跑几遍，第二遍起放开边界保持；仍超上限就报错，不让构建再用丢 UV 的抽稀
    for rnd in range(6):
        if ms.current_mesh().face_number() <= TARGET:
            break
        ms.meshing_decimation_quadric_edge_collapse_with_texture(
            targetfacenum=TARGET, preserveboundary=(rnd == 0), optimalplacement=True,
            preservenormal=True, extratcoordw=1.0 if rnd < 2 else 0.5)
    n1 = ms.current_mesh().face_number()
    if n1 > TARGET:
        raise SystemExit(f"{name}: 保 UV 抽稀 6 遍后仍有 {n1} 面 > {TARGET}")
    has_wt = ms.current_mesh().has_wedge_tex_coord()
    ms.save_current_mesh(obj, save_textures=False, save_wedge_texcoord=True, save_vertex_color=False)
    # save_textures=False：贴图文件原样留在目录里（mtl 仍指向它），不让 pymeshlab 重写
    print(f"{name:18s} {n0:8d} → {n1:6d} 面  楔形 UV={'有' if has_wt else '**无**'}  {time.time()-t0:.1f}s", flush=True)
    rows.append(dict(obj=name, faces_in=n0, faces_out=n1, wedge_uv=bool(has_wt), secs=round(time.time()-t0, 1)))
json.dump(rows, open("/root/seed3d_decimate.json", "w"), indent=1)
