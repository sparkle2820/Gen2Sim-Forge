# -*- coding: utf-8 -*-
"""替换阶段（V 阶段）的单件耗时——主张 A 三个数里的第一个。

D14 要求与 EmbodiedGen V2 同口径（2.6 min/件）。M0 已量出生成侧约 2 min/件
（Hunyuan3D 16.5 s 加载 + 50.4 s 上色）。这里补**换进任务**这一段，
之前是手工脚本、从未计时。

逐阶段计时，用同一件真实生成资产重复 3 次取中位，避免单次抖动。
CoACD 用多线程（本轮验收口径），并注明。
"""
import os, statistics, sys, time
import numpy as np, trimesh
os.environ["OMP_NUM_THREADS"] = "8"
sys.path.insert(0, "/root")
from msh_io import read_msh, write_msh
import libero_visual as LV

SRC = "/root/hy3d_paint_smoke/tomato_sauce_textured.obj"
TMP = "/tmp/swap_timing.msh"
REF = ("/root/libero_asset_backup/stable_hope_objects/tomato_sauce/"
       "visual/textured_vis.msh")

rows = {"读生成件": [], "归一+焊接": [], "写 msh": [], "CoACD 凸分解": []}
for it in range(3):
    t0 = time.time()
    m = trimesh.load(SRC, force="mesh", process=False)
    rows["读生成件"].append(time.time() - t0)

    ref = read_msh(REF)
    ext = ref["vert"].max(0) - ref["vert"].min(0)
    t0 = time.time()
    mm = LV.normalize_to(m, ext, per_axis=False)
    V, N, uv, F = LV.mesh_to_msh_arrays(mm)
    rows["归一+焊接"].append(time.time() - t0)

    t0 = time.time()
    write_msh(TMP, V, N, uv, F)
    rows["写 msh"].append(time.time() - t0)

    t0 = time.time()
    import coacd
    cm = coacd.Mesh(np.asarray(mm.vertices, float), np.asarray(mm.faces, np.int32))
    parts = coacd.run_coacd(cm, threshold=0.05, seed=0, real_metric=False, merge=True,
                            max_convex_hull=42, mcts_max_depth=5, mcts_nodes=40,
                            mcts_iterations=250, pca=True,
                            preprocess_resolution=50, resolution=2000)
    rows["CoACD 凸分解"].append(time.time() - t0)

print(f"{'阶段':16s} {'中位 s':>9s} {'最小':>8s} {'最大':>8s}")
tot = 0.0
for k, v in rows.items():
    med = statistics.median(v); tot += med
    print(f"{k:16s} {med:9.2f} {min(v):8.2f} {max(v):8.2f}")
print(f"{'合计':16s} {tot:9.2f} s  = {tot/60:.2f} min/件")
print(f"\n凸包 {len(parts)} 块；CoACD 用 OMP_NUM_THREADS=8（失去逐字节可复现，定稿需 OMP=1 重跑，约 2.6x）")
print("对标：EmbodiedGen V2 全流程 2.6 min/件；M0 实测生成侧 ~2 min/件（Hunyuan3D 16.5 s 加载 + 50.4 s 上色）")
