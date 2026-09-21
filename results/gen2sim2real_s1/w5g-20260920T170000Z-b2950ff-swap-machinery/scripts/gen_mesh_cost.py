# -*- coding: utf-8 -*-
"""生成网格的面数是 LIBERO 原件的 36-46 倍，CoACD 会慢多少？

M1.2 的 14.5 小时估计建立在「碰撞体 65 s/件」上，而那个数是在 LIBERO 的
1.4 万面网格上量的。生成件是 52.9-68.2 万面。若 CoACD 随面数超线性增长，
估计就作废。

顺带量抽稀：碰撞体与视觉网格都不需要 50 万面
（LIBERO 自己的视觉网格是 0.35-6.6 万面），抽稀是必经步骤，
其代价与收益要一起算。
"""
import os, sys, time
import numpy as np, trimesh
sys.path.insert(0, "/root")

SRC = "/root/m1_slice/milk/milk_seed43.glb"
TARGETS = [None, 40000, 10000]     # 不抽稀 / 40k（对齐 Hunyuan3D 纹理栈输出）/ 10k


def coacd_once(mesh, label):
    import coacd
    t0 = time.time()
    cm = coacd.Mesh(np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int32))
    parts = coacd.run_coacd(cm, threshold=0.05, seed=0, real_metric=False, merge=True,
                            max_convex_hull=42, mcts_max_depth=5, mcts_nodes=40,
                            mcts_iterations=250, pca=True,
                            preprocess_resolution=50, resolution=2000)
    dt = time.time() - t0
    print(f"  {label:22s} 输入 {len(mesh.faces):7d} 面 → {len(parts):3d} 块  "
          f"CoACD {dt:7.1f} s", flush=True)
    return dt, len(parts)


def main():
    os.environ["OMP_NUM_THREADS"] = "8"
    m = trimesh.load(SRC, force="mesh", process=False)
    print(f"生成件 {os.path.basename(SRC)}: {len(m.vertices)} 顶点 / {len(m.faces)} 面")
    print(f"对照：LIBERO milk 视觉网格 14614 面，碰撞体 CoACD 实测 27.4 s\n")
    for t in TARGETS:
        if t is None:
            mm, lab = m, "不抽稀"
        else:
            t0 = time.time()
            mm = m.simplify_quadric_decimation(face_count=t)
            lab = f"抽稀到 {t//1000}k（{time.time()-t0:.1f}s）"
        coacd_once(mm, lab)


if __name__ == "__main__":
    main()
