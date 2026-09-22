# -*- coding: utf-8 -*-
"""选择性平面化：只把「该是平面却被做成曲面」的凸包换成 OBB。

C9 无差别地把全部凸包换成 OBB，结果无效（63.3% vs C2 的 66.7%）。
§29 给出了解释：该换的和不该换的一起换了——
white_yellow_mug 这类手工版本本就用 39 个 box 拼成（比凸包还碎），
把它粗化成 OBB 反而是退步。

判据：一块凸包若「用 OBB 近似的体积误差很小」，说明它本来就近似长方体，
那它的 2424 个微面是扫描噪声而非真实几何，应当换成精确的 OBB；
若 OBB 误差大（真实的弯曲/倾斜形状），保留原凸包。

阈值取 volume_ratio = hull_volume / obb_volume：
  接近 1 → 本来就是长方体 → 换
  明显小于 1 → 有真实曲率或斜面 → 留
"""
import os, sys
import numpy as np, trimesh
sys.path.insert(0, "/root")
from libero_swap import CATS, object_dir, BACKUP
from normal_entropy2 import visual_mesh, eff_normals

if os.environ.get("OMP_NUM_THREADS") != "1" and not os.environ.get("ALLOW_MT"):
    sys.exit("需 OMP_NUM_THREADS=1 或 ALLOW_MT=1")

THRESH = 0.85      # hull/obb 体积比高于此 → 认为本来就是长方体


def main():
    import coacd, statistics as st
    print(f"{'对象':20s} {'块数':>4s} {'换OBB':>6s} {'保留':>5s} "
          f"{'体积比 中位':>11s} {'有效法向 前→后':>16s}")
    print("-" * 74)
    rows = []
    for name in CATS:
        vis = visual_mesh(name)
        if vis is None:
            continue
        vis.merge_vertices(merge_tex=True, merge_norm=True)
        cm = coacd.Mesh(np.asarray(vis.vertices, float), np.asarray(vis.faces, np.int32))
        parts = coacd.run_coacd(cm, threshold=0.05, seed=0, real_metric=False,
                                merge=True, max_convex_hull=42, mcts_max_depth=5,
                                mcts_nodes=40, mcts_iterations=250, pca=True,
                                preprocess_resolution=50, resolution=2000)
        hulls = [trimesh.Trimesh(vertices=np.asarray(V), faces=np.asarray(F),
                                 process=False) for V, F in parts]
        before, _ = eff_normals(hulls)
        ratios, out = [], []
        n_box = 0
        for h in hulls:
            try:
                ob = h.bounding_box_oriented
                r = abs(h.volume) / max(abs(ob.volume), 1e-12)
            except Exception:
                r = 0.0
            ratios.append(r)
            if r >= THRESH:
                out.append(ob); n_box += 1
            else:
                out.append(h)
        after, _ = eff_normals(out)
        rows.append((name, len(hulls), n_box, st.median(ratios), before, after))
        print(f"{name:20s} {len(hulls):4d} {n_box:6d} {len(hulls)-n_box:5d} "
              f"{st.median(ratios):11.3f} {before:7.2f} → {after:6.2f}", flush=True)
    if rows:
        tot = sum(r[1] for r in rows); box = sum(r[2] for r in rows)
        print("-" * 74)
        print(f"合计 {tot} 块，其中 {box} 块判为「本来就是长方体」({box/tot*100:.0f}%)")
        print(f"有效法向数 中位 {st.median(r[4] for r in rows):.2f} → "
              f"{st.median(r[5] for r in rows):.2f}")


if __name__ == "__main__":
    main()
