# -*- coding: utf-8 -*-
"""块内面簇平面化：把近共面的大面簇吸附到精确平面，曲面部分不动。

C10 是整块替换（近长方体 → OBB），只能处理「整块都该是方的」。
很多块是**局部该平**——杯子底面平、杯壁弯，整块替换会毁掉杯壁，
所以 C10 对 white_yellow_mug / plate / frypan 一块没动。

本模块做更细的操作：在每块凸包内，按法向聚类面片，
对「面积占比足够大且法向足够集中」的簇，把其顶点投影到最佳拟合平面。
曲率真实的区域法向分散，不会成簇，自然被保留。

这比整块替换保守：几何变化被限制在本来就近似平面的区域内。
"""
import os, sys
import numpy as np, trimesh

ANG_TOL_DEG = 8.0      # 同簇法向夹角容差
MIN_AREA_FRAC = 0.03   # 簇面积占该块表面积的下限；太小的簇不值得动


def snap_facets(mesh, ang_tol_deg=ANG_TOL_DEG, min_area_frac=MIN_AREA_FRAC):
    """把近共面的大面簇吸附到精确平面。返回 (新 mesh, 被吸附的簇数)。"""
    if len(mesh.faces) == 0:
        return mesh, 0
    n = np.asarray(mesh.face_normals, float)
    a = np.asarray(mesh.area_faces, float)
    total = a.sum()
    if total <= 0:
        return mesh, 0
    cos_tol = np.cos(np.radians(ang_tol_deg))
    v = np.array(mesh.vertices, float)
    used = np.zeros(len(n), bool)
    order = np.argsort(-a)            # 从大面片开始长簇
    snapped = 0
    for seed in order:
        if used[seed]:
            continue
        sim = (n @ n[seed]) >= cos_tol
        cluster = sim & (~used)
        if not cluster.any():
            continue
        frac = a[cluster].sum() / total
        if frac < min_area_frac:
            used[seed] = True
            continue
        used |= cluster
        # 该簇的顶点投影到面积加权最佳拟合平面
        fidx = np.where(cluster)[0]
        vidx = np.unique(mesh.faces[fidx].ravel())
        w = a[cluster]
        nrm = (n[cluster] * w[:, None]).sum(axis=0)
        ln = np.linalg.norm(nrm)
        if ln < 1e-12:
            continue
        nrm /= ln
        # 平面过簇顶点的面积加权质心
        centroid = v[vidx].mean(axis=0)
        d = (v[vidx] - centroid) @ nrm
        v[vidx] -= np.outer(d, nrm)
        snapped += 1
    out = trimesh.Trimesh(vertices=v, faces=np.array(mesh.faces), process=False)
    return out, snapped


def eff_normals(meshes):
    dirs, areas = [], []
    for m in meshes:
        if len(m.faces) == 0: continue
        dirs.append(np.asarray(m.face_normals, float))
        areas.append(np.asarray(m.area_faces, float))
    if not dirs: return None
    d = np.vstack(dirs); a = np.concatenate(areas)
    if a.sum() <= 0: return None
    u = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
    theta = np.arccos(np.clip(u[:, 2], -1, 1))
    phi = np.arctan2(u[:, 1], u[:, 0]) + np.pi
    key = np.clip((theta / np.pi * 8).astype(int), 0, 7) * 8 + \
          np.clip((phi / (2 * np.pi) * 8).astype(int), 0, 7)
    w = np.bincount(key, weights=a, minlength=64)
    p = w[w > 0] / w.sum()
    return float(np.exp(-(p * np.log(p)).sum()))


def main():
    sys.path.insert(0, "/root")
    from libero_swap import CATS
    from normal_entropy2 import visual_mesh
    import coacd, statistics as st
    if os.environ.get("OMP_NUM_THREADS") != "1" and not os.environ.get("ALLOW_MT"):
        sys.exit("需 ALLOW_MT=1")
    print(f"{'对象':20s} {'块':>4s} {'吸附簇':>6s} {'体积变化':>9s} "
          f"{'有效法向 前→后':>18s}")
    print("-" * 66)
    rows = []
    for name in CATS:
        vis = visual_mesh(name)
        if vis is None: continue
        vis.merge_vertices(merge_tex=True, merge_norm=True)
        cm = coacd.Mesh(np.asarray(vis.vertices, float), np.asarray(vis.faces, np.int32))
        parts = coacd.run_coacd(cm, threshold=0.05, seed=0, real_metric=False,
                                merge=True, max_convex_hull=42, mcts_max_depth=5,
                                mcts_nodes=40, mcts_iterations=250, pca=True,
                                preprocess_resolution=50, resolution=2000)
        hulls = [trimesh.Trimesh(vertices=np.asarray(V), faces=np.asarray(F),
                                 process=False) for V, F in parts]
        before = eff_normals(hulls)
        v0 = sum(abs(h.volume) for h in hulls)
        out, tot_snap = [], 0
        for h in hulls:
            hh, k = snap_facets(h)
            out.append(hh); tot_snap += k
        after = eff_normals(out)
        v1 = sum(abs(h.volume) for h in out)
        dv = (v1 - v0) / max(v0, 1e-12) * 100
        rows.append((name, before, after))
        print(f"{name:20s} {len(hulls):4d} {tot_snap:6d} {dv:8.2f}% "
              f"{before:8.2f} → {after:7.2f}", flush=True)
    if rows:
        print("-" * 66)
        print(f"有效法向数 中位 {st.median(r[1] for r in rows):.2f} → "
              f"{st.median(r[2] for r in rows):.2f}")


if __name__ == "__main__":
    main()
