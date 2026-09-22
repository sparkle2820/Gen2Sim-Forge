# -*- coding: utf-8 -*-
"""用吸附后的平面集合做半空间求交，重建凸包——不移动顶点。

§31 的顶点投影实现失败：凸包的顶点被多个面共用，投影某簇会拉扯相邻面，
六个对象的有效法向数反而升高。根因是顶点级操作，不是参数。

正确做法：凸包等价于它所有支撑平面的半空间交集。
把近共面的面簇合并成**一个**平面（面积加权法向 + 加权偏移），
再对合并后的平面集合求交，得到新的凸多面体。
顶点由平面决定，不存在拉扯。

求交用 scipy 的 HalfspaceIntersection；内点取原凸包的质心
（凸包质心必在内部，且到各面有正距离）。
"""
import os, sys
import numpy as np, trimesh

ANG_TOL_DEG = 10.0
MIN_AREA_FRAC = 0.02


def merged_planes(mesh, ang_tol_deg=ANG_TOL_DEG, min_area_frac=MIN_AREA_FRAC):
    """把面簇合并成平面集合，返回 (法向 Nx3, 偏移 N)，平面为 n·x = d。"""
    n = np.asarray(mesh.face_normals, float)
    a = np.asarray(mesh.area_faces, float)
    v = np.asarray(mesh.vertices, float)
    f = np.asarray(mesh.faces, int)
    total = a.sum()
    if total <= 0:
        return None, None
    # 每个面的偏移
    d_face = np.einsum("ij,ij->i", n, v[f[:, 0]])
    cos_tol = np.cos(np.radians(ang_tol_deg))
    used = np.zeros(len(n), bool)
    planes_n, planes_d = [], []
    for seed in np.argsort(-a):
        if used[seed]:
            continue
        sim = ((n @ n[seed]) >= cos_tol) & (~used)
        if not sim.any():
            continue
        w = a[sim]
        nn = (n[sim] * w[:, None]).sum(axis=0)
        ln = np.linalg.norm(nn)
        if ln < 1e-12:
            used[seed] = True; continue
        nn /= ln
        dd = float((d_face[sim] * w).sum() / w.sum())
        used |= sim
        planes_n.append(nn); planes_d.append(dd)
    return np.array(planes_n), np.array(planes_d)


def rebuild(mesh):
    """按合并后的平面集合重建凸包。失败则原样返回。"""
    from scipy.spatial import HalfspaceIntersection, ConvexHull
    N, D = merged_planes(mesh)
    if N is None or len(N) < 4:
        return mesh, 0
    # scipy 约定 A·x + b <= 0，我们的平面是 n·x <= d
    halfspaces = np.hstack([N, -D[:, None]])
    interior = np.asarray(mesh.vertices, float).mean(axis=0)
    # 内点必须严格在所有半空间内
    slack = D - N @ interior
    if slack.min() <= 1e-9:
        return mesh, 0
    try:
        hi = HalfspaceIntersection(halfspaces, interior)
        pts = np.asarray(hi.intersections, float)
        if len(pts) < 4:
            return mesh, 0
        hull = ConvexHull(pts)
        out = trimesh.Trimesh(vertices=pts[hull.vertices], process=True)
        out = trimesh.convex.convex_hull(out)
        if out.volume <= 0:
            return mesh, 0
        return out, len(N)
    except Exception:
        return mesh, 0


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
    th = np.arccos(np.clip(u[:, 2], -1, 1)); ph = np.arctan2(u[:, 1], u[:, 0]) + np.pi
    key = np.clip((th / np.pi * 8).astype(int), 0, 7) * 8 + \
          np.clip((ph / (2*np.pi) * 8).astype(int), 0, 7)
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
    print(f"{'对象':20s} {'块':>4s} {'重建':>5s} {'面数 前→后':>16s} "
          f"{'体积变化':>9s} {'有效法向 前→后':>18s}")
    print("-" * 80)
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
        f0 = sum(len(h.faces) for h in hulls); v0 = sum(abs(h.volume) for h in hulls)
        out, ok = [], 0
        for h in hulls:
            hh, k = rebuild(h)
            out.append(hh); ok += 1 if k else 0
        after = eff_normals(out)
        f1 = sum(len(h.faces) for h in out); v1 = sum(abs(h.volume) for h in out)
        dv = (v1 - v0) / max(v0, 1e-12) * 100
        rows.append((name, before, after, dv))
        print(f"{name:20s} {len(hulls):4d} {ok:5d} {f0:7d} → {f1:6d} "
              f"{dv:8.2f}% {before:8.2f} → {after:7.2f}", flush=True)
    if rows:
        print("-" * 80)
        print(f"有效法向数 中位 {st.median(r[1] for r in rows):.2f} → "
              f"{st.median(r[2] for r in rows):.2f}")
        print(f"体积变化 中位 {st.median(abs(r[3]) for r in rows):.2f}%  "
              f"最大 {max(abs(r[3]) for r in rows):.2f}%")


if __name__ == "__main__":
    main()
