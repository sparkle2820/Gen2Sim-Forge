# -*- coding: utf-8 -*-
"""壁面法向一致性：手工 box vs CoACD 凸包（两侧同口径）。

第一版只算了手工侧，且 import 时触发了被导入模块的顶层代码
（那个模块缺 __main__ 保护）。这一版自带 collider_meshes，不再 import。

度量：面积加权的法向分布熵，报「有效法向数」= exp(H)。
  几个大平面 → 少数几个有效法向
  许多小碎面 → 有效法向数大
按面积加权：碎面多但面积小的话影响本就小，不该等权计入。
"""
import os, sys, tempfile, shutil
import numpy as np, trimesh, mujoco
import xml.etree.ElementTree as ET
sys.path.insert(0, "/root")
from libero_swap import CATS, object_dir, BACKUP
from msh_io import read_msh

ASSETS = "/root/openvla-oft/LIBERO/libero/libero/assets"

if os.environ.get("OMP_NUM_THREADS") != "1" and not os.environ.get("ALLOW_MT"):
    sys.exit("需 OMP_NUM_THREADS=1 或 ALLOW_MT=1")


def collider_meshes(xml):
    m = mujoco.MjModel.from_xml_path(xml)
    out = []
    for g in range(m.ngeom):
        if m.geom_group[g] != 0:
            continue
        R = np.zeros(9); mujoco.mju_quat2Mat(R, m.geom_quat[g]); R = R.reshape(3, 3)
        T = np.eye(4); T[:3, :3] = R; T[:3, 3] = m.geom_pos[g]
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
            b = trimesh.creation.box(extents=2 * m.geom_size[g]); b.apply_transform(T)
            out.append(b)
        elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[g]
            v0, nv = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
            f0, nf = m.mesh_faceadr[mid], m.mesh_facenum[mid]
            t = trimesh.Trimesh(vertices=m.mesh_vert[v0:v0+nv].reshape(-1, 3),
                                faces=m.mesh_face[f0:f0+nf].reshape(-1, 3),
                                process=False)
            t.apply_transform(T); out.append(t)
    return out


def visual_mesh(name):
    d = os.path.join(BACKUP, os.path.relpath(object_dir(name), ASSETS))
    root = ET.parse(os.path.join(d, name + ".xml")).getroot()
    assets = {m.get("name"): m for m in root.iter("mesh")}
    pieces = []
    for g in root.iter("geom"):
        if g.get("type") == "mesh" and g.get("group") == "1":
            ma = assets.get(g.get("mesh"))
            if ma is None: continue
            p = os.path.join(d, ma.get("file"))
            if not os.path.exists(p): continue
            mm = read_msh(p)
            t = trimesh.Trimesh(vertices=np.array(mm["vert"], float),
                                faces=np.array(mm["face"], int), process=False)
            t.apply_scale([float(x) for x in ma.get("scale", "1 1 1").split()])
            pieces.append(t)
    if not pieces: return None
    return trimesh.util.concatenate(pieces) if len(pieces) > 1 else pieces[0]


def eff_normals(meshes):
    dirs, areas = [], []
    for m in meshes:
        if len(m.faces) == 0: continue
        dirs.append(np.asarray(m.face_normals, float))
        areas.append(np.asarray(m.area_faces, float))
    if not dirs: return None, 0
    d = np.vstack(dirs); a = np.concatenate(areas)
    if a.sum() <= 0: return None, len(d)
    n = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
    theta = np.arccos(np.clip(n[:, 2], -1, 1))
    phi = np.arctan2(n[:, 1], n[:, 0]) + np.pi
    key = np.clip((theta / np.pi * 8).astype(int), 0, 7) * 8 + \
          np.clip((phi / (2 * np.pi) * 8).astype(int), 0, 7)
    w = np.bincount(key, weights=a, minlength=64)
    p = w[w > 0] / w.sum()
    return float(np.exp(-(p * np.log(p)).sum())), len(d)


def main():
    import coacd, statistics as st
    print(f"{'对象':22s} | {'手工':>7s} {'面':>6s} | {'CoACD':>7s} {'面':>6s} | {'倍数':>6s}")
    print("-" * 68)
    ratios = []
    for name in CATS:
        back = os.path.join(BACKUP, os.path.relpath(
            os.path.join(object_dir(name), name + ".xml"), ASSETS))
        if not os.path.exists(back):
            continue
        try:
            hm = collider_meshes(back)
        except Exception:
            continue
        if not hm:
            continue
        he, hn = eff_normals(hm)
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
        ce, cn = eff_normals(hulls)
        r = ce / he if he else float("nan")
        ratios.append(r)
        print(f"{name:22s} | {he:7.2f} {hn:6d} | {ce:7.2f} {cn:6d} | {r:5.2f}x",
              flush=True)
    if ratios:
        print("-" * 68)
        print(f"有效法向数比（CoACD/手工）中位 {st.median(ratios):.2f}x  "
              f"最小 {min(ratios):.2f}x  最大 {max(ratios):.2f}x")


if __name__ == "__main__":
    main()
