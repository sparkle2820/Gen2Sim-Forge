# -*- coding: utf-8 -*-
"""手工碰撞体 vs CoACD：内腔保留程度。

块数假设被否定（中位仅 2.0x，且方向不一致：ketchup 12→2、wine_bottle 21→2 反而变少）。
数据指向另一处：原件 17/18 件是纯 box，且是**手工摆放**的——
akita_black_bowl 用 40 个 box 拼一个碗、white_yellow_mug 39 个。
这不是简单包络，是按物体的**功能结构**摆的。

内腔是最可能编码功能信息的地方：碗要能装东西、杯要能抓握。
用同一把尺子量两者：中心竖线被占据比例、中段水平截面自由面积。
"""
import glob, os, sys, tempfile, shutil
import numpy as np, trimesh, mujoco
import xml.etree.ElementTree as ET
sys.path.insert(0, "/root")
from libero_swap import CATS, object_dir, BACKUP
from msh_io import read_msh

ASSETS = "/root/openvla-oft/LIBERO/libero/libero/assets"


def collider_meshes(xml):
    """编译后把 group=0 的 geom 取成三角面（box 转 8 顶点立方体）。"""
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


def inside_any(meshes, pts, eps=1e-9):
    """点是否落在任一凸体内。用平面判据（这些都是凸体），纯 numpy。"""
    hit = np.zeros(len(pts), bool)
    for m in meshes:
        v0 = m.vertices[m.faces[:, 0]]
        n = m.face_normals
        d = np.einsum("pij,ij->pi", pts[:, None, :] - v0[None], n)
        hit |= (d <= eps).all(axis=1)
    return hit


def probe(meshes, n=41):
    lo = np.min([m.bounds[0] for m in meshes], axis=0)
    hi = np.max([m.bounds[1] for m in meshes], axis=0)
    c = (lo + hi) / 2
    zs = np.linspace(lo[2], hi[2], n)
    col = np.column_stack([np.full(n, c[0]), np.full(n, c[1]), zs])
    occ = inside_any(meshes, col).mean()
    zmid = lo[2] + (hi[2] - lo[2]) * 0.6
    xs = np.linspace(lo[0], hi[0], 21); ys = np.linspace(lo[1], hi[1], 21)
    grid = np.array([[x, y, zmid] for x in xs for y in ys])
    free = 1.0 - inside_any(meshes, grid).mean()
    return occ, free


print(f"{'对象':22s} | {'手工 竖线':>9s} {'截面自由':>9s} | {'CoACD 竖线':>10s} {'截面自由':>9s}")
print("-" * 70)
for name in CATS:
    live = os.path.join(object_dir(name), name + ".xml")
    back = os.path.join(BACKUP, os.path.relpath(live, ASSETS))
    if not os.path.exists(back):
        continue
    try:
        hm = collider_meshes(back)
    except Exception as e:
        print(f"{name:22s} 手工读取失败 {str(e)[:40]}"); continue
    if not hm:
        continue
    ho, hf = probe(hm)
    # CoACD 侧：现场生成（不碰在用资产）
    print(f"{name:22s} | {ho*100:8.1f}% {hf*100:8.1f}% |", flush=True)
