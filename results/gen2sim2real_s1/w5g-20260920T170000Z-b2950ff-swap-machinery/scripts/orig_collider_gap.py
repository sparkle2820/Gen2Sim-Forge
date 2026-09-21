# -*- coding: utf-8 -*-
"""LIBERO 原始碰撞体相对视觉面的外扩量——阈值扫描的校准靶。

没有这个数，「我们的碰撞体够不够贴」就只是拍脑袋。原资产是手工调的，
它的外扩量就是这个基准该容忍的量级。
用 MuJoCo 自己把 box/mesh 图元转成三角面，避免自己实现 box->mesh 出错。
"""
import glob, os, sys
import numpy as np, trimesh, mujoco
sys.path.insert(0, "/root")
from msh_io import read_msh
from libero_swap import CATS, object_dir, BACKUP
import xml.etree.ElementTree as ET

ASSETS = "/root/openvla-oft/LIBERO/libero/libero/assets"


def visual_mesh(d, name):
    xmls = sorted(glob.glob(os.path.join(d, "*.xml")))
    main = [x for x in xmls if os.path.basename(x) == name + ".xml"] or xmls[:1]
    root = ET.parse(main[0]).getroot()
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
            if g.get("pos"):
                t.apply_translation([float(x) for x in g.get("pos").split()])
            pieces.append(t)
    if not pieces: return None, None
    return (trimesh.util.concatenate(pieces) if len(pieces) > 1 else pieces[0]), main[0]


def collider_meshes(xml):
    """用 MuJoCo 编译后读 geom 的实际几何，box 转成 8 顶点立方体。"""
    m = mujoco.MjModel.from_xml_path(xml)
    out = []
    for gid in range(m.ngeom):
        if m.geom_group[gid] != 0:
            continue
        t = m.geom_type[gid]
        pos = m.geom_pos[gid]; quat = m.geom_quat[gid]
        R = np.zeros(9); mujoco.mju_quat2Mat(R, quat); R = R.reshape(3, 3)
        if t == mujoco.mjtGeom.mjGEOM_BOX:
            s = m.geom_size[gid]
            box = trimesh.creation.box(extents=2 * s)
            box.apply_transform(np.block([[R, pos.reshape(3, 1)], [np.zeros(3), 1]]))
            out.append(box)
        elif t == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[gid]
            v0, nv = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
            f0, nf = m.mesh_faceadr[mid], m.mesh_facenum[mid]
            V = m.mesh_vert[v0:v0+nv].reshape(-1, 3)
            F = m.mesh_face[f0:f0+nf].reshape(-1, 3)
            mm = trimesh.Trimesh(vertices=V, faces=F, process=False)
            mm.apply_transform(np.block([[R, pos.reshape(3, 1)], [np.zeros(3), 1]]))
            out.append(mm)
    return out


print(f"{'对象':22s} {'图元':>4s} {'外扩95%mm':>10s} {'最大mm':>9s}")
rng = np.random.default_rng(0)
for name in CATS:
    d = os.path.join(BACKUP, os.path.relpath(object_dir(name), ASSETS))
    vis, xml = visual_mesh(d, name)
    if vis is None: continue
    try:
        cols = collider_meshes(xml)
    except Exception as e:
        print(f"{name:22s} 跳过: {str(e)[:60]}"); continue
    if not cols:
        print(f"{name:22s} 无碰撞图元"); continue
    pts = np.vstack([c.sample(max(200, 4000 // len(cols))) for c in cols])
    d_ = trimesh.proximity.ProximityQuery(vis).signed_distance(pts)
    out = np.clip(-d_, 0, None)
    print(f"{name:22s} {len(cols):4d} {np.percentile(out,95)*1000:10.2f} {out.max()*1000:9.2f}")
