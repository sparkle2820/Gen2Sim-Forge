# -*- coding: utf-8 -*-
"""凸包是否把容器内腔填实——快版。

trimesh.contains 走射线法，66k 面 x 4 万点跑不完。凸包可以用平面判据：
点在凸多面体内 <=> 对所有面 (p - v0)·n <= eps。纯 numpy，瞬时。

两个指标：
  体积比 = sum(凸包体积) / |原网格体积|。容器被填实时远大于 1。
  中心探针 = 过物体中心的竖直线上，被凸包占据的高度比例。
             内腔通畅的容器，上半段应当是空的。
"""
import glob, os, sys, xml.etree.ElementTree as ET
import numpy as np, trimesh
sys.path.insert(0, "/root")
from msh_io import read_msh
from libero_swap import CATS, object_dir


def inside_convex(mesh, pts, eps=1e-9):
    v0 = mesh.vertices[mesh.faces[:, 0]]
    n = mesh.face_normals
    d = np.einsum("pij,ij->pi", pts[:, None, :] - v0[None], n)
    return (d <= eps).all(axis=1)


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
            pieces.append(t)
    if not pieces: return None, None
    vis = trimesh.util.concatenate(pieces) if len(pieces) > 1 else pieces[0]
    return vis, os.path.basename(main[0])[:-4]


print(f"{'对象':22s} {'块':>3s} {'原体积cm3':>10s} {'凸包和':>9s} {'比':>6s} {'中心竖线占据':>12s}")
for name in CATS:
    d = object_dir(name)
    vis, base = visual_mesh(d, name)
    if vis is None: continue
    hulls = [trimesh.load(h, force="mesh", process=False)
             for h in sorted(glob.glob(os.path.join(d, "collision_coacd", base + "_coacd_*.obj")))]
    if not hulls: continue
    v_vis = abs(vis.volume) * 1e6
    v_h = sum(abs(h.volume) for h in hulls) * 1e6
    lo, hi = vis.bounds
    c = (lo + hi) / 2
    zs = np.linspace(lo[2], hi[2], 200)
    col = np.column_stack([np.full_like(zs, c[0]), np.full_like(zs, c[1]), zs])
    occ = np.zeros(len(zs), bool)
    for h in hulls:
        occ |= inside_convex(h, col)
    print(f"{name:22s} {len(hulls):3d} {v_vis:10.2f} {v_h:9.2f} "
          f"{v_h/max(v_vis,1e-9):6.2f} {occ.mean()*100:11.1f}%")
