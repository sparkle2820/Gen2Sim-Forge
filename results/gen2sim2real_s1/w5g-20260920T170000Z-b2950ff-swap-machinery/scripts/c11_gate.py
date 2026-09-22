#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""C11 空腔门禁：量碰撞体**集合**的中心竖线空腔，原始 box 并集 vs C11 凸包并集。

为什么必须量而不是看图：已经两次被渲染角度骗过（把 LIBERO basket 的开口碰撞体
读成实心闭盒；把 25 度输入生成的开口篮读成闭盒）。深腔在斜视角下就是像顶盖。

判据：沿物体中心竖线自顶向下取 400 点，点落在**任一**碰撞块内部即算实体。
报「顶面往下第一次进入实体」的深度占总高比例。开口容器该有一段空腔。
C11 把 basket 的 cap 从 42 砍到 5，最可能压成闭盒——这就是本门禁要拦的。
"""
import os, sys, glob, json
import numpy as np, trimesh
import xml.etree.ElementTree as ET
sys.path.insert(0, "/root")
from libero_swap import CATS, object_dir, ASSETS, BACKUP

N = 400
# 容器类：有功能性内腔，空腔被填死就是硬伤
CONTAINER = {"basket", "akita_black_bowl", "porcelain_mug", "red_coffee_mug",
             "white_yellow_mug", "plate", "chefmate_8_frypan", "moka_pot"}


def _quat(g):
    q = g.get("quat")
    if q:
        w, x, y, z = [float(v) for v in q.split()]
        return trimesh.transformations.quaternion_matrix([w, x, y, z])
    e = g.get("euler")
    if e:
        a, b, c = [float(v) for v in e.split()]
        return trimesh.transformations.euler_matrix(a, b, c)
    return np.eye(4)


def _xform(el):
    T = _quat(el)
    p = el.get("pos")
    if p:
        T[:3, 3] = [float(v) for v in p.split()]
    return T


def collider_meshes(xml_path):
    """返回该 XML 的碰撞块列表（米制，已应用 body/geom 变换）。"""
    d = os.path.dirname(xml_path)
    tree = ET.parse(xml_path); root = tree.getroot()
    assets = {m.get("name"): m for m in root.iter("mesh")}
    out = []

    def walk(el, T):
        for body in el.findall("body"):
            walk(body, T @ _xform(body))
        for g in el.findall("geom"):
            if g.get("group") == "1" or "visual" in (g.get("class") or ""):
                continue
            if not (g.get("group") == "0" or "collision" in (g.get("class") or "")):
                continue
            ty = g.get("type") or "mesh"
            Tg = T @ _xform(g)
            if ty == "box":
                hx, hy, hz = [float(v) for v in g.get("size").split()]
                m = trimesh.creation.box(extents=[2*hx, 2*hy, 2*hz])
            elif ty == "cylinder":
                r, h = [float(v) for v in g.get("size").split()[:2]]
                m = trimesh.creation.cylinder(radius=r, height=2*h)
            elif ty == "capsule":
                r, h = [float(v) for v in g.get("size").split()[:2]]
                m = trimesh.creation.capsule(radius=r, height=2*h)
            elif ty == "mesh":
                ma = assets.get(g.get("mesh"))
                if ma is None: continue
                p = os.path.join(d, ma.get("file", ""))
                if not os.path.exists(p): continue
                m = trimesh.load(p, force="mesh", process=False)
                s = ma.get("scale")
                if s: m.apply_scale([float(v) for v in s.split()])
            else:
                continue
            m.apply_transform(Tg)
            out.append(m)

    for wb in root.iter("worldbody"):
        walk(wb, np.eye(4))
    if not out:                      # 有些件 geom 直接挂在根 body 下
        walk(root, np.eye(4))
    return out


def cavity(meshes):
    """中心竖线自顶向下：空腔占总高的比例；None 表示无法判定。"""
    if not meshes:
        return None, None, None
    lo = np.min([m.bounds[0] for m in meshes], axis=0)
    hi = np.max([m.bounds[1] for m in meshes], axis=0)
    c = (lo + hi) / 2.0
    zs = np.linspace(hi[2], lo[2], N)
    pts = np.column_stack([np.full(N, c[0]), np.full(N, c[1]), zs])
    solid = np.zeros(N, bool)
    for m in meshes:
        try:
            solid |= m.contains(pts)
        except Exception:
            try:
                solid |= trimesh.convex.convex_hull(m).contains(pts)
            except Exception:
                pass
    first = np.argmax(solid) if solid.any() else N
    frac = first / N
    return frac, float(hi[2] - lo[2]), int(solid.sum())


rows = []
print(f"{'对象':26s} {'原始空腔%':>9s} {'C11空腔%':>9s} {'差':>7s} {'块数':>5s}  判定")
print("-" * 72)
bad = []
for name in CATS:
    xs = sorted(glob.glob(os.path.join(object_dir(name), "*.xml")))
    if not xs: continue
    x = xs[0]
    bx = os.path.join(BACKUP, os.path.relpath(x, ASSETS))
    try:
        mo = collider_meshes(bx); mc = collider_meshes(x)
    except Exception as e:
        print(f"{name:26s} 解析失败 {type(e).__name__}: {e}"); continue
    fo, ho, _ = cavity(mo); fc, hc, _ = cavity(mc)
    if fo is None or fc is None:
        print(f"{name:26s} 无碰撞块"); continue
    d = (fc - fo) * 100
    verdict = "ok"
    if name in CONTAINER and fo > 0.05 and fc < fo * 0.5:
        verdict = "**空腔被填死**"; bad.append(name)
    elif name in CONTAINER and fo > 0.05 and fc < fo * 0.8:
        verdict = "空腔变浅"
    print(f"{name:26s} {fo*100:8.1f}% {fc*100:8.1f}% {d:+6.1f}pp {len(mc):5d}  {verdict}")
    rows.append(dict(name=name, orig_cavity=fo, c11_cavity=fc,
                     n_orig=len(mo), n_c11=len(mc), container=name in CONTAINER))

json.dump(rows, open("/root/c11_cavity.json", "w"), ensure_ascii=False, indent=1)
print("-" * 72)
print(("空腔门禁通过：无容器件被填死" if not bad
       else f"**空腔门禁不通过**：{', '.join(bad)} —— 不得进入评测"))
