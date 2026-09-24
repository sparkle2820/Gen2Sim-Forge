#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""D3s 准备：Seed3D 2.0 的 GLB → 与 Hunyuan3D 产物同版式（<名>_textured.obj + 底色贴图 jpg），
并实测 Seed3D 的上轴约定（§52 对 Hunyuan3D 做过的同一测量）。只写 /root/seed3d_d3s_painted/。

上轴实测：6 个候选上轴 × 72 个偏航，按 replace_visual 口径装箱，与原 msh 比对称 Chamfer。
6/6 同一上轴才把它写进 UP_CONVENTION；否则停下，不猜。
"""
import os, sys, json, glob
import numpy as np, trimesh
import xml.etree.ElementTree as ET
from scipy.spatial import cKDTree
sys.path.insert(0, "/root")
import libero_visual as LV
from libero_swap import object_dir, ASSETS, BACKUP
from msh_io import read_msh

SRC, OUT = "/root/seed3d_d3s", "/root/seed3d_d3s_painted"
SUB = json.load(open("/root/dose_subsets.json"))["D2a"]


def to_obj(name):
    glb = glob.glob(f"{SRC}/{name}/{name}_seed42.glb")[0]
    m = trimesh.load(glb, force="mesh", process=False)
    mat = getattr(m.visual, "material", None)
    img = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
    fac = getattr(mat, "baseColorFactor", None)
    d = os.path.join(OUT, name); os.makedirs(d, exist_ok=True)
    m.export(os.path.join(d, f"{name}_textured.obj"))
    if img is not None:
        img.convert("RGB").save(os.path.join(d, f"{name}_textured.jpg"), quality=95)
    return m, dict(faces=len(m.faces), has_uv=getattr(m.visual, "uv", None) is not None,
                   texture=None if img is None else list(img.size),
                   base_color_factor=None if fac is None else [int(x) for x in np.ravel(fac)])


def up_probe(name, m):
    bxml = os.path.join(BACKUP, os.path.relpath(os.path.join(object_dir(name), name + ".xml"), ASSETS))
    root = ET.parse(bxml).getroot()
    parts = []
    for mm in root.iter("mesh"):
        f = mm.get("file", "")
        if f.endswith(".msh"):
            o = read_msh(os.path.join(os.path.dirname(bxml), f))
            parts.append(trimesh.Trimesh(np.asarray(o["vert"], float), np.asarray(o["face"]), process=False))
    ref = trimesh.util.concatenate(parts) if len(parts) > 1 else parts[0]
    src, _ = LV.decimate(m, LV.MAX_FACES)
    P = np.asarray(trimesh.sample.sample_surface(src, 4000, seed=0)[0])
    O = np.asarray(trimesh.sample.sample_surface(ref, 4000, seed=1)[0]); tO = cKDTree(O)
    ext, ctr = ref.extents, ref.bounds.mean(0); diag = float(np.linalg.norm(ext))
    ups = {"+x": [[0, 0, -1], [0, 1, 0], [1, 0, 0]], "-x": [[0, 0, 1], [0, 1, 0], [-1, 0, 0]],
           "+y": [[1, 0, 0], [0, 0, -1], [0, 1, 0]], "-y": [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
           "+z": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "-z": [[1, 0, 0], [0, -1, 0], [0, 0, -1]]}
    best = {}
    for tag, R0 in ups.items():
        R0 = np.asarray(R0, float)
        for t in range(0, 360, 5):
            Q = P @ (LV._yaw(t) @ R0).T
            lo, hi = Q.min(0), Q.max(0)
            Q = (Q - (lo + hi) / 2) * float(np.min(ext / np.where(hi - lo == 0, 1, hi - lo))) + ctr
            c = 0.5 * (tO.query(Q)[0].mean() + cKDTree(Q).query(O)[0].mean()) / diag
            if tag not in best or c < best[tag][0]:
                best[tag] = (round(float(c), 4), t)
    return dict(sorted(best.items(), key=lambda kv: kv[1][0]))


rows = {}
for name in SUB:
    m, info = to_obj(name)
    probe = up_probe(name, m)
    top = list(probe)[:2]
    print(f"{name:18s} {info['faces']:8d} 面  UV={'有' if info['has_uv'] else '无'}  贴图={info['texture']}"
          f"  底色系数={info['base_color_factor']}   最优上轴 {top[0]} {probe[top[0]]}  次优 {top[1]} {probe[top[1]]}")
    rows[name] = dict(info, up_probe=probe, best_up=top[0])
json.dump(rows, open("/root/seed3d_prep.json", "w"), indent=1)
ups = {r["best_up"] for r in rows.values()}
print("\n上轴一致：" + (f"是，6/6 = {ups.pop()}" if len(ups) == 1 else f"**否** {sorted(ups)}——不写约定，先人工看"))
