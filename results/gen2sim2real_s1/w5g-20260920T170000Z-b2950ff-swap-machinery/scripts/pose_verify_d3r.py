#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""只读核验：D3r 实际写到盘上的视觉，与原件的差，和 D3a 的摆放放在同一把尺上比。

D3r：读当前 XML 的视觉 msh（已替换）。
D3a：按旧口径（align_axes → 各 msh 等比装箱）在内存里重建，不写盘。
原件：备份目录里的主 XML 与 msh。
尺：对称 Chamfer 均值 / 原件包围盒对角线，另报 p95；并画三视图（灰=原件 红=D3a 蓝=D3r）。
"""
import os, sys, json
import numpy as np, trimesh
from scipy.spatial import cKDTree
import xml.etree.ElementTree as ET
sys.path.insert(0, "/root")
import libero_visual as LV
from libero_swap import object_dir, ASSETS, BACKUP
from msh_io import read_msh
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

SUB = json.load(open("/root/dose_subsets.json"))["D2a"]
LABEL = sys.argv[1] if len(sys.argv) > 1 else "D3r"   # D3h 复用本脚本（§55）

def vis_parts(xml):
    root = ET.parse(xml).getroot()
    assets = {m.get("name"): m for m in root.iter("mesh")}
    out = []
    for g in root.iter("geom"):
        a = assets.get(g.get("mesh"))
        if g.get("group") == "1" and a is not None and a.get("file", "").endswith(".msh"):
            p = os.path.join(os.path.dirname(xml), a.get("file"))
            o = read_msh(p)
            out.append(trimesh.Trimesh(np.asarray(o["vert"], float), np.asarray(o["face"]), process=False))
    return out

def cat(ms):
    return trimesh.util.concatenate(ms) if len(ms) > 1 else ms[0]

def metric(A, B, diag):
    a = cKDTree(B).query(A)[0]; b = cKDTree(A).query(B)[0]
    return 0.5 * (a.mean() + b.mean()) / diag, max(np.percentile(a, 95), np.percentile(b, 95)) / diag

rows = []
fig, axs = plt.subplots(len(SUB), 3, figsize=(9, 3 * len(SUB)))
for r, name in enumerate(SUB):
    xml = os.path.join(object_dir(name), name + ".xml")
    bxml = os.path.join(BACKUP, os.path.relpath(xml, ASSETS))
    orig_parts = vis_parts(bxml); orig = cat(orig_parts)
    d3r = cat(vis_parts(xml))
    src = trimesh.load(f"/root/m1_painted/{name}/{name}_textured.obj", force="mesh", process=False)
    src, _ = LV.decimate(src, LV.MAX_FACES)
    old = []
    for op in orig_parts:
        ext = op.extents; ctr = op.bounds.mean(0)
        m, _, _ = LV.align_axes(src, ext)
        m = LV.normalize_to(m, ext, per_axis=False); m.apply_translation(ctr)
        old.append(m)
    d3a = cat(old)
    diag = float(np.linalg.norm(orig.extents))
    O = np.asarray(trimesh.sample.sample_surface(orig, 5000, seed=1)[0])
    A = np.asarray(trimesh.sample.sample_surface(d3a, 5000, seed=0)[0])
    Rr = np.asarray(trimesh.sample.sample_surface(d3r, 5000, seed=0)[0])
    ca, pa = metric(A, O, diag); cr, pr = metric(Rr, O, diag)
    inside = bool(np.all(d3r.bounds[0] >= orig.bounds[0] - 1e-6 * diag)
                  and np.all(d3r.bounds[1] <= orig.bounds[1] + 1e-6 * diag))
    print(f"{name:18s} D3a Chamfer {ca:.4f} p95 {pa:.3f}   {LABEL} Chamfer {cr:.4f} p95 {pr:.3f}"
          f"   {LABEL} 在原包围盒内: {'是' if inside else '**否**'}   视觉 msh 数 {len(orig_parts)}→{len(vis_parts(xml))}")
    rows.append(dict(obj=name, d3a_chamfer=round(ca, 4), d3a_p95=round(pa, 4),
                     d3r_chamfer=round(cr, 4), d3r_p95=round(pr, 4), d3r_inside_bbox=inside))
    for c, (i, j) in enumerate([(0, 1), (0, 2), (1, 2)]):
        ax = axs[r, c]
        ax.scatter(O[::3, i], O[::3, j], s=0.3, c="0.6")
        ax.scatter(A[::3, i], A[::3, j], s=0.3, c="tab:red", alpha=0.45)
        ax.scatter(Rr[::3, i], Rr[::3, j], s=0.3, c="tab:blue", alpha=0.45)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        if c == 0: ax.set_ylabel(name, fontsize=8)
        if r == 0: ax.set_title(["top x-y", "side x-z", "side y-z"][c], fontsize=9)
fig.suptitle("grey = original, red = D3a placement (align_axes), blue = " + LABEL + " as written", fontsize=9)
fig.tight_layout(); fig.savefig(f"/root/fig_{LABEL.lower()}_pose.png", dpi=110)
json.dump(rows, open(f"/root/{LABEL.lower()}_pose_verify.json", "w"), indent=1)
print(f"写出 /root/{LABEL.lower()}_pose_verify.json /root/fig_{LABEL.lower()}_pose.png")
