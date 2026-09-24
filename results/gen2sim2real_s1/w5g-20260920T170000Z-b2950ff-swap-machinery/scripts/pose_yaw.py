#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""只读：上轴固定为生成器约定 +y→+z 后，用三种分数扫偏航，看它们对杯把是否一致。

分数：mean Chamfer（对小特征迟钝）、p95 对称距离（杯把放错时原件把手点离生成件很远）、
俯视剪影 IoU（64×64 栅格）。三者都在 replace_visual 同口径的摆放下算。
另画三视图叠加图：灰=原件，红=现行 align_axes，蓝=修后。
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
NS = 6000
R_UP = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.0]])   # 源 +y → +z

def yaw(t):
    c, s = np.cos(np.radians(t)), np.sin(np.radians(t))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])

def place(P, R, ext, ctr):
    Q = P @ R.T
    lo, hi = Q.min(0), Q.max(0)
    s = float(np.min(ext / np.where(hi - lo == 0, 1, hi - lo)))
    return (Q - (lo + hi) / 2) * s + ctr

def perm_matrix(perm):
    R = np.zeros((3, 3))
    for o, i in enumerate(perm): R[o, i] = 1.0
    if np.linalg.det(R) < 0: R[2, :] *= -1.0
    return R

def occ(Q, lo, hi, n=64):
    ij = np.clip(((Q[:, :2] - lo[:2]) / (hi[:2] - lo[:2]) * n).astype(int), 0, n - 1)
    g = np.zeros((n, n), bool); g[ij[:, 0], ij[:, 1]] = True
    return g

def scores(Q, O, tO, lo, hi, d):
    tQ = cKDTree(Q)
    a, b = tO.query(Q)[0], tQ.query(O)[0]
    ch = 0.5 * (a.mean() + b.mean()) / d
    p95 = max(np.percentile(a, 95), np.percentile(b, 95)) / d
    g1, g2 = occ(Q, lo, hi), occ(O, lo, hi)
    iou = (g1 & g2).sum() / max(1, (g1 | g2).sum())
    return ch, p95, iou

out = {}
fig, axs = plt.subplots(len(SUB), 3, figsize=(9, 3 * len(SUB)))
for r, name in enumerate(SUB):
    xml = os.path.join(object_dir(name), name + ".xml")
    bxml = os.path.join(BACKUP, os.path.relpath(xml, ASSETS))
    root = ET.parse(bxml).getroot()
    rels = [m.get("file") for m in root.iter("mesh") if (m.get("file") or "").endswith(".msh")]
    parts = []
    for rel in rels:
        o = read_msh(os.path.join(os.path.dirname(bxml), rel))
        parts.append(trimesh.Trimesh(np.asarray(o["vert"], float), np.asarray(o["face"]), process=False))
    whole = trimesh.util.concatenate(parts) if len(parts) > 1 else parts[0]
    src = trimesh.load(f"/root/m1_painted/{name}/{name}_textured.obj", force="mesh", process=False)
    src, _ = LV.decimate(src, LV.MAX_FACES)
    P = np.asarray(trimesh.sample.sample_surface(src, NS, seed=0)[0])
    O = np.asarray(trimesh.sample.sample_surface(whole, NS, seed=1)[0]); tO = cKDTree(O)
    ext, ctr = whole.extents, whole.bounds.mean(0); d = float(np.linalg.norm(ext))
    lo, hi = whole.bounds[0] - 0.05 * ext, whole.bounds[1] + 0.05 * ext
    curve = []
    for t in range(0, 360, 5):
        curve.append((t,) + scores(place(P, yaw(t) @ R_UP, ext, ctr), O, tO, lo, hi, d))
    C = np.array(curve)
    bch, bp, bi = int(C[np.argmin(C[:, 1]), 0]), int(C[np.argmin(C[:, 2]), 0]), int(C[np.argmax(C[:, 3]), 0])
    # 现行 align_axes（对第一个 msh 的包围盒；单部件即整件）
    _, perm, _ = LV.align_axes(src, parts[0].extents)
    Rc = perm_matrix(perm)
    cur = scores(place(P, Rc, ext, ctr), O, tO, lo, hi, d)
    print(f"{name:18s} 最优偏航  Chamfer:{bch:3d}°  p95:{bp:3d}°  俯视IoU:{bi:3d}°   "
          f"范围 Chamfer {C[:,1].min():.4f}–{C[:,1].max():.4f}  p95 {C[:,2].min():.3f}–{C[:,2].max():.3f}  "
          f"IoU {C[:,3].min():.3f}–{C[:,3].max():.3f}")
    print(f"{'':18s} 现行 align_axes perm={list(perm)}: Chamfer {cur[0]:.4f}  p95 {cur[1]:.3f}  IoU {cur[2]:.3f}")
    out[name] = dict(curve=C.round(4).tolist(), best_chamfer=bch, best_p95=bp, best_iou=bi,
                     current=dict(perm=[int(x) for x in perm], chamfer=round(cur[0], 4),
                                  p95=round(cur[1], 4), iou=round(cur[2], 4)))
    # 三视图：以 p95 最优偏航为「修后」
    Qc = place(P, Rc, ext, ctr); Qf = place(P, yaw(bp) @ R_UP, ext, ctr)
    for c, (i, j, lab) in enumerate([(0, 1, "俯视 x-y"), (0, 2, "侧视 x-z"), (1, 2, "侧视 y-z")]):
        ax = axs[r, c]
        ax.scatter(O[::3, i], O[::3, j], s=0.3, c="0.6")
        ax.scatter(Qc[::3, i], Qc[::3, j], s=0.3, c="tab:red", alpha=0.5)
        ax.scatter(Qf[::3, i], Qf[::3, j], s=0.3, c="tab:blue", alpha=0.5)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        if c == 0: ax.set_ylabel(name, fontsize=8)
        if r == 0: ax.set_title(["top x-y", "side x-z", "side y-z"][c], fontsize=9)
fig.suptitle("grey = original msh, red = align_axes (current), blue = +y-up + registered yaw", fontsize=9)
fig.tight_layout(); fig.savefig("/root/fig_pose_fix.png", dpi=110)
json.dump(out, open("/root/pose_yaw.json", "w"), indent=1)
print("写出 /root/pose_yaw.json /root/fig_pose_fix.png")
