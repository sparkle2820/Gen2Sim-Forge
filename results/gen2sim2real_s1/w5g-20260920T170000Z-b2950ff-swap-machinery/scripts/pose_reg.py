#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""只读：量 align_axes 的姿态到底错多少，并找出几何上最合身的朝向。

对 D2a 子集每个 msh：把生成件按 replace_visual 口径（decimate → 旋转 → 等比装进原包围盒
→ 移到原包围盒中心）放好，与原 msh 各在表面采 4000 点，算对称 Chamfer（除以原包围盒对角线）。
候选旋转 = 6 种「哪根源轴朝上」× 绕 z 的 72 个偏航（5° 步长）= 432 个真旋转（无镜像）。
多部件对象（moka_pot）用整件（各 msh 合并）配准，旋转对各 msh 共用。
"""
import os, sys, json
import numpy as np, trimesh
from scipy.spatial import cKDTree
import xml.etree.ElementTree as ET
sys.path.insert(0, "/root")
import libero_visual as LV
from libero_swap import object_dir, ASSETS, BACKUP
from msh_io import read_msh

SUB = json.load(open("/root/dose_subsets.json"))["D2a"]
NS = 4000
rng = np.random.default_rng(0)

def up_rotations():
    """6 个把某根源轴（±x/±y/±z）送到 +z 的真旋转。"""
    out = []
    for ax in range(3):
        for s in (1, -1):
            u = np.zeros(3); u[ax] = s
            z = np.array([0, 0, 1.0])
            v = np.cross(u, z); c = float(u @ z)
            if np.linalg.norm(v) < 1e-9:
                R = np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
            else:
                K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
                R = np.eye(3) + K + K @ K * (1 / (1 + c))
            out.append((f"{'+' if s > 0 else '-'}{'xyz'[ax]}", R))
    return out

def yaw(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])

def place(P, R, ext, ctr):
    """点集版的 旋转 → 等比装进 ext → 移到 ctr（与 normalize_to(per_axis=False) 同口径）。"""
    Q = P @ R.T
    lo, hi = Q.min(0), Q.max(0)
    e = np.where(hi - lo == 0, 1.0, hi - lo)
    s = float(np.min(ext / e))
    return (Q - (lo + hi) / 2) * s + ctr

def chamfer(A, tB, B, tA):
    return 0.5 * (tB.query(A)[0].mean() + tA.query(B)[0].mean())

def perm_matrix(perm):
    R = np.zeros((3, 3))
    for o, i in enumerate(perm): R[o, i] = 1.0
    if np.linalg.det(R) < 0: R[2, :] *= -1.0
    return R

rows = []
for name in SUB:
    xml = os.path.join(object_dir(name), name + ".xml")
    bxml = os.path.join(BACKUP, os.path.relpath(xml, ASSETS))
    root = ET.parse(bxml).getroot()
    rels = [m.get("file") for m in root.iter("mesh") if (m.get("file") or "").endswith(".msh")]
    origs = {}
    for rel in rels:
        o = read_msh(os.path.join(os.path.dirname(bxml), rel))
        origs[rel] = trimesh.Trimesh(np.asarray(o["vert"], float), np.asarray(o["face"]), process=False)
    whole = trimesh.util.concatenate(list(origs.values()))
    src = trimesh.load(f"/root/m1_painted/{name}/{name}_textured.obj", force="mesh", process=False)
    src, _ = LV.decimate(src, LV.MAX_FACES)
    P = np.asarray(trimesh.sample.sample_surface(src, NS, seed=0)[0])
    print(f"\n{name}: 生成件原始包围盒 {np.round(src.extents / src.extents.max(), 3)}")
    # 整件配准：参照 = 各 msh 合并
    W = np.asarray(trimesh.sample.sample_surface(whole, NS, seed=1)[0]); tW = cKDTree(W)
    wext = whole.extents; wctr = whole.bounds.mean(0)
    diag = float(np.linalg.norm(wext))
    best = []
    for tag, R0 in up_rotations():
        for k in range(72):
            R = yaw(np.radians(5 * k)) @ R0
            Q = place(P, R, wext, wctr)
            best.append((chamfer(Q, tW, W, cKDTree(Q)) / diag, tag, 5 * k, R))
    best.sort(key=lambda t: t[0])
    b = best[0]
    # 各上轴的最优分（看「朝上」是否分得开）
    per_up = {}
    for s_, tag, y, _ in best:
        per_up.setdefault(tag, (s_, y))
    print("  各上轴最优 Chamfer/diag: " + "  ".join(f"{t}:{v[0]:.4f}@{v[1]}°" for t, v in per_up.items()))
    # 偏航曲线的平坦度（同上轴下最优与最差之比）
    ys = [s_ for s_, tag, y, _ in best if tag == b[1]]
    print(f"  最优: 上轴 {b[1]}  偏航 {b[2]}°  得分 {b[0]:.4f}   同上轴偏航范围 {min(ys):.4f}–{max(ys):.4f}")
    for rel, om in origs.items():
        ext = om.extents; ctr = om.bounds.mean(0); d = float(np.linalg.norm(ext))
        O = np.asarray(trimesh.sample.sample_surface(om, NS, seed=2)[0]); tO = cKDTree(O)
        _, perm, _ = LV.align_axes(src, ext)
        cur = chamfer(place(P, perm_matrix(perm), ext, ctr), tO, O, cKDTree(place(P, perm_matrix(perm), ext, ctr))) / d
        idn = chamfer(place(P, np.eye(3), ext, ctr), tO, O, cKDTree(place(P, np.eye(3), ext, ctr))) / d
        Qb = place(P, b[3], ext, ctr)
        reg = chamfer(Qb, tO, O, cKDTree(Qb)) / d
        # 旋转角差：当前置换 vs 配准最优
        Rd = perm_matrix(perm) @ b[3].T
        ang = float(np.degrees(np.arccos(np.clip((np.trace(Rd) - 1) / 2, -1, 1))))
        # 当前置换把哪根源轴送到 +z
        upsrc = perm_matrix(perm).T @ np.array([0, 0, 1.0])
        upc = ("+" if upsrc[np.argmax(abs(upsrc))] > 0 else "-") + "xyz"[int(np.argmax(abs(upsrc)))]
        print(f"  {os.path.basename(rel):28s} align_axes perm={list(perm)} 上轴 {upc}  "
              f"Chamfer: 现行 {cur:.4f} / 不置换 {idn:.4f} / 配准 {reg:.4f}   现行与配准差 {ang:.0f}°")
        rows.append(dict(obj=name, msh=os.path.basename(rel), perm=[int(x) for x in perm], cur_up=upc,
                         cham_cur=round(cur, 4), cham_id=round(idn, 4), cham_reg=round(reg, 4),
                         reg_up=b[1], reg_yaw=b[2], rot_diff_deg=round(ang, 1),
                         per_up={t: [round(v[0], 4), v[1]] for t, v in per_up.items()}))
json.dump(rows, open("/root/pose_reg.json", "w"), ensure_ascii=False, indent=1)
print("\n写出 /root/pose_reg.json")
