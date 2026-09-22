#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""验证 C12 的基准假设：视觉网格自身的内腔能不能算准。
trimesh.contains 对非水密网格不可靠；若算不准，C12 的门禁就没有可用基准。
对照：原件碰撞体的净空（已知 basket 64.6、bowl 50.9、plate ?）。
"""
import os, sys, glob
import numpy as np, trimesh
sys.path.insert(0, "/root")
import libero_collision as LC
from libero_swap import object_dir, ASSETS, BACKUP
_src = open("/root/c11_gate.py").read().split("rows = []")[0]
_ns = {}; exec(compile(_src, "c11_gate", "exec"), _ns)
collider_meshes = _ns["collider_meshes"]

NZ, NA, NR = 20, 16, 50
def clearance_of(meshes):
    lo = np.min([m.bounds[0] for m in meshes], axis=0)
    hi = np.max([m.bounds[1] for m in meshes], axis=0)
    c = (lo + hi) / 2.0
    R = float(max(hi[0]-lo[0], hi[1]-lo[1])) / 2.0
    zs = np.linspace(lo[2]+(hi[2]-lo[2])*0.05, hi[2]-(hi[2]-lo[2])*0.05, NZ)
    ang = np.linspace(0, 2*np.pi, NA, endpoint=False); rs = np.linspace(0, R, NR)
    best = 0.0
    for z in zs:
        pts = np.array([[c[0]+r*np.cos(a), c[1]+r*np.sin(a), z] for a in ang for r in rs])
        solid = np.zeros(len(pts), bool)
        for m in meshes:
            try: solid |= m.contains(pts)
            except Exception: pass
        solid = solid.reshape(NA, NR)
        per = [rs[np.argmax(solid[k])] if solid[k].any() else rs[-1] for k in range(NA)]
        best = max(best, float(min(per)))
    return best

print(f"{'对象':22s} {'视觉水密':>8s} {'视觉净空':>9s} {'原件碰撞净空':>12s} {'差':>8s}")
print("-" * 68)
for name in ["basket", "akita_black_bowl", "plate", "white_yellow_mug",
             "red_coffee_mug", "chefmate_8_frypan", "butter", "alphabet_soup"]:
    x = sorted(glob.glob(os.path.join(object_dir(name), "*.xml")))[0]
    bx = os.path.join(BACKUP, os.path.relpath(x, ASSETS))
    vis = LC.visual_mesh_of(bx)
    if vis is None: print(f"{name:22s} 无视觉"); continue
    wt = "是" if vis.is_watertight else "否"
    cv = clearance_of([vis]) * 1000
    co = clearance_of(collider_meshes(bx)) * 1000
    print(f"{name:22s} {wt:>8s} {cv:8.1f} mm {co:11.1f} mm {cv-co:+7.1f}")
