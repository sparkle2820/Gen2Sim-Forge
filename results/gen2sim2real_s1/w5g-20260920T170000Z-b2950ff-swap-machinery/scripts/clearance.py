#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""内部净空：容器在每个高度上、从中心轴算起的水平可用半径。

为什么比体积更贴切：篮子任务是「把东西放进去」。凸包比手工薄壁盒胖，
体积膨胀 2.2× 的代价不在体积本身，而在**墙变厚、内部装不下物体**。
量法：在若干高度 z 上沿 16 个方位角向外步进，记录首次进入实体的半径。
"""
import os, sys, glob, json
import numpy as np
sys.path.insert(0, "/root")
src = open("/root/c11_gate.py").read().split("rows = []")[0]
ns = {}; exec(compile(src, "c11_gate", "exec"), ns)
collider_meshes = ns["collider_meshes"]
from libero_swap import object_dir, ASSETS, BACKUP

NZ, NA, NR = 24, 16, 60

def clearance(meshes):
    lo = np.min([m.bounds[0] for m in meshes], axis=0)
    hi = np.max([m.bounds[1] for m in meshes], axis=0)
    c = (lo + hi) / 2.0
    R = float(max(hi[0] - lo[0], hi[1] - lo[1])) / 2.0
    zs = np.linspace(lo[2] + (hi[2]-lo[2]) * 0.05, hi[2] - (hi[2]-lo[2]) * 0.05, NZ)
    ang = np.linspace(0, 2 * np.pi, NA, endpoint=False)
    rs = np.linspace(0, R, NR)
    prof = []
    for z in zs:
        # 该高度上所有方位角的首次命中半径，取最小值＝该层内切半径
        pts = np.array([[c[0] + r * np.cos(a), c[1] + r * np.sin(a), z]
                        for a in ang for r in rs])
        solid = np.zeros(len(pts), bool)
        for m in meshes:
            try: solid |= m.contains(pts)
            except Exception: pass
        solid = solid.reshape(NA, NR)
        per_ang = []
        for k in range(NA):
            idx = np.argmax(solid[k]) if solid[k].any() else NR - 1
            per_ang.append(rs[idx])
        prof.append(float(np.min(per_ang)))
    return np.array(zs), np.array(prof), float(hi[2] - lo[2])

out = []
for name in sys.argv[1:]:
    xs = sorted(glob.glob(os.path.join(object_dir(name), "*.xml")))
    if not xs: continue
    x = xs[0]; bx = os.path.join(BACKUP, os.path.relpath(x, ASSETS))
    zo, po, h = clearance(collider_meshes(bx))
    zc, pc, _ = clearance(collider_meshes(x))
    # 「最大可放入物体」近似＝各层内切半径的最大值（物体只需在某一层放得下即可落入）
    mo, mc = float(po.max()), float(pc.max())
    print(f"{name:22s} 原始最大内切半径 {mo*1000:6.1f} mm   C11 {mc*1000:6.1f} mm   "
          f"变化 {100*(mc-mo)/max(mo,1e-9):+6.1f}%")
    out.append(dict(obj=name, orig_mm=round(mo*1000, 1), c11_mm=round(mc*1000, 1),
                    orig_prof=[round(v*1000, 1) for v in po],
                    c11_prof=[round(v*1000, 1) for v in pc]))
json.dump(out, open("/root/c11_clearance.json", "w"), ensure_ascii=False, indent=1)
