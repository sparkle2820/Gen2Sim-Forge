#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""净空 v2：只在**从顶部可达**的高度上测量。

v1 的漏洞：`alphabet_soup` 的视觉网格是密封空壳，壳内有 39.2 mm 空腔，
但从外面放不进任何东西；原件碰撞体用 21 个 box 填实，给 10.9 mm。
「内部有空间」不等于「东西放得进去」。

修法：先沿中心竖线自顶向下判可达——中心线从顶部到该高度全空才算可达；
净空只在可达高度上取。密封壳的顶面即实体 ⇒ 无可达高度 ⇒ 净空 0。
"""
import numpy as np

NZ, NA, NR = 24, 16, 60

def clearance(meshes, nz=NZ, na=NA, nr=NR):
    """返回 (可达净空半径 m, 可达高度占比)。"""
    if not meshes:
        return 0.0, 0.0
    lo = np.min([m.bounds[0] for m in meshes], axis=0)
    hi = np.max([m.bounds[1] for m in meshes], axis=0)
    c = (lo + hi) / 2.0
    R = float(max(hi[0]-lo[0], hi[1]-lo[1])) / 2.0
    zs = np.linspace(hi[2] - (hi[2]-lo[2])*0.02, lo[2] + (hi[2]-lo[2])*0.02, nz)  # 自顶向下
    ang = np.linspace(0, 2*np.pi, na, endpoint=False)
    rs = np.linspace(0, R, nr)

    # 1) 中心线可达性：自顶向下，遇到第一个实体即封死
    cpts = np.column_stack([np.full(nz, c[0]), np.full(nz, c[1]), zs])
    csolid = np.zeros(nz, bool)
    for m in meshes:
        try: csolid |= m.contains(cpts)
        except Exception: pass
    reach = np.ones(nz, bool)
    blocked = False
    for k in range(nz):
        if csolid[k]: blocked = True
        reach[k] = not blocked

    best = 0.0
    for k in range(nz):
        if not reach[k]: continue
        z = zs[k]
        pts = np.array([[c[0]+r*np.cos(a), c[1]+r*np.sin(a), z] for a in ang for r in rs])
        solid = np.zeros(len(pts), bool)
        for m in meshes:
            try: solid |= m.contains(pts)
            except Exception: pass
        solid = solid.reshape(na, nr)
        per = [rs[np.argmax(solid[j])] if solid[j].any() else rs[-1] for j in range(na)]
        best = max(best, float(min(per)))
    return best, float(reach.mean())
