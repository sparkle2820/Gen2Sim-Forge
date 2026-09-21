# -*- coding: utf-8 -*-
"""碰撞体最低点（支撑高度）改写前后的差。

仓库 coacd_pareto_sweep.py 里有 collision_support_z，说明前人专门关心过这个量。
若最低点变了，物体在场景里会悬空或初始穿透，落定姿态随之改变——
这比「外扩量」更能解释 basket / bowl 这类摆放类任务的崩塌
（原碰撞体外扩量本来就有 0.2-14.4 mm，可见外扩本身不是判据）。
"""
import glob, os, sys
import numpy as np, mujoco
sys.path.insert(0, "/root")
from libero_swap import CATS, object_dir, BACKUP

ASSETS = "/root/openvla-oft/LIBERO/libero/libero/assets"


def lowest_z(xml):
    m = mujoco.MjModel.from_xml_path(xml)
    zs = []
    for gid in range(m.ngeom):
        if m.geom_group[gid] != 0:
            continue
        t = m.geom_type[gid]
        pos = m.geom_pos[gid]
        if t == mujoco.mjtGeom.mjGEOM_BOX:
            R = np.zeros(9); mujoco.mju_quat2Mat(R, m.geom_quat[gid]); R = R.reshape(3, 3)
            s = m.geom_size[gid]
            corners = np.array([[sx, sy, sz] for sx in (-s[0], s[0])
                                for sy in (-s[1], s[1]) for sz in (-s[2], s[2])])
            zs.append((corners @ R.T + pos)[:, 2].min())
        elif t == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[gid]
            v0, nv = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
            V = m.mesh_vert[v0:v0+nv].reshape(-1, 3)
            R = np.zeros(9); mujoco.mju_quat2Mat(R, m.geom_quat[gid]); R = R.reshape(3, 3)
            zs.append((V @ R.T + pos)[:, 2].min())
    return min(zs) if zs else None


print(f"{'对象':22s} {'原最低z mm':>11s} {'新最低z mm':>11s} {'差 mm':>8s}")
worst = []
for name in CATS:
    d = object_dir(name)
    for xml in sorted(glob.glob(os.path.join(d, "*.xml"))):
        rel = os.path.relpath(xml, ASSETS)
        old = os.path.join(BACKUP, rel)
        try:
            a, b = lowest_z(old), lowest_z(xml)
        except Exception as e:
            continue
        if a is None or b is None: continue
        dz = (b - a) * 1000
        worst.append((abs(dz), name, dz))
        print(f"{name:22s} {a*1000:11.2f} {b*1000:11.2f} {dz:8.2f}")
worst.sort(reverse=True)
print("\n最大偏移:", ", ".join(f"{n} {d:+.1f}mm" for _, n, d in worst[:5]))
