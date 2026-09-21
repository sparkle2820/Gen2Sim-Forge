# -*- coding: utf-8 -*-
"""新旧 basket 碰撞体的内腔对照——用同一把尺子。

背景：我把渲染图里的深绿内腔误读成顶盖，断言原碰撞体是实心封闭方块。
用户实跑中物体能进篮子，与该断言矛盾；XML 原文证明原碰撞体是 1 底板 + 4 侧壁的开口盒。
断言已收回。这里用竖线探针 + 水平截面，量清楚新碰撞体是否同样开口。
"""
import numpy as np, mujoco, sys
sys.path.insert(0, "/root")

NEW = "/root/openvla-oft/LIBERO/libero/libero/assets/stable_scanned_objects/basket/basket.xml"
OLD = "/root/libero_asset_backup/stable_scanned_objects/basket/basket.xml"


def occupancy(path, n=41):
    m = mujoco.MjModel.from_xml_path(path)
    d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    # 只取 group0
    gs = [g for g in range(m.ngeom) if m.geom_group[g] == 0]
    lo = np.full(3, np.inf); hi = np.full(3, -np.inf)
    for g in gs:
        r = float(m.geom_rbound[g])
        lo = np.minimum(lo, m.geom_pos[g] - r); hi = np.maximum(hi, m.geom_pos[g] + r)

    def inside(p):
        for g in gs:
            t = m.geom_type[g]
            R = np.zeros(9); mujoco.mju_quat2Mat(R, m.geom_quat[g]); R = R.reshape(3, 3)
            q = R.T @ (p - m.geom_pos[g])
            if t == mujoco.mjtGeom.mjGEOM_BOX:
                if np.all(np.abs(q) <= m.geom_size[g] + 1e-9):
                    return True
            elif t == mujoco.mjtGeom.mjGEOM_MESH:
                mid = m.geom_dataid[g]
                a, nv = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
                f0, nf = m.mesh_faceadr[mid], m.mesh_facenum[mid]
                V = m.mesh_vert[a:a+nv].reshape(-1, 3)
                F = m.mesh_face[f0:f0+nf].reshape(-1, 3)
                v0 = V[F[:, 0]]
                e1 = V[F[:, 1]] - v0; e2 = V[F[:, 2]] - v0
                nrm = np.cross(e1, e2)
                ln = np.linalg.norm(nrm, axis=1, keepdims=True); ln[ln == 0] = 1
                nrm = nrm / ln
                if np.all(((q - v0) * nrm).sum(1) <= 1e-9):
                    return True
        return False

    ctr = (lo + hi) / 2
    zs = np.linspace(lo[2], hi[2], n)
    col = np.array([inside(np.array([ctr[0], ctr[1], z])) for z in zs])
    # 水平截面：在篮子中段量"自由面积占比"
    zmid = lo[2] + (hi[2] - lo[2]) * 0.6
    xs = np.linspace(lo[0], hi[0], 25); ys = np.linspace(lo[1], hi[1], 25)
    free = sum(not inside(np.array([x, y, zmid])) for x in xs for y in ys)
    return m, gs, zs, col, free / (len(xs) * len(ys)), lo, hi


for tag, p in (("原碰撞体", OLD), ("新碰撞体", NEW)):
    m, gs, zs, col, free, lo, hi = occupancy(p)
    types = {}
    for g in gs:
        t = int(m.geom_type[g]); types[t] = types.get(t, 0) + 1
    tn = {6: "box", 7: "mesh"}
    print(f"{tag}: {len(gs)} 个碰撞 geom "
          f"({', '.join(f'{tn.get(k,k)}x{v}' for k,v in types.items())})")
    print(f"  中心竖线被占据比例 {col.mean()*100:5.1f}%   "
          f"中段水平截面自由面积 {free*100:5.1f}%")
    occ = "".join("#" if c else "." for c in col)
    print(f"  竖线剖面(低→高) {occ}")
