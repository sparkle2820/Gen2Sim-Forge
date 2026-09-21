# -*- coding: utf-8 -*-
"""压平凸包底面能否消掉摇摆？

机制假设（已定位但未验证）：扫描网格的凸包底面并非严格平面，
MuJoCo 的 mesh 接触于是在几个接触点之间形成摇摆极限环——
butter 只有 1 块凸包却原地自转约 40 deg/s。

做法：把凸包最低处 tol 毫米内的顶点 z 拉到同一高度，重跑投放测试。
tol 扫几档，看摇摆是否随之消失，以及要压掉多少才够。
对照：不压平（tol=0）。

若成立，这应当成为工厂碰撞体的一道后处理；若不成立，机制假设要撤回。
"""
import os, sys
import numpy as np, trimesh, mujoco
import xml.etree.ElementTree as ET
sys.path.insert(0, "/root")
from libero_swap import object_dir, BACKUP
import settle_gate as SG

ASSETS = "/root/openvla-oft/LIBERO/libero/libero/assets"
DROP_H, TILT0 = 0.05, 3.0
TOLS_MM = [0.0, 0.2, 0.5, 1.0, 2.0]


def visual_mesh(name):
    d = os.path.join(BACKUP, os.path.relpath(object_dir(name), ASSETS))
    xml = os.path.join(d, name + ".xml")
    root = ET.parse(xml).getroot()
    assets = {m.get("name"): m for m in root.iter("mesh")}
    import glob
    from msh_io import read_msh
    pieces = []
    for g in root.iter("geom"):
        if g.get("type") == "mesh" and g.get("group") == "1":
            ma = assets.get(g.get("mesh"))
            if ma is None: continue
            p = os.path.join(d, ma.get("file"))
            if not os.path.exists(p): continue
            mm = read_msh(p)
            t = trimesh.Trimesh(vertices=np.array(mm["vert"], float),
                                faces=np.array(mm["face"], int), process=False)
            t.apply_scale([float(x) for x in ma.get("scale", "1 1 1").split()])
            pieces.append(t)
    return trimesh.util.concatenate(pieces) if len(pieces) > 1 else pieces[0]


def flatten_base(m, tol_m):
    """把最低处 tol 内的顶点拉到同一 z。tol=0 即不动。"""
    if tol_m <= 0:
        return m
    v = np.array(m.vertices, float)
    zmin = v[:, 2].min()
    sel = v[:, 2] <= zmin + tol_m
    if sel.sum() < 3:
        return m
    v[sel, 2] = zmin
    out = trimesh.Trimesh(vertices=v, faces=np.array(m.faces), process=False)
    return out


def drop(hulls, workdir):
    m = ET.Element("mujoco")
    ET.SubElement(m, "compiler", {"meshdir": workdir, "inertiagrouprange": "0 0"})
    ET.SubElement(m, "option", {"timestep": "0.002"})
    a = ET.SubElement(m, "asset")
    for i, f in enumerate(hulls):
        ET.SubElement(a, "mesh", {"name": f"h{i}", "file": os.path.basename(f)})
    wb = ET.SubElement(m, "worldbody")
    ET.SubElement(wb, "geom", {"type": "plane", "size": "2 2 0.1", "pos": "0 0 0",
                               "friction": "0.95 0.3 0.1"})
    th = np.radians(TILT0)
    b = ET.SubElement(wb, "body", {"name": "obj", "pos": f"0 0 {DROP_H}",
                                   "quat": f"{np.cos(th/2)} {np.sin(th/2)} 0 0"})
    ET.SubElement(b, "freejoint")
    for i in range(len(hulls)):
        ET.SubElement(b, "geom", {"type": "mesh", "mesh": f"h{i}", "group": "0",
                                  "solimp": "0.998 0.998 0.001", "solref": "0.001 1",
                                  "friction": "0.95 0.3 0.1", "density": "100"})
    model = mujoco.MjModel.from_xml_string(ET.tostring(m, encoding="unicode"))
    data = mujoco.MjData(model)
    return SG.measure(model, data, lambda: mujoco.mj_step(model, data),
                      max_steps=1500)


def main():
    import coacd, tempfile, shutil
    os.environ["OMP_NUM_THREADS"] = "8"
    names = sys.argv[1:] or ["butter", "wine_bottle", "moka_pot"]
    print(f"{'对象':14s} {'压平 mm':>8s} {'块':>3s} {'线速度':>9s} {'角速度':>9s} "
          f"{'漂移mm':>8s} {'倾角':>7s} {'判':>6s}")
    for name in names:
        vis = visual_mesh(name)
        vis.merge_vertices(merge_tex=True, merge_norm=True)
        cm = coacd.Mesh(np.asarray(vis.vertices, float), np.asarray(vis.faces, np.int32))
        parts = coacd.run_coacd(cm, threshold=0.05, seed=0, real_metric=False,
                                merge=True, max_convex_hull=42, mcts_max_depth=5,
                                mcts_nodes=40, mcts_iterations=250, pca=True,
                                preprocess_resolution=50, resolution=2000)
        base = [trimesh.Trimesh(vertices=np.asarray(V), faces=np.asarray(F),
                                process=False) for V, F in parts]
        # 只压最低的那一块——它才是支撑面
        zmins = [float(np.asarray(h.vertices)[:, 2].min()) for h in base]
        low = int(np.argmin(zmins))
        for tol_mm in TOLS_MM:
            work = tempfile.mkdtemp(prefix="flat_")
            files = []
            for i, h in enumerate(base):
                hh = flatten_base(h, tol_mm / 1000.0) if i == low else h
                p = os.path.join(work, f"h{i}.obj")
                hh.export(p); files.append(p)
            try:
                r = drop(files, work)
                v = "过" if r.settled_loose else "拒收"
                print(f"{name:14s} {tol_mm:8.1f} {len(files):3d} {r.linear_mps:9.4f} "
                      f"{r.angular_dps:9.1f} {r.drift_mm:8.1f} {r.tilt_deg:7.1f} {v:>6s}")
            except Exception as e:
                print(f"{name:14s} {tol_mm:8.1f} 失败 {str(e)[:50]}")
            shutil.rmtree(work, ignore_errors=True)
        print()


if __name__ == "__main__":
    main()
