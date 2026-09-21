# -*- coding: utf-8 -*-
"""地面是 plane 还是 box，会不会改变落定行为？

butter 在孤立投放测试（plane 地面）里稳定（角速度 0.3 deg/s），
在 LIBERO 场景里却以约 40 deg/s 摇晃。同一块凸包、同一个物体，
差别必然来自场景。最直接的候选：LIBERO 的桌子是 box/mesh，不是 plane，
而 MuJoCo 对 plane-mesh 与 box-mesh 的接触处理不同。

本测试只换地面几何类型，其余全部不变。
"""
import os, sys, tempfile, shutil
import numpy as np, trimesh, mujoco
import xml.etree.ElementTree as ET
sys.path.insert(0, "/root")
from libero_swap import object_dir, BACKUP
from msh_io import read_msh
import settle_gate as SG

ASSETS = "/root/openvla-oft/LIBERO/libero/libero/assets"
DROP_H, TILT0 = 0.05, 3.0


def visual_mesh(name):
    d = os.path.join(BACKUP, os.path.relpath(object_dir(name), ASSETS))
    root = ET.parse(os.path.join(d, name + ".xml")).getroot()
    assets = {m.get("name"): m for m in root.iter("mesh")}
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


def drop(hulls, workdir, ground):
    m = ET.Element("mujoco")
    ET.SubElement(m, "compiler", {"meshdir": workdir, "inertiagrouprange": "0 0"})
    ET.SubElement(m, "option", {"timestep": "0.002"})
    a = ET.SubElement(m, "asset")
    for i, f in enumerate(hulls):
        ET.SubElement(a, "mesh", {"name": f"h{i}", "file": os.path.basename(f)})
    wb = ET.SubElement(m, "worldbody")
    if ground == "plane":
        ET.SubElement(wb, "geom", {"type": "plane", "size": "2 2 0.1",
                                   "pos": "0 0 0", "friction": "0.95 0.3 0.1"})
    else:
        # 厚板，顶面在 z=0，与 plane 等价的支撑面
        ET.SubElement(wb, "geom", {"type": "box", "size": "1 1 0.2",
                                   "pos": "0 0 -0.2", "friction": "0.95 0.3 0.1"})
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
    return SG.measure(model, data, lambda: mujoco.mj_step(model, data), max_steps=1500)


def main():
    import coacd
    os.environ["OMP_NUM_THREADS"] = "8"
    names = sys.argv[1:] or ["butter", "wine_bottle"]
    print(f"{'对象':14s} {'地面':>6s} {'块':>3s} {'线速度':>9s} {'角速度':>9s} "
          f"{'漂移mm':>8s} {'倾角':>7s} {'判':>6s}")
    for name in names:
        vis = visual_mesh(name); vis.merge_vertices(merge_tex=True, merge_norm=True)
        cm = coacd.Mesh(np.asarray(vis.vertices, float), np.asarray(vis.faces, np.int32))
        parts = coacd.run_coacd(cm, threshold=0.05, seed=0, real_metric=False,
                                merge=True, max_convex_hull=42, mcts_max_depth=5,
                                mcts_nodes=40, mcts_iterations=250, pca=True,
                                preprocess_resolution=50, resolution=2000)
        work = tempfile.mkdtemp(prefix="pvb_")
        files = []
        for i, (V, F) in enumerate(parts):
            p = os.path.join(work, f"h{i}.obj")
            trimesh.Trimesh(vertices=np.asarray(V), faces=np.asarray(F),
                            process=False).export(p)
            files.append(p)
        for ground in ("plane", "box"):
            r = drop(files, work, ground)
            print(f"{name:14s} {ground:>6s} {len(files):3d} {r.linear_mps:9.4f} "
                  f"{r.angular_dps:9.1f} {r.drift_mm:8.1f} {r.tilt_deg:7.1f} "
                  f"{'过' if r.settled_loose else '拒收':>6s}")
        shutil.rmtree(work, ignore_errors=True)
        print()


if __name__ == "__main__":
    main()
