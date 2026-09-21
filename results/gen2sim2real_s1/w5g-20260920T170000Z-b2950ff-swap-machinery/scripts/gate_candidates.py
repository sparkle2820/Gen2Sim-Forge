# -*- coding: utf-8 -*-
"""落定门禁的独立评估版：现场做凸分解，完全不碰在用资产。

前一版要求先把 CoACD 碰撞体写进 LIBERO 资产再评估，既慢又危险
（本轮已因「在 eval 运行中改资产」作废过一整轮）。候选评估不该修改线上文件。

测试台用 **box** 而非 plane：实测地面几何类型会把判定翻过来，
  butter       plane 0.3 deg/s(过)   -> box 59.9 deg/s(拒收)
  wine_bottle  plane 倾角 90 度(拒收) -> box 倾角 0 度(过)
LIBERO 的桌子是 box；butter 在 box 上的 59.9 deg/s 与它在真实场景里的
约 40 deg/s 同量级，说明 box 复现了场景行为，plane 没有。
"""
import json, os, shutil, sys, tempfile
import numpy as np, trimesh, mujoco
import xml.etree.ElementTree as ET
sys.path.insert(0, "/root")
from libero_swap import CATS, object_dir, BACKUP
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


def original_collision_meshes(name):
    """原碰撞图元，从备份的 MJCF 编译后读出来（box 转 8 顶点立方体）。"""
    xml = os.path.join(BACKUP, os.path.relpath(
        os.path.join(object_dir(name), name + ".xml"), ASSETS))
    m = mujoco.MjModel.from_xml_path(xml)
    out = []
    for g in range(m.ngeom):
        if m.geom_group[g] != 0:
            continue
        R = np.zeros(9); mujoco.mju_quat2Mat(R, m.geom_quat[g]); R = R.reshape(3, 3)
        T = np.eye(4); T[:3, :3] = R; T[:3, 3] = m.geom_pos[g]
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
            b = trimesh.creation.box(extents=2 * m.geom_size[g]); b.apply_transform(T)
            out.append(b)
        elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[g]
            v0, nv = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
            f0, nf = m.mesh_faceadr[mid], m.mesh_facenum[mid]
            t = trimesh.Trimesh(vertices=m.mesh_vert[v0:v0+nv].reshape(-1, 3),
                                faces=m.mesh_face[f0:f0+nf].reshape(-1, 3),
                                process=False)
            t.apply_transform(T); out.append(t)
    return out


def drop(meshes):
    work = tempfile.mkdtemp(prefix="gate_")
    try:
        files = []
        for i, h in enumerate(meshes):
            p = os.path.join(work, f"h{i}.obj"); h.export(p); files.append(p)
        m = ET.Element("mujoco")
        ET.SubElement(m, "compiler", {"meshdir": work, "inertiagrouprange": "0 0"})
        ET.SubElement(m, "option", {"timestep": "0.002"})
        a = ET.SubElement(m, "asset")
        for i in range(len(files)):
            ET.SubElement(a, "mesh", {"name": f"h{i}", "file": f"h{i}.obj"})
        wb = ET.SubElement(m, "worldbody")
        ET.SubElement(wb, "geom", {"type": "box", "size": "1 1 0.2",
                                   "pos": "0 0 -0.2", "friction": "0.95 0.3 0.1"})
        th = np.radians(TILT0)
        b = ET.SubElement(wb, "body", {"name": "obj", "pos": f"0 0 {DROP_H}",
                                       "quat": f"{np.cos(th/2)} {np.sin(th/2)} 0 0"})
        ET.SubElement(b, "freejoint")
        for i in range(len(files)):
            ET.SubElement(b, "geom", {"type": "mesh", "mesh": f"h{i}", "group": "0",
                                      "solimp": "0.998 0.998 0.001",
                                      "solref": "0.001 1",
                                      "friction": "0.95 0.3 0.1", "density": "100"})
        model = mujoco.MjModel.from_xml_string(ET.tostring(m, encoding="unicode"))
        data = mujoco.MjData(model)
        return SG.measure(model, data, lambda: mujoco.mj_step(model, data),
                          max_steps=1500)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main():
    import coacd
    os.environ["OMP_NUM_THREADS"] = "8"
    out = {}
    print(f"{'对象':20s} | {'原图元':>5s} {'角速度':>8s} {'漂移':>7s} {'倾角':>6s} {'判':>4s}"
          f" | {'新凸包':>5s} {'角速度':>8s} {'漂移':>7s} {'倾角':>6s} {'判':>6s}")
    print("-" * 104)
    for name in CATS:
        try:
            vis = visual_mesh(name)
            vis.merge_vertices(merge_tex=True, merge_norm=True)
            ro = drop(original_collision_meshes(name))
            cm = coacd.Mesh(np.asarray(vis.vertices, float),
                            np.asarray(vis.faces, np.int32))
            parts = coacd.run_coacd(cm, threshold=0.05, seed=0, real_metric=False,
                                    merge=True, max_convex_hull=42, mcts_max_depth=5,
                                    mcts_nodes=40, mcts_iterations=250, pca=True,
                                    preprocess_resolution=50, resolution=2000)
            hulls = [trimesh.Trimesh(vertices=np.asarray(V), faces=np.asarray(F),
                                     process=False) for V, F in parts]
            rn = drop(hulls)
        except Exception as e:
            print(f"{name:20s} 失败 {str(e)[:60]}"); continue
        no = len(original_collision_meshes(name))
        print(f"{name:20s} | {no:5d} {ro.angular_dps:8.1f} {ro.drift_mm:7.1f} "
              f"{ro.tilt_deg:6.1f} {'过' if ro.settled_loose else '拒':>4s}"
              f" | {len(hulls):5d} {rn.angular_dps:8.1f} {rn.drift_mm:7.1f} "
              f"{rn.tilt_deg:6.1f} {'过' if rn.settled_loose else '**拒**':>6s}", flush=True)
        out[name] = {"old": ro.as_dict(), "new": rn.as_dict(),
                     "old_parts": no, "new_hulls": len(hulls)}
    json.dump(out, open("/root/gate_candidates_box.json", "w"),
              indent=1, ensure_ascii=False)
    bo = sum(1 for v in out.values() if not v["old"]["settled_loose"])
    bn = sum(1 for v in out.values() if not v["new"]["settled_loose"])
    print(f"\nbox 测试台：原碰撞体拒收 {bo}/{len(out)}，工厂碰撞体拒收 {bn}/{len(out)}")


if __name__ == "__main__":
    main()
