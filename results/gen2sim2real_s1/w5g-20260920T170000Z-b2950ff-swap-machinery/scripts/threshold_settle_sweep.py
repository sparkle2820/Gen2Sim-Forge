# -*- coding: utf-8 -*-
"""按「落定」而非「外扩量」挑 CoACD 阈值。

为什么换判据：外扩量被实测否定——LIBERO 原始手工碰撞体本身就有 0.2-14.4 mm 外扩，
据此挑阈值挑不出东西。真正的区分量是静置稳定性：原资产 10/10 场景在 12-35 步内静止，
CoACD（threshold=0.02 real_metric）资产 7/10 场景 300 步内从未静止。

做法：对每个对象 x 每个阈值，凸分解后单体投放到平面上，量
  静止步数（自由体速度连续 10 步 < 1e-3）与落定后倾角。
投放而非静置：场景里的初始状态本来就把物体悬在半空下落
（test_scene_settled_before_first_observation.py 实测最高下落 0.57 m），
静置测试过于宽松，会漏掉只在落地冲击下才失稳的对象。
"""
import glob, json, os, sys, time
import numpy as np, trimesh, mujoco
import xml.etree.ElementTree as ET
sys.path.insert(0, "/root")
from msh_io import read_msh
from libero_swap import CATS, object_dir, BACKUP

if os.environ.get("OMP_NUM_THREADS") != "1":
    sys.exit("必须 OMP_NUM_THREADS=1：CoACD 的不确定性来自 OpenMP 多线程")

ASSETS = "/root/openvla-oft/LIBERO/libero/libero/assets"
THRESHOLDS = [0.02, 0.01, 0.005, 0.0025]
DROP_H = 0.05          # 5 cm 投放高度
TILT_DEG = 3.0         # 初始倾斜，制造一点不对称，避免恰好平衡的假阳性


def visual_mesh(name):
    d = os.path.join(BACKUP, os.path.relpath(object_dir(name), ASSETS))
    xmls = sorted(glob.glob(os.path.join(d, "*.xml")))
    main = [x for x in xmls if os.path.basename(x) == name + ".xml"] or xmls[:1]
    root = ET.parse(main[0]).getroot()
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
            if g.get("pos"):
                t.apply_translation([float(x) for x in g.get("pos").split()])
            pieces.append(t)
    if not pieces: return None
    return trimesh.util.concatenate(pieces) if len(pieces) > 1 else pieces[0]


def drop_test(hull_files, workdir, mass_kg, max_steps=1500, vel_eps=1e-3, quiet=10):
    """单体投放：返回 (静止步数或 None, 落定倾角°)。"""
    m = ET.Element("mujoco")
    ET.SubElement(m, "compiler", {"meshdir": workdir, "inertiagrouprange": "0 0"})
    ET.SubElement(m, "option", {"timestep": "0.002"})
    a = ET.SubElement(m, "asset")
    for i, f in enumerate(hull_files):
        ET.SubElement(a, "mesh", {"name": f"h{i}", "file": os.path.basename(f)})
    wb = ET.SubElement(m, "worldbody")
    ET.SubElement(wb, "geom", {"type": "plane", "size": "2 2 0.1", "pos": "0 0 0",
                               "friction": "0.95 0.3 0.1"})
    th = np.radians(TILT_DEG)
    body = ET.SubElement(wb, "body", {"name": "obj", "pos": f"0 0 {DROP_H}",
                                      "quat": f"{np.cos(th/2)} {np.sin(th/2)} 0 0"})
    ET.SubElement(body, "freejoint")
    for i in range(len(hull_files)):
        ET.SubElement(body, "geom", {"type": "mesh", "mesh": f"h{i}", "group": "0",
                                     "solimp": "0.998 0.998 0.001", "solref": "0.001 1",
                                     "friction": "0.95 0.3 0.1", "density": "100"})
    model = mujoco.MjModel.from_xml_string(ET.tostring(m, encoding="unicode"))
    data = mujoco.MjData(model)
    q = 0
    rest = None
    for i in range(max_steps):
        mujoco.mj_step(model, data)
        if float(np.abs(data.qvel[:6]).max()) < vel_eps:
            q += 1
            if q >= quiet:
                rest = i + 1
                break
        else:
            q = 0
    R = np.zeros(9); mujoco.mju_quat2Mat(R, data.qpos[3:7]); R = R.reshape(3, 3)
    tilt = float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))
    return rest, tilt


def main():
    import coacd, tempfile, shutil
    res = {}
    print(f"{'对象':20s} {'阈值':>7s} {'块':>3s} {'静止步':>7s} {'倾角°':>7s} {'耗时':>6s}")
    for name in CATS:
        vis = visual_mesh(name)
        if vis is None: continue
        vis.merge_vertices(merge_tex=True, merge_norm=True)
        rows = []
        for th in THRESHOLDS:
            t0 = time.time()
            cm = coacd.Mesh(np.asarray(vis.vertices, float), np.asarray(vis.faces, np.int32))
            parts = coacd.run_coacd(cm, threshold=th, seed=0, real_metric=True, merge=False)
            work = tempfile.mkdtemp(prefix="sweep_")
            files = []
            for i, (V, F) in enumerate(parts):
                p = os.path.join(work, f"h{i}.obj")
                trimesh.Trimesh(vertices=np.asarray(V), faces=np.asarray(F),
                                process=False).export(p)
                files.append(p)
            try:
                rest, tilt = drop_test(files, work, 0.1)
            except Exception as e:
                rest, tilt = None, float("nan")
                print(f"   {name} th={th} 投放失败: {str(e)[:70]}")
            shutil.rmtree(work, ignore_errors=True)
            dt = time.time() - t0
            rows.append(dict(threshold=th, hulls=len(parts),
                             rest_steps=rest, tilt_deg=tilt, sec=round(dt, 1)))
            print(f"{name:20s} {th:7g} {len(parts):3d} "
                  f"{('未静止' if rest is None else str(rest)):>7s} {tilt:7.1f} {dt:6.1f}s",
                  flush=True)
        res[name] = rows
        json.dump(res, open("/root/threshold_settle_sweep.json", "w"), indent=1)
    print("写入 /root/threshold_settle_sweep.json")


if __name__ == "__main__":
    main()
