# -*- coding: utf-8 -*-
"""thin_wall@0.01(cap 150) 救回了 4/4，那 18 件是否该一律用它？

先量代价。150 块凸包对物理的开销不是线性的：接触检测是对数量级的，
而 LIBERO 场景里同时有 7-9 个自由体。若开销不可接受，档位策略就不能简化，
必须保留「先 standard、拒了才分流」的阶梯。

量三项：
  分解耗时（生产侧一次性成本）
  凸包总数与总面数（模型体积）
  每步仿真耗时（评测侧的持续成本，这才是 M2 里乘以 4500 局的那个数）
"""
import os, sys, time, tempfile, shutil
import numpy as np, trimesh, mujoco
import xml.etree.ElementTree as ET
sys.path.insert(0, "/root")
from libero_swap import CATS
from gate_candidates import visual_mesh, drop
from route_with_settle import PROFILES

SAMPLE = ["butter", "milk", "moka_pot", "basket", "plate", "akita_black_bowl"]


def build_model(hulls, work):
    files = []
    for i, h in enumerate(hulls):
        p = os.path.join(work, f"h{i}.obj"); h.export(p); files.append(p)
    m = ET.Element("mujoco")
    ET.SubElement(m, "compiler", {"meshdir": work, "inertiagrouprange": "0 0"})
    ET.SubElement(m, "option", {"timestep": "0.002"})
    a = ET.SubElement(m, "asset")
    for i in range(len(files)):
        ET.SubElement(a, "mesh", {"name": f"h{i}", "file": f"h{i}.obj"})
    wb = ET.SubElement(m, "worldbody")
    ET.SubElement(wb, "geom", {"type": "box", "size": "1 1 0.2", "pos": "0 0 -0.2",
                               "friction": "0.95 0.3 0.1"})
    b = ET.SubElement(wb, "body", {"name": "obj", "pos": "0 0 0.02"})
    ET.SubElement(b, "freejoint")
    for i in range(len(files)):
        ET.SubElement(b, "geom", {"type": "mesh", "mesh": f"h{i}", "group": "0",
                                  "solimp": "0.998 0.998 0.001", "solref": "0.001 1",
                                  "friction": "0.95 0.3 0.1", "density": "100"})
    return mujoco.MjModel.from_xml_string(ET.tostring(m, encoding="unicode"))


def step_cost(model, n=2000):
    d = mujoco.MjData(model)
    for _ in range(200):          # 先落定，避免把自由落体阶段算进去
        mujoco.mj_step(model, d)
    t0 = time.time()
    for _ in range(n):
        mujoco.mj_step(model, d)
    return (time.time() - t0) / n * 1e6      # 微秒/步


def run(mesh, profile, rung):
    import coacd
    spec = PROFILES[profile]; th = spec["ladder"][rung]
    t0 = time.time()
    cm = coacd.Mesh(np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int32))
    parts = coacd.run_coacd(cm, threshold=th, seed=0, real_metric=spec["real_metric"],
                            merge=True, max_convex_hull=spec["max_convex_hull"],
                            mcts_max_depth=5, mcts_nodes=40, mcts_iterations=250,
                            pca=True, preprocess_resolution=50, resolution=2000)
    gen_s = time.time() - t0
    hulls = [trimesh.Trimesh(vertices=np.asarray(V), faces=np.asarray(F),
                             process=False) for V, F in parts]
    work = tempfile.mkdtemp(prefix="cost_")
    try:
        model = build_model(hulls, work)
        us = step_cost(model)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    faces = sum(len(h.faces) for h in hulls)
    return th, len(hulls), faces, gen_s, us


def main():
    os.environ["OMP_NUM_THREADS"] = "8"
    print(f"{'对象':18s} {'档位':>14s} {'阈值':>7s} {'块':>4s} {'总面':>7s} "
          f"{'分解 s':>8s} {'仿真 us/步':>11s}")
    print("-" * 78)
    for name in SAMPLE:
        vis = visual_mesh(name); vis.merge_vertices(merge_tex=True, merge_norm=True)
        base = None
        for prof, rung in (("standard", 0), ("thin_wall", 1)):
            th, n, f, g, us = run(vis, prof, rung)
            tag = ""
            if base is None:
                base = us
            else:
                tag = f"  ({us/base:.2f}x)"
            print(f"{name:18s} {prof:>14s} {th:7g} {n:4d} {f:7d} {g:8.1f} "
                  f"{us:11.1f}{tag}", flush=True)
        print()


if __name__ == "__main__":
    main()
