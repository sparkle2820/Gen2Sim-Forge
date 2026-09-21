# -*- coding: utf-8 -*-
"""初始状态下的接触穿透：新旧碰撞体各一次。

假设：录制的 init state 是按旧碰撞体定的位姿；新碰撞体壁更厚、底板更低，
物体在 t=0 就与容器互穿，被求解器弹出——butter 在两个篮子场景里都以
0.67-0.72 m/s 运动，而它只有 1 块凸包，本身不该失稳。

口径借横向门禁 8（asset_gates.simulate_settle）：区分**冲击穿透**与**静止穿透**，
并且从 data.contact.dist 读，而不是从物体 z 猜。这里只看 t=0 的那一帧。
"""
import os, sys
import numpy as np
os.environ.setdefault("MUJOCO_GL", "osmesa")
import mujoco
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

SUITE = "libero_10"
TASKS = [0, 1]          # 两个 basket 场景
NSTATE = 3


def probe(tid, nstate=NSTATE):
    suite = benchmark.get_benchmark_dict()[SUITE]()
    task = suite.get_task(tid)
    states = suite.get_task_init_states(tid)[:nstate]
    env = OffScreenRenderEnv(bddl_file_name=os.path.join(
        get_libero_path("bddl_files"), task.problem_folder, task.bddl_file),
        camera_heights=128, camera_widths=128)
    env.reset()
    m = env.sim.model
    rows = []
    for si, s in enumerate(states):
        env.reset()
        env.set_init_state(s)
        d = env.sim.data
        worst = {}
        for c in range(int(d.ncon)):
            con = d.contact[c]
            pen = -float(con.dist)
            if pen <= 0:
                continue
            for gid in (con.geom1, con.geom2):
                bid = m.geom_bodyid[int(gid)]
                nm = mujoco.mj_id2name(m._model if hasattr(m, "_model") else m,
                                       mujoco.mjtObj.mjOBJ_BODY, int(bid)) or f"b{bid}"
                if pen > worst.get(nm, 0):
                    worst[nm] = pen
        top = sorted(worst.items(), key=lambda kv: -kv[1])[:4]
        rows.append((si, int(d.ncon), top))
    env.close()
    return task.init_states_file, rows


for tid in TASKS:
    name, rows = probe(tid)
    print(f"\n=== 任务 {tid}: {name}")
    for si, ncon, top in rows:
        txt = "  ".join(f"{k}={v*1000:.2f}mm" for k, v in top) or "无穿透"
        print(f"  init[{si}] 接触 {ncon:3d} 个   最深穿透: {txt}")
