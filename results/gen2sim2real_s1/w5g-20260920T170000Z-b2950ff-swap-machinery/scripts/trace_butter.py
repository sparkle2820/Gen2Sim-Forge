# -*- coding: utf-8 -*-
"""butter 到底在做什么。

它只有 1 块凸包（黄油近似凸体），不是 CAP_HIT，却是最严重的失稳者，
v=0.688 m/s 持续 15 s 仿真。凸包数、初始穿透、外扩量三个假设都已被实测否定。
这里直接记轨迹：掉下桌子？在篮子里弹？还是原地打转？
"""
import os, sys
import numpy as np
os.environ.setdefault("MUJOCO_GL", "osmesa")
import mujoco
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

TID = 1          # LIVING_ROOM_SCENE2 cream_cheese + butter in the basket
TARGET = "butter_1_main"

suite = benchmark.get_benchmark_dict()["libero_10"]()
task = suite.get_task(TID)
states = suite.get_task_init_states(TID)
env = OffScreenRenderEnv(bddl_file_name=os.path.join(
    get_libero_path("bddl_files"), task.problem_folder, task.bddl_file),
    camera_heights=128, camera_widths=128)
env.reset(); env.set_init_state(states[0])
m = env.sim.model
raw = m._model if hasattr(m, "_model") else m
bid = mujoco.mj_name2id(raw, mujoco.mjtObj.mjOBJ_BODY, TARGET)
print(f"body {TARGET} id={bid}")

zero = np.zeros(env.action_dim)
print(f"{'step':>5s} {'x':>8s} {'y':>8s} {'z':>8s} {'|v|':>8s} {'接触数':>6s} {'碰到谁'}")
for i in range(301):
    if i % 20 == 0 or i < 5:
        p = env.sim.data.xpos[bid]
        jadr = raw.body_dofadr[bid]
        v = float(np.abs(env.sim.data.qvel[jadr:jadr+6]).max())
        partners = set()
        d = env.sim.data
        for c in range(int(d.ncon)):
            con = d.contact[c]
            for g in (con.geom1, con.geom2):
                b = raw.geom_bodyid[int(g)]
                if b == bid:
                    other = raw.geom_bodyid[int(con.geom2 if g == con.geom1 else con.geom1)]
                    nm = mujoco.mj_id2name(raw, mujoco.mjtObj.mjOBJ_BODY, int(other))
                    if nm and nm != TARGET:
                        partners.add(nm)
        print(f"{i:5d} {p[0]:8.4f} {p[1]:8.4f} {p[2]:8.4f} {v:8.4f} "
              f"{len(partners):6d} {','.join(sorted(partners))[:60]}")
    env.step(zero)
env.close()
