# -*- coding: utf-8 -*-
"""D19：按当前资产重新落定 LIBERO 的初始状态。

为什么必须做：LIBERO 的 .pruned_init 是用**原始碰撞体**录下来的，而且这些状态
本身就把物体悬在半空（仓库 test_scene_settled_before_first_observation.py 实测
libero_10/0 在 reset 返回时有 4/8 个自由体仍在空中，最高下落 0.57 m）。
换碰撞体后，同一组 qpos 变成初始穿透，物体被弹开翻倒——C1b 的失败局第 0 帧
就是 tomato sauce 已经倒地。拿原资产的平衡态去套新资产，测到的是错配不是资产差异。

公平性：两臂都必须用同一套落定程序重跑，否则等于给其中一臂开小灶。

输出写到独立目录，再通过 ~/.libero/config.yaml 的 init_states 指过去，
不改 LIBERO 代码、不覆盖原始数据。
"""
import argparse, os, sys, time
import numpy as np, torch

os.environ.setdefault("MUJOCO_GL", "osmesa")
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv


def settle(env, state, max_steps=300, vel_eps=1e-3, quiet_needed=10):
    """置入状态后空动作步进，直到速度连续 quiet_needed 步低于阈值。"""
    env.set_init_state(state)
    sim = env.env.sim
    zero = np.zeros(env.env.action_dim)
    quiet = 0
    for i in range(max_steps):
        env.step(zero)
        v = float(np.abs(sim.data.qvel).max())
        if v < vel_eps:
            quiet += 1
            if quiet >= quiet_needed:
                return sim.get_state().flatten(), i + 1
        else:
            quiet = 0
    return sim.get_state().flatten(), max_steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="libero_10")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-states", type=int, default=0, help="0=全部")
    a = ap.parse_args()

    suite = benchmark.get_benchmark_dict()[a.suite]()
    src_root = get_libero_path("init_states")
    n_tasks = suite.n_tasks
    for tid in range(n_tasks):
        task = suite.get_task(tid)
        states = suite.get_task_init_states(tid)
        if a.max_states:
            states = states[: a.max_states]
        env = OffScreenRenderEnv(bddl_file_name=os.path.join(
            get_libero_path("bddl_files"), task.problem_folder, task.bddl_file),
            camera_heights=128, camera_widths=128)
        env.reset()
        out, steps = [], []
        t0 = time.time()
        for s in states:
            q, n = settle(env, s)
            out.append(q); steps.append(n)
        env.close()
        arr = torch.from_numpy(np.asarray(out, dtype=np.float64))
        d = os.path.join(a.out, task.problem_folder)
        os.makedirs(d, exist_ok=True)
        torch.save(arr, os.path.join(d, task.init_states_file))
        print(f"[{tid+1}/{n_tasks}] {task.init_states_file}  {len(out)} 个状态  "
              f"落定步数 中位{int(np.median(steps))} 最大{max(steps)}  "
              f"{time.time()-t0:.0f}s", flush=True)
    # 原样复制未处理套件的目录结构，避免 config 指过去后其他套件找不到文件
    print("完成。把 ~/.libero/config.yaml 的 init_states 指到", a.out)


if __name__ == "__main__":
    main()
