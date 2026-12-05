#!/usr/bin/env python3
"""打开原生 MuJoCo GUI 窗口(带 File/Option/Simulation 面板)实时查看 LIBERO 专家数据集演示回放。

无需再手动修改 env_wrapper.py —— 本脚本通过 mujoco.viewer 直接挂到底层 sim 上,
robosuite 的 has_renderer 限制对它无效。需要有显示器($DISPLAY)。

用法:
    source ~/miniconda3/bin/activate openvla-oft
    python scripts/view_libero_demo.py --suite libero_spatial --task_id 0
    python scripts/view_libero_demo.py --task_id 0 --no-live   # 不弹窗(仅跑一遍)
"""

import argparse, os, sys
import h5py, numpy as np

# 原生 GUI 需要窗口化 GL 后端。必须在 import mujoco/robosuite 之前决定;
# 但 import libero 会把 MUJOCO_GL 强设为 egl,所以下面 import 之后还要再设一次。
if "--no-live" not in sys.argv and os.environ.get("DISPLAY"):
    os.environ["MUJOCO_GL"] = "glfw"

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

if "--no-live" not in sys.argv and os.environ.get("DISPLAY"):
    os.environ["MUJOCO_GL"] = "glfw"

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _modpath import setup as _modpath_setup; _modpath_setup()
from mujoco_live import LiveViewer


def main():
    parser = argparse.ArgumentParser(description="原生 MuJoCo GUI 窗口回放 LIBERO 演示")
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--task_id", type=int, default=0)
    parser.add_argument("--episode_id", type=int, default=0)
    parser.add_argument("--live", action=argparse.BooleanOptionalAction, default=True,
                        help="弹出原生 MuJoCo GUI 窗口(默认开启;--no-live 关闭)")
    args = parser.parse_args()

    bm = benchmark.get_benchmark_dict()
    task = bm[args.suite]().get_task(args.task_id)
    print(f"Task: {task.language}")

    suite_dir = os.path.join(get_libero_path("datasets"), task.problem_folder)
    bddl_stem = task.bddl_file.replace(".bddl", "")
    hdf5_path = os.path.join(suite_dir, f"{bddl_stem}_demo.hdf5")

    h5 = h5py.File(hdf5_path, "r")
    demo = h5[f"data/demo_{args.episode_id}"]
    actions = demo["actions"][:]
    init_state = demo["states"][0][:]
    print(f"Steps: {len(actions)}")

    bddl_file = os.path.join(get_libero_path("bddl_files"),
                              task.problem_folder, task.bddl_file)

    env = OffScreenRenderEnv(
        bddl_file_name=bddl_file,
        camera_heights=256,
        camera_widths=256,
    )
    env.reset()
    env.sim.set_state_from_flattened(init_state)
    env.sim.forward()

    print("\n开始回放，关闭 MuJoCo 窗口退出...\n")

    # 挂载原生 GUI(在 reset/set_state 之后,hard reset 会重建 MjModel/MjData)。
    viewer = LiveViewer(env, control_freq=env.env.control_freq, enabled=args.live)
    viewer.launch()
    try:
        for step, action in enumerate(actions):
            obs, reward, done, info = env.step(action)
            if not viewer.sync():
                print("\n窗口已关闭，退出回放。")
                break
            if step == 0 or step % 50 == 0 or done:
                print(f"step {step:3d}/{len(actions)}  reward={reward}")
            if done:
                print(f"\n✅ 任务在第 {step} 步完成！")
                break
    finally:
        viewer.close()

    print("\n回放完成。")
    env.close()
    h5.close()

if __name__ == "__main__":
    main()
