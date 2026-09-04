#!/usr/bin/env python3
"""Test LIBERO simulation stability: renders frames and runs physics steps."""

import numpy as np
import os

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

SUITE = "libero_spatial"
TASK_ID = 0

def main():
    print(f"Testing LIBERO: {SUITE} task {TASK_ID}")

    bench = benchmark.get_benchmark_dict()
    suite = bench[SUITE]()
    task = suite.get_task(TASK_ID)
    print(f"Task: {task.language}")
    print(f"BDDL: {task.bddl_file}")

    bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env_args = {"bddl_file_name": bddl_file, "camera_heights": 256, "camera_widths": 256}
    
    print("Creating environment...")
    env = OffScreenRenderEnv(**env_args)
    env.seed(0)

    print("Resetting...")
    obs = env.reset()
    
    print(f"Obs keys: {sorted(obs.keys())}")
    print(f"  agentview_image: {obs['agentview_image'].shape} {obs['agentview_image'].dtype}")
    print(f"  robot0_eef_pos: {obs['robot0_eef_pos']}")
    print(f"  robot0_gripper_qpos: {obs['robot0_gripper_qpos']}")

    # Save first frame
    from PIL import Image
    out_img = "./libero_sim_first.png"
    Image.fromarray(obs['agentview_image']).save(out_img)
    print(f"Saved: {out_img}")

    # 10 dummy steps (gripper open)
    print("Running 10 dummy steps...")
    for i in range(10):
        act = np.zeros(7)
        act[-1] = -1.0
        obs, rew, done, info = env.step(act)
    print(f"  pos={obs['robot0_eef_pos']}, done={done}")

    # 50 random steps
    print("Running 50 random physics steps...")
    for i in range(50):
        act = np.random.uniform(-0.05, 0.05, 7)
        act[-1] = np.random.choice([-1.0, 1.0])
        obs, rew, done, info = env.step(act)
    print(f"  pos={obs['robot0_eef_pos']}, done={done}")

    out_final = "./libero_sim_final.png"
    Image.fromarray(obs['agentview_image']).save(out_final)
    print(f"Saved: {out_final}")

    env.close()
    print("\nLIBERO simulation test PASSED!")

if __name__ == "__main__":
    main()
