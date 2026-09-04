#!/usr/bin/env python3
"""
WARP backend replay: expert demo with live MuJoCo GUI (for collision inspection).

Run from terminal:
  source ~/miniconda3/bin/activate openvla-oft  
  export PYTHONPATH="$MJWARP_SRC:$PYTHONPATH"
  export CUDA_VISIBLE_DEVICES=0
  MUJOCO_GL=glfw python scripts/replay_warp_gui.py --task_id 0

Physics runs on GPU (mujoco_warp), rendering via native mujoco (synced each frame).
Close the MuJoCo window or let the demo finish.
"""
import os, sys, time, argparse, h5py, numpy as np

DISPLAY = os.environ.get("DISPLAY", "")
if "--no-window" not in sys.argv and DISPLAY:
    os.environ["MUJOCO_GL"] = "glfw"

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _modpath import setup as _modpath_setup; _modpath_setup()
from mujoco_live import LiveViewer

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--task_id", type=int, default=0)
    parser.add_argument("--episode_id", type=int, default=0)
    parser.add_argument("--max_steps", type=int, default=500)
    parser.add_argument("--no-window", action="store_true")
    parser.add_argument("--renderer", default="mujoco_warp",
                        choices=["mujoco", "mujoco_warp"],
                        help="Physics backend: mujoco (CPU) or mujoco_warp (GPU)")
    args = parser.parse_args()

    bench = benchmark.get_benchmark_dict()[args.suite]()
    task = bench.get_task(args.task_id)

    bddl_path = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    if not os.path.exists(bddl_path):
        print(f"BDDL not found: {bddl_path}")
        sys.exit(1)

    hdf5_path = os.path.join(get_libero_path("datasets"), task.problem_folder, f"{task.name}_demo.hdf5")
    if not os.path.exists(hdf5_path):
        print(f"HDF5 not found: {hdf5_path}")
        sys.exit(1)

    with h5py.File(hdf5_path, "r") as f:
        demos = list(f["data"].keys())
        demo = f["data"][demos[args.episode_id]]
        actions = demo["actions"][:]

    n_steps = min(len(actions), args.max_steps)

    print("=" * 55)
    print(f"  WARP Replay — Task {args.task_id}: {task.language}")
    print(f"  Backend:  {args.renderer}")
    print(f"  Steps:    {n_steps}")
    print(f"  Live GUI: {'YES' if not args.no_window else 'NO'}")
    print("=" * 55)

    if not args.no_window:
        print("  Close the MuJoCo window to stop early.\n")

    # Build env with chosen backend
    env_args = {
        "bddl_file_name": bddl_path,
        "camera_heights": 256,
        "camera_widths": 256,
        "control_freq": 20,
    }
    if args.renderer != "mujoco":
        env_args["renderer"] = args.renderer

    env = OffScreenRenderEnv(**env_args)
    obs = env.reset()

    # Native GUI attached to (warp-synced) MjModel/MjData
    viewer = LiveViewer(env, control_freq=20, enabled=not args.no_window)
    viewer.launch()

    try:
        for i in range(n_steps):
            obs, reward, done, info = env.step(actions[i])
            if done:
                print(f"  Task completed at step {i+1}/{n_steps}")
                break
            if not args.no_window and not viewer.sync():
                print("  Window closed by user — stopping.")
                break
    finally:
        env.close()

    print("\nDone.")


if __name__ == "__main__":
    main()
