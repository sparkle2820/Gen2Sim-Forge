#!/usr/bin/env python3
"""
Single-task transfer + live MuJoCo viewer + simulation stability verification.

Run from your terminal (NOT inside the Codex sandbox):
  source ~/miniconda3/bin/activate openvla-oft
  MUJOCO_GL=glfw python ~/openvla-oft/scripts/run_single_task_transfer.py --task_id 0

This opens the native MuJoCo GUI window (the one with the File/Option/Simulation
side panels) and replays the expert demo there in real time, while — in the SAME
pass — it also:
  - Saves off-screen frames to an MP4 video
  - Collects physics stability metrics
  - Writes a JSON report

Pass --no-window to skip the GUI (headless: just video + stats).

Note: LIBERO's OffScreenRenderEnv forces has_renderer=False, so robosuite's own
env.render() can never open a window. We instead attach the native mujoco.viewer
directly to the sim (see scripts/mujoco_live.py), which coexists cleanly with the
off-screen renderer used to capture observation frames.
"""
import os
import sys
import time
import json
import h5py
import numpy as np
import argparse

# ---- GL backend ----
# The native GUI needs a windowed backend (glfw). Set this BEFORE importing
# mujoco/robosuite. We force glfw (overriding e.g. a global MUJOCO_GL=egl) only when
# a live window is wanted AND a display exists; --no-window or headless keeps the
# existing backend so egl/osmesa recording still works.
DISPLAY = os.environ.get("DISPLAY", "")
if "--no-window" not in sys.argv and DISPLAY:
    os.environ["MUJOCO_GL"] = "glfw"
MUJOCO_GL = os.environ.get("MUJOCO_GL", "")

# Do these imports AFTER setting MUJOCO_GL
import robosuite
import libero
from libero.libero import benchmark
from libero.libero.envs import OffScreenRenderEnv
from libero.libero import get_libero_path

# Importing libero forces MUJOCO_GL=egl (off-screen). Re-assert the windowed
# backend for the live window (context is created lazily on first render).
if "--no-window" not in sys.argv and DISPLAY:
    os.environ["MUJOCO_GL"] = "glfw"
MUJOCO_GL = os.environ.get("MUJOCO_GL", "")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _modpath import setup as _modpath_setup; _modpath_setup()
from mujoco_live import LiveViewer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--task_id", type=int, default=0)
    parser.add_argument("--episode_id", type=int, default=0)
    parser.add_argument("--output_dir",
                        default=os.path.expanduser("~/桌面/libero_single_task"))
    parser.add_argument("--max_steps", type=int, default=500)
    parser.add_argument("--no-window", action="store_true",
                        help="Headless mode: no live viewer, just video")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Benchmark
    bench = benchmark.get_benchmark_dict()[args.suite]()
    task = bench.get_task(args.task_id)

    # OffScreenRenderEnv needs the FULL path to the .bddl file, not just its name.
    bddl_path = os.path.join(
        get_libero_path("bddl_files"), task.problem_folder, task.bddl_file
    )
    if not os.path.exists(bddl_path):
        print(f"\nERROR: BDDL file not found: {bddl_path}")
        sys.exit(1)

    print("=" * 55)
    print(f"  LIBERO Single-Task Transfer + Simulation Test")
    print("=" * 55)
    print(f"  Suite:      {args.suite}")
    print(f"  Task [{args.task_id}]:  {task.language}")
    print(f"  BDDL:       {task.bddl_file}")
    print(f"  GL backend: {MUJOCO_GL}")
    print(f"  Live window: {'YES' if not args.no_window else 'NO (headless)'}")
    print("=" * 55)

    # HDF5
    hdf5_path = os.path.join(
        get_libero_path("datasets"), task.problem_folder,
        f"{task.name}_demo.hdf5",
    )
    if not os.path.exists(hdf5_path):
        print(f"\nERROR: {hdf5_path} not found!")
        sys.exit(1)

    with h5py.File(hdf5_path, "r") as f:
        demos = list(f["data"].keys())
        demo = f["data"][demos[args.episode_id]]
        actions = demo["actions"][:]
    n_steps = min(len(actions), args.max_steps)
    print(f"\n  Demos available: {len(demos)}")
    print(f"  Replaying episode {args.episode_id}: {n_steps} steps")

    # ── Build the environment (single pass) ──
    # The off-screen renderer captures observation frames for the video/stats,
    # while the native MuJoCo GUI (mujoco.viewer) is attached to the very same
    # sim — so the live window and the recording come from one run.
    live = not args.no_window
    print(f"\n  ── Replaying (live GUI: {'YES' if live else 'NO — headless'}) ──")
    if live:
        print("  Close the MuJoCo window (or let the demo finish) to continue.\n")
    frames, stats = _run_pass(task, bddl_path, actions, n_steps,
                              capture_frames=True, live=live)

    # Save video
    if frames:
        video_path = os.path.join(args.output_dir, "expert_replay.mp4")
        try:
            import imageio
            imageio.mimsave(video_path, frames, fps=20)
            print(f"  Video saved: {video_path}")
        except Exception as e:
            print(f"  Video save failed: {e}")

    # Compute report
    _print_report(stats, task, args)

    # Save JSON report
    report_path = os.path.join(args.output_dir, "simulation_report.json")
    with open(report_path, "w") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(f"\n  Report saved: {report_path}")


def _run_pass(task, bddl_path, actions, n_steps, capture_frames=False, live=False):
    """Run one pass through the demo and return (frames, stats).

    Uses the off-screen renderer for observation frames + physics stats, and
    (when ``live``) attaches the native MuJoCo GUI to the same sim via LiveViewer.
    """
    env_args = {
        "bddl_file_name": bddl_path,
        "camera_heights": 256,
        "camera_widths": 256,
        "control_freq": 20,
    }
    env = OffScreenRenderEnv(**env_args)
    obs = env.reset()

    # Attach the native GUI AFTER reset (a hard reset rebuilds the MjModel/MjData).
    viewer = LiveViewer(env, control_freq=20, enabled=live)
    viewer.launch()

    frames = []
    step_times = []
    joint_velocities = []
    object_positions = []

    start_time = time.time()

    try:
        for i in range(n_steps):
            t0 = time.time()
            obs, reward, done, info = env.step(actions[i])
            dt = time.time() - t0
            step_times.append(dt)

            # Frame capture
            if capture_frames:
                frame = obs.get("agentview_image")
                if frame is not None:
                    frames.append(frame.copy())

            # Physics
            qvel = env.sim.data.qvel[:7]
            joint_velocities.append(np.linalg.norm(qvel))
            object_positions.append(env.sim.data.qpos[7:10].copy())

            # Refresh the native GUI; stop if the user closed the window.
            if not viewer.sync():
                print(f"    Live window closed at step {i}")
                break

            if i % 50 == 0:
                print(f"    Step {i:4d}/{n_steps}  dt={dt*1000:5.1f}ms")

            if done:
                print(f"    Task ended at step {i}")
                break
    finally:
        viewer.close()

    total_time = time.time() - start_time
    env.close()

    st_arr = np.array(step_times)
    jv_arr = np.array(joint_velocities)

    stats = {
        "suite": "libero_spatial",
        "task_name": task.name,
        "task_language": task.language,
        "steps_executed": len(st_arr),
        "total_time_s": round(total_time, 2),
        "avg_step_ms": round(st_arr.mean() * 1000, 2),
        "max_step_ms": round(st_arr.max() * 1000, 2),
        "sim_fps": round(1.0 / st_arr.mean(), 1) if st_arr.mean() > 0 else 0,
        "avg_joint_vel_norm": round(jv_arr.mean(), 4),
        "max_joint_vel_norm": round(jv_arr.max(), 4),
        "jerk_jv_variance": round(jv_arr.var(), 6),
    }

    if len(object_positions) > 1:
        op_arr = np.array(object_positions)
        disp = np.linalg.norm(np.diff(op_arr, axis=0), axis=1)
        stats["avg_obj_displacement"] = round(disp.mean(), 4)
        stats["max_obj_displacement"] = round(disp.max(), 4)

    warnings = []
    if jv_arr.max() > 10:
        warnings.append("HIGH joint velocities (>10)")
    if st_arr.max() > 0.1:
        warnings.append("SLOW frames (>100ms)")
    if stats.get("max_obj_displacement", 0) > 1.0:
        warnings.append("LARGE object displacement (>1m)")
    stats["warnings"] = warnings
    stats["physics_stable"] = len(warnings) == 0

    return frames, stats


def _print_report(stats, task, args):
    print(f"\n{'='*55}")
    print(f"  SIMULATION STABILITY REPORT")
    print(f"{'='*55}")
    print(f"  Suite:              {stats['suite']}")
    print(f"  Task:               {task.language}")
    print(f"  Episode:            {args.episode_id}")
    print(f"  Steps executed:     {stats['steps_executed']}")
    print(f"  Total time:         {stats['total_time_s']}s")
    print(f"  Avg step time:      {stats['avg_step_ms']}ms")
    print(f"  Max step time:      {stats['max_step_ms']}ms")
    print(f"  Sim FPS:            {stats['sim_fps']}")
    print(f"  Avg joint vel norm: {stats['avg_joint_vel_norm']}")
    print(f"  Max joint vel norm: {stats['max_joint_vel_norm']}")
    print(f"  Jerk (vel var):     {stats['jerk_jv_variance']}")
    if "avg_obj_displacement" in stats:
        print(f"  Avg obj displace:   {stats['avg_obj_displacement']}")
        print(f"  Max obj displace:   {stats['max_obj_displacement']}")
    print(f"  Warnings:           {stats['warnings'] or 'None'}")
    print(f"  Physics STABLE:     {'YES' if stats['physics_stable'] else 'NO -- check warnings'}")
    print(f"{'='*55}")


if __name__ == "__main__":
    main()
