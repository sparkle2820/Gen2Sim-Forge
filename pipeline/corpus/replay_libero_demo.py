#!/usr/bin/env python3
"""
Replay an expert demonstration from LIBERO HDF5 datasets in MuJoCo simulation.

This script loads the saved expert action trajectory from the HDF5 dataset,
sets the matching initial state, and replays the exact actions in the
MuJoCo environment — so the robot actually completes the task in simulation.

Usage:
    source ~/miniconda3/bin/activate openvla-oft
    cd ~/openvla-oft

    # Replay libero_spatial task 0, episode 0 (the black bowl task)
    python scripts/replay_libero_demo.py --task_suite libero_spatial --task_id 0

    # Replay a specific episode
    python scripts/replay_libero_demo.py --task_suite libero_spatial --task_id 0 --episode_id 3

    # Higher resolution, different FPS
    python scripts/replay_libero_demo.py --task_suite libero_object --task_id 2 --resolution 256 --fps 30

    # Pop up the native MuJoCo GUI window (File/Option/Simulation panels) while replaying.
    # Requires a display; a windowed GL backend is selected automatically.
    python scripts/replay_libero_demo.py --task_suite libero_spatial --task_id 0 --live

Output (per run):
    digitization_runs/replays/{suite}/
        videos/{task_key}.mp4
        images/{task_key}_first_frame.png
        logs/{task_key}.json
    digitization_runs/replays/{suite}/replay_log.csv  (appended)
"""
import argparse
import csv
import gc
import json
import os
import sys
import traceback
from pathlib import Path

# The native MuJoCo GUI needs a windowed GL backend. Decide this BEFORE importing
# mujoco/robosuite (the backend is locked in at import time). Only when --live is
# requested AND a display exists do we force glfw (overriding e.g. a global
# MUJOCO_GL=egl); otherwise we leave the backend alone so headless recording works.
if "--live" in sys.argv and os.environ.get("DISPLAY"):
    os.environ["MUJOCO_GL"] = "glfw"

import h5py
import imageio.v2 as imageio

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

# Importing libero forces MUJOCO_GL=egl (an off-screen backend). Re-assert the
# windowed backend for --live now — the actual GL context is created lazily on the
# first render, so overriding here (before env creation) still takes effect.
if "--live" in sys.argv and os.environ.get("DISPLAY"):
    os.environ["MUJOCO_GL"] = "glfw"

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _modpath import setup as _modpath_setup; _modpath_setup()
from mujoco_live import LiveViewer


# ── helpers ──────────────────────────────────────────────────────────────────

def get_bddl_path(task):
    return os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)


def find_demo_hdf5(task):
    """Locate the HDF5 file for a task using the BDDL filename convention."""
    suite_dir = os.path.join(get_libero_path("datasets"), task.problem_folder)
    bddl_stem = task.bddl_file.replace(".bddl", "")
    expected_name = f"{bddl_stem}_demo.hdf5"
    full_path = os.path.join(suite_dir, expected_name)

    if os.path.exists(full_path):
        return full_path

    # Fallback: search the directory
    hdf5_files = [f for f in os.listdir(suite_dir) if f.endswith(".hdf5")]
    longest_match = (0, None)
    for fname in hdf5_files:
        # strip the _demo.hdf5 suffix, compare with task name
        if fname.replace("_demo.hdf5", "") == task.name:
            return os.path.join(suite_dir, fname)
        common = os.path.commonprefix([bddl_stem, fname])
        if len(common) > longest_match[0]:
            longest_match = (len(common), os.path.join(suite_dir, fname))

    if longest_match[1]:
        print(f"[warn] Fuzzy-matched HDF5: {longest_match[1]}")
        return longest_match[1]

    raise FileNotFoundError(f"No HDF5 file found for task '{task.name}' in {suite_dir}")


def get_agentview_image(obs):
    for key in ("agentview_image", "robot0_agentview_image", "frontview_image"):
        if key in obs:
            return obs[key][::-1]
    raise KeyError(f"No known image key in obs; available: {list(obs.keys())}")


def get_wrist_image_if_exists(obs):
    for key in ("robot0_eye_in_hand_image", "eye_in_hand_image", "wrist_image"):
        if key in obs:
            return obs[key][::-1]
    return None


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def make_env(task, resolution=256):
    bddl_file = get_bddl_path(task)
    return OffScreenRenderEnv(
        bddl_file_name=bddl_file,
        camera_heights=resolution,
        camera_widths=resolution,
    )


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Replay a LIBERO expert demo in MuJoCo")
    parser.add_argument("--task_suite", default="libero_spatial", help="Task suite name")
    parser.add_argument("--task_id", type=int, default=0, help="Task index within the suite")
    parser.add_argument("--episode_id", type=int, default=0, help="Demo episode index (0-49)")
    parser.add_argument("--resolution", type=int, default=256, help="Camera resolution (px)")
    parser.add_argument("--fps", type=int, default=15, help="Output video FPS")
    parser.add_argument("--no_video", action="store_true", help="Skip video saving (just images+log)")
    parser.add_argument("--live", action="store_true",
                        help="Open the native MuJoCo GUI window (File/Option/Simulation panels) "
                             "and replay there in real time. Requires a display.")
    args = parser.parse_args()

    suite_name = args.task_suite
    task_id = args.task_id
    episode_id = args.episode_id
    resolution = args.resolution
    fps = args.fps

    # ── output directories ──
    root_dir = Path("digitization_runs") / "replays" / suite_name
    video_dir = root_dir / "videos"
    image_dir = root_dir / "images"
    log_dir = root_dir / "logs"
    video_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    # ── benchmark & task ──
    bm = benchmark.get_benchmark_dict()
    task_suite = bm[suite_name]()
    task = task_suite.get_task(task_id)
    task_key = f"{suite_name}_task{task_id:02d}_init{episode_id}"

    # ── locate HDF5 ──
    hdf5_path = find_demo_hdf5(task)
    h5 = h5py.File(hdf5_path, "r")
    demo_key = f"demo_{episode_id}"
    if demo_key not in h5["data"]:
        available = sorted(h5["data"].keys())
        print(f"Episode {episode_id} not found; available: {available[0]} to {available[-1]}")
        h5.close()
        return
    demo = h5["data"][demo_key]
    expert_actions = demo["actions"][:]   # (T, 7)

    print(f"Suite     : {suite_name}")
    print(f"Task      : {task_key}")
    print(f"Language  : {task.language}")
    print(f"BDDL      : {task.bddl_file}")
    print(f"HDF5      : {hdf5_path}")
    print(f"Demo      : {demo_key}  ({len(expert_actions)} actions)")
    print(f"Resolution: {resolution}")
    print(f"Output FPS: {fps}")
    print()

    video_path = video_dir / f"{task_key}.mp4"
    first_frame_path = image_dir / f"{task_key}_first_frame.png"
    wrist_frame_path = image_dir / f"{task_key}_wrist_first_frame.png"
    log_path = log_dir / f"{task_key}.json"

    status = "success"
    error_message = ""
    env = None

    try:
        # initial_states = task_suite.get_task_init_states(task_id)  # using HDF5 states instead
        env = make_env(task, resolution=resolution)

        env.reset()
        # Use HDF5 states[0] as init state for perfect alignment
        hdf5_init_state = demo["states"][0][:]
        obs = env.regenerate_obs_from_state(hdf5_init_state)

        first_img = get_agentview_image(obs)
        imageio.imwrite(first_frame_path, first_img)

        wrist_img = get_wrist_image_if_exists(obs)
        has_wrist = wrist_img is not None
        if has_wrist:
            imageio.imwrite(wrist_frame_path, wrist_img)

        frames = []
        rewards = []
        dones = []
        completed_step = -1

        print(f"Replaying expert demo ({len(expert_actions)} steps)...")
        print(f"First frame saved → {first_frame_path}")

        # Native MuJoCo GUI window (no-op unless --live and a display is present).
        # Launch AFTER env.reset()/regenerate_obs_from_state, since a hard reset
        # rebuilds the underlying MjModel/MjData.
        viewer = LiveViewer(env, control_freq=env.env.control_freq, enabled=args.live)
        viewer.launch()

        try:
            for step_idx, action in enumerate(expert_actions):
                obs, reward, done, info = env.step(action)

                img = get_agentview_image(obs)
                frames.append(img)
                rewards.append(float(reward))
                dones.append(bool(done))

                if step_idx % 20 == 0 or done:
                    print(f"  step {step_idx:3d}/{len(expert_actions)}  "
                          f"reward={reward:.4f}  done={done}")

                if done and completed_step < 0:
                    completed_step = step_idx

                # Refresh the GUI; stop early if the user closed the window.
                if not viewer.sync():
                    print("  [live-viewer] window closed by user — stopping replay.")
                    break
        finally:
            viewer.close()

        if not args.no_video:
            imageio.mimsave(video_path, frames, fps=fps)
            print(f"\nVideo saved → {video_path}   ({len(frames)} frames)")

        task_success = completed_step >= 0

        # ── JSON log ──
        log_data = {
            "suite": suite_name,
            "task_id": task_id,
            "episode_id": episode_id,
            "task_key": task_key,
            "task_description": task.language,
            "problem_folder": task.problem_folder,
            "bddl_file": task.bddl_file,
            "bddl_path": get_bddl_path(task),
            "hdf5_path": hdf5_path,
            "demo_key": demo_key,
            "resolution": resolution,
            "num_expert_actions": len(expert_actions),
            "num_frames_saved": len(frames),
            "fps": fps,
            "action_dim": env.action_dim,
            "observation_keys": list(obs.keys()),
            "has_wrist_image": has_wrist,
            "replay_completed_step": completed_step,
            "replay_success": task_success,
            "rewards": rewards,
            "dones": dones,
            "video_path": str(video_path),
            "first_frame_path": str(first_frame_path),
            "wrist_frame_path": str(wrist_frame_path) if has_wrist else "",
            "status": status,
            "error_message": error_message,
        }
        save_json(log_path, log_data)

        # ── CSV ──
        csv_path = root_dir / "replay_log.csv"
        write_header = not csv_path.exists()
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            fieldnames = [
                "suite", "task_id", "episode_id", "task_key",
                "language_instruction", "num_expert_actions",
                "num_frames_saved", "replay_completed_step",
                "replay_success", "resolution", "fps",
                "video_path", "first_frame_path", "log_path",
                "status", "error_message",
            ]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()
            writer.writerow({
                "suite": suite_name, "task_id": task_id, "episode_id": episode_id,
                "task_key": task_key, "language_instruction": task.language,
                "num_expert_actions": len(expert_actions),
                "num_frames_saved": len(frames),
                "replay_completed_step": completed_step,
                "replay_success": task_success,
                "resolution": resolution, "fps": fps,
                "video_path": str(video_path),
                "first_frame_path": str(first_frame_path),
                "log_path": str(log_path),
                "status": status, "error_message": error_message,
            })

        print(f"Log  saved → {log_path}")
        print(f"CSV  saved → {csv_path}")

        if task_success:
            print(f"\n✅ Task COMPLETED at step {completed_step}!")
        else:
            print(f"\n⚠️  Task NOT completed (ran all {len(expert_actions)} steps, no done=True)")

    except Exception as e:
        status = "failed"
        error_message = repr(e)
        traceback.print_exc()
        save_json(log_path, {
            "suite": suite_name, "task_id": task_id, "episode_id": episode_id,
            "task_key": task_key, "status": "failed",
            "error_message": error_message,
            "traceback": traceback.format_exc(),
        })
        print(f"\n❌ Failed: {e}")

    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
            del env
            gc.collect()
        h5.close()

    print("\n=== Done ===")


if __name__ == "__main__":
    main()
