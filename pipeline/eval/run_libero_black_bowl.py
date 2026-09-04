#!/usr/bin/env python3
"""
Run LIBERO-Spatial task 0: pick up the black bowl between the plate and the ramekin
and place it on the plate.

Opens the native MuJoCo GUI window (File/Option/Simulation panels) via
mujoco.viewer, and in the SAME pass saves video, images, and logs to
digitization_runs/libero_spatial/. Use --no-live for headless.
"""
import os
import sys
import gc
import json
import csv
import argparse
import traceback
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

# 原生 GUI 需要窗口化 GL 后端;import libero 会把它强设为 egl,故 import 后再设一次。
if "--no-live" not in sys.argv and os.environ.get("DISPLAY"):
    os.environ["MUJOCO_GL"] = "glfw"

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

if "--no-live" not in sys.argv and os.environ.get("DISPLAY"):
    os.environ["MUJOCO_GL"] = "glfw"

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _modpath import setup as _modpath_setup; _modpath_setup()
from mujoco_live import LiveViewer


def get_bddl_path(task):
    return os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)


def make_env(task, resolution=256):
    bddl_file = get_bddl_path(task)
    # Off-screen renderer captures obs/video; the native GUI is attached separately
    # via LiveViewer, so we don't need robosuite's (basic) on-screen renderer.
    return OffScreenRenderEnv(
        bddl_file_name=bddl_file,
        camera_heights=resolution,
        camera_widths=resolution,
    )


def get_agentview_image(obs):
    for key in ("agentview_image", "robot0_agentview_image", "frontview_image"):
        if key in obs:
            return obs[key][::-1]
    image_keys = [k for k in obs if "image" in k]
    raise KeyError(f"No known image key found. Available: {image_keys}")


def get_wrist_image_if_exists(obs):
    for key in ("robot0_eye_in_hand_image", "eye_in_hand_image", "wrist_image"):
        if key in obs:
            return obs[key][::-1]
    return None


def dummy_action(env):
    try:
        action_spec = env.action_spec
        if callable(action_spec):
            low, high = action_spec()
        else:
            low, high = action_spec
        action_dim = len(low)
    except Exception:
        action_dim = 7
    action = [0.0] * action_dim
    if action_dim >= 7:
        action[-1] = -1.0
    return action


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--live", action=argparse.BooleanOptionalAction, default=True,
                        help="弹出原生 MuJoCo GUI 窗口(默认开启;--no-live 走无窗口)")
    args = parser.parse_args()

    suite_name = "libero_spatial"
    task_id = 0
    episode_id = 0
    resolution = 256
    num_steps = 200
    fps = 15

    root_dir = Path("digitization_runs") / suite_name
    video_dir = root_dir / "videos"
    image_dir = root_dir / "images"
    log_dir = root_dir / "logs"
    video_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    bm = benchmark.get_benchmark_dict()
    task_suite = bm[suite_name]()
    task = task_suite.get_task(task_id)
    task_key = f"{suite_name}_task{task_id:02d}_init{episode_id}"
    bddl_path = get_bddl_path(task)

    print(f"Suite     : {suite_name}")
    print(f"Task      : {task_key}")
    print(f"Language  : {task.language}")
    print(f"BDDL      : {bddl_path}")
    print(f"Resolution: {resolution}")
    print(f"Steps     : {num_steps}")
    print()

    video_path = video_dir / f"{task_key}.mp4"
    first_frame_path = image_dir / f"{task_key}_first_frame.png"
    wrist_frame_path = image_dir / f"{task_key}_wrist_first_frame.png"
    log_path = log_dir / f"{task_key}.json"

    status = "success"
    error_message = ""
    env = None

    try:
        initial_states = task_suite.get_task_init_states(task_id)
        env = make_env(task, resolution=resolution)

        obs = env.reset()
        obs = env.set_init_state(initial_states[episode_id])

        first_img = get_agentview_image(obs)
        imageio.imwrite(first_frame_path, first_img)

        wrist_img = get_wrist_image_if_exists(obs)
        has_wrist = wrist_img is not None
        if has_wrist:
            imageio.imwrite(wrist_frame_path, wrist_img)

        frames = []
        rewards = []
        dones = []

        print("Running simulation ...  (look for the MuJoCo window!)")
        print(f"First frame saved -> {first_frame_path}")

        # 挂载原生 GUI(在 reset/set_init_state 之后,hard reset 会重建 sim)。
        viewer = LiveViewer(env, control_freq=env.env.control_freq, enabled=args.live)
        viewer.launch()

        try:
            for step in range(num_steps):
                action = dummy_action(env)
                obs, reward, done, info = env.step(action)

                img = get_agentview_image(obs)
                frames.append(img)

                rewards.append(float(reward))
                dones.append(bool(done))

                if not viewer.sync():
                    print("  -> live window closed by user")
                    break

                if step % 20 == 0:
                    print(f"  step {step:3d}/{num_steps}  reward={reward:.4f}  done={done}")

                if done:
                    print(f"  -> task completed at step {step}!")
                    break
        finally:
            viewer.close()

        imageio.mimsave(video_path, frames, fps=fps)
        print(f"\nVideo saved -> {video_path}   ({len(frames)} frames)")

        log_data = {
            "suite": suite_name,
            "task_id": task_id,
            "episode_id": episode_id,
            "task_key": task_key,
            "task_description": task.language,
            "problem_folder": task.problem_folder,
            "bddl_file": task.bddl_file,
            "bddl_path": bddl_path,
            "resolution": resolution,
            "num_steps_requested": num_steps,
            "num_frames_saved": len(frames),
            "fps": fps,
            "action_dim": env.action_dim,
            "observation_keys": list(obs.keys()),
            "has_wrist_image": has_wrist,
            "rewards": rewards,
            "dones": dones,
            "video_path": str(video_path),
            "first_frame_path": str(first_frame_path),
            "wrist_frame_path": str(wrist_frame_path) if has_wrist else "",
            "status": status,
            "error_message": error_message,
        }
        save_json(log_path, log_data)

        csv_path = root_dir / "environment_digitization.csv"
        write_header = not csv_path.exists()
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            fieldnames = [
                "suite", "task_id", "episode_id", "task_key",
                "language_instruction", "problem_folder", "bddl_file",
                "bddl_path", "resolution", "num_frames_saved", "action_dim",
                "has_wrist_image", "video_path", "first_frame_path",
                "log_path", "status", "error_message",
            ]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()
            writer.writerow({
                "suite": suite_name, "task_id": task_id, "episode_id": episode_id,
                "task_key": task_key, "language_instruction": task.language,
                "problem_folder": task.problem_folder, "bddl_file": task.bddl_file,
                "bddl_path": bddl_path, "resolution": resolution,
                "num_frames_saved": len(frames), "action_dim": log_data["action_dim"],
                "has_wrist_image": has_wrist, "video_path": str(video_path),
                "first_frame_path": str(first_frame_path),
                "log_path": str(log_path), "status": status, "error_message": error_message,
            })

        print(f"Log  saved -> {log_path}")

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
        print(f"\n[FAILED] {e}")

    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
            del env
            gc.collect()

    print("\n=== Done ===")


if __name__ == "__main__":
    main()
