import os
import gc
import csv
import json
import traceback
from pathlib import Path

import imageio.v2 as imageio

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv


def get_bddl_path(task):
    return os.path.join(
        get_libero_path("bddl_files"),
        task.problem_folder,
        task.bddl_file,
    )


def make_env(task, resolution=128):
    bddl_file = get_bddl_path(task)

    env_args = {
        "bddl_file_name": bddl_file,
        "camera_heights": resolution,
        "camera_widths": resolution,
    }

    env = OffScreenRenderEnv(**env_args)
    return env


def get_agentview_image(obs):
    """
    不同版本 LIBERO / robosuite 的 image key 可能略有差异。
    这里做兼容处理。
    """
    candidate_keys = [
        "agentview_image",
        "robot0_agentview_image",
        "frontview_image",
    ]

    for key in candidate_keys:
        if key in obs:
            return obs[key][::-1]

    image_keys = [k for k in obs.keys() if "image" in k]
    raise KeyError(f"No known image key found. Available image keys: {image_keys}")


def get_wrist_image_if_exists(obs):
    candidate_keys = [
        "robot0_eye_in_hand_image",
        "eye_in_hand_image",
        "wrist_image",
    ]

    for key in candidate_keys:
        if key in obs:
            return obs[key][::-1]

    return None


def dummy_action(env):
    """
    Create a no-op dummy action for LIBERO / robosuite environments.

    robosuite OffScreenRenderEnv does not expose env.action_dim,
    so we infer the action dimension from action_spec.
    """
    try:
        action_spec = env.action_spec
        if callable(action_spec):
            low, high = action_spec()
        else:
            low, high = action_spec

        action_dim = len(low)
    except Exception:
        # LIBERO Franka manipulation tasks usually use 7D actions:
        # 6D end-effector control + 1D gripper.
        action_dim = 7

    action = [0.0] * action_dim

    # Keep gripper open if the action has a gripper dimension.
    if action_dim >= 7:
        action[-1] = -1.0

    return action


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def main():
    suite_name = "libero_spatial"
    resolution = 128
    episode_id = 0
    num_steps = 80
    fps = 10

    root_dir = Path("digitization_runs") / suite_name
    video_dir = root_dir / "videos"
    image_dir = root_dir / "images"
    log_dir = root_dir / "logs"

    video_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[suite_name]()

    num_tasks = task_suite.n_tasks
    print(f"Suite: {suite_name}")
    print(f"Number of tasks: {num_tasks}")

    metadata_rows = []

    for task_id in range(num_tasks):
        env = None
        status = "success"
        error_message = ""

        task_key = f"{suite_name}_task{task_id:02d}_init{episode_id}"
        print(f"\n=== Running {task_key} ===")

        video_path = video_dir / f"{task_key}.mp4"
        first_frame_path = image_dir / f"{task_key}_first_frame.png"
        wrist_frame_path = image_dir / f"{task_key}_wrist_first_frame.png"
        log_path = log_dir / f"{task_key}.json"

        try:
            task = task_suite.get_task(task_id)
            task_description = task.language
            bddl_path = get_bddl_path(task)

            initial_states = task_suite.get_task_init_states(task_id)

            env = make_env(task, resolution=resolution)

            env.reset()
            obs = env.set_init_state(initial_states[episode_id])

            frames = []
            rewards = []
            dones = []

            first_img = get_agentview_image(obs)
            imageio.imwrite(first_frame_path, first_img)

            wrist_img = get_wrist_image_if_exists(obs)
            has_wrist_image = wrist_img is not None
            if has_wrist_image:
                imageio.imwrite(wrist_frame_path, wrist_img)

            for step in range(num_steps):
                obs, reward, done, info = env.step(dummy_action(env))

                img = get_agentview_image(obs)
                frames.append(img)

                rewards.append(float(reward))
                dones.append(bool(done))

                if done:
                    break

            imageio.mimsave(video_path, frames, fps=fps)

            log_data = {
                "suite": suite_name,
                "task_id": task_id,
                "episode_id": episode_id,
                "task_key": task_key,
                "task_description": task_description,
                "problem_folder": task.problem_folder,
                "bddl_file": task.bddl_file,
                "bddl_path": bddl_path,
                "resolution": resolution,
                "num_steps_requested": num_steps,
                "num_frames_saved": len(frames),
                "fps": fps,
                "action_dim": env.action_dim,
                "observation_keys": list(obs.keys()),
                "has_wrist_image": has_wrist_image,
                "rewards": rewards,
                "dones": dones,
                "video_path": str(video_path),
                "first_frame_path": str(first_frame_path),
                "wrist_frame_path": str(wrist_frame_path) if has_wrist_image else "",
                "status": status,
                "error_message": error_message,
            }

            save_json(log_path, log_data)

            metadata_rows.append({
                "suite": suite_name,
                "task_id": task_id,
                "episode_id": episode_id,
                "task_key": task_key,
                "language_instruction": task_description,
                "problem_folder": task.problem_folder,
                "bddl_file": task.bddl_file,
                "bddl_path": bddl_path,
                "resolution": resolution,
                "num_frames_saved": len(frames),
                "action_dim": env.action_dim,
                "has_wrist_image": has_wrist_image,
                "video_path": str(video_path),
                "first_frame_path": str(first_frame_path),
                "log_path": str(log_path),
                "status": status,
                "error_message": error_message,
            })

            print("Task description:", task_description)
            print("Saved video:", video_path)
            print("Saved first frame:", first_frame_path)
            print("Frames:", len(frames))
            print("Obs keys:", list(obs.keys()))

        except Exception as e:
            status = "failed"
            error_message = repr(e)
            traceback.print_exc()

            metadata_rows.append({
                "suite": suite_name,
                "task_id": task_id,
                "episode_id": episode_id,
                "task_key": task_key,
                "language_instruction": "",
                "problem_folder": "",
                "bddl_file": "",
                "bddl_path": "",
                "resolution": resolution,
                "num_frames_saved": 0,
                "action_dim": "",
                "has_wrist_image": "",
                "video_path": str(video_path),
                "first_frame_path": str(first_frame_path),
                "log_path": str(log_path),
                "status": status,
                "error_message": error_message,
            })

            save_json(log_path, {
                "suite": suite_name,
                "task_id": task_id,
                "episode_id": episode_id,
                "task_key": task_key,
                "status": status,
                "error_message": error_message,
                "traceback": traceback.format_exc(),
            })

        finally:
            if env is not None:
                try:
                    env.close()
                except Exception as close_error:
                    print("env.close() warning:", repr(close_error))
                del env
                gc.collect()

    csv_path = root_dir / "environment_digitization.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "suite",
            "task_id",
            "episode_id",
            "task_key",
            "language_instruction",
            "problem_folder",
            "bddl_file",
            "bddl_path",
            "resolution",
            "num_frames_saved",
            "action_dim",
            "has_wrist_image",
            "video_path",
            "first_frame_path",
            "log_path",
            "status",
            "error_message",
        ]

        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(metadata_rows)

    print("\n=== Done ===")
    print("Metadata CSV:", csv_path)
    print("Videos:", video_dir)
    print("Images:", image_dir)
    print("Logs:", log_dir)


if __name__ == "__main__":
    main()
