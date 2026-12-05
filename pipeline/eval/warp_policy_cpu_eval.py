#!/usr/bin/env python3
"""Evaluate a Warp PPO checkpoint with original CPU MuJoCo and LIBERO success.

The policy was trained with a compiled MuJoCo model whose actuators were changed
to PD position servos. This harness applies the same actuator conversion to the
original (unsimplified) task model, steps it with native CPU MuJoCo, then syncs
the exact flattened state into LIBERO only to run its official `_check_success`.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _modpath import setup as _modpath_setup; _modpath_setup()
from warp_position_control import make_position_actuators
from warp_ppo import ActorCritic, ctrl_scale
from warp_vec_env import libero_model_and_inits


def make_success_env(task):
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    bddl = os.path.join(
        get_libero_path("bddl_files"), task.problem_folder, task.bddl_file
    )
    env = OffScreenRenderEnv(
        bddl_file_name=bddl,
        use_camera_obs=False,
        camera_heights=64,
        camera_widths=64,
    )
    env.seed(0)
    env.reset()
    return env


def flattened_state(data):
    return np.concatenate(([data.time], data.qpos, data.qvel))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--init_start", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    dev = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=dev, weights_only=False)
    if not isinstance(checkpoint, dict) or "model" not in checkpoint:
        raise ValueError("checkpoint must be a structured latest.pt/best.pt")
    cfg = checkpoint.get("args", {})
    suite = cfg.get("suite", "libero_spatial")
    task_id = int(cfg.get("task_id", 0))
    if not cfg.get("position_control", False):
        raise ValueError("CPU validation currently requires a position-control policy")

    model, init_states, task, _xml = libero_model_and_inits(suite, task_id)
    make_position_actuators(
        model, kp=float(cfg.get("kp", 100.0)), kv=float(cfg.get("kv", 10.0))
    )
    obs_dim, act_dim = model.nq + model.nv, model.nu
    policy = ActorCritic(
        obs_dim, act_dim, init_logstd=float(cfg.get("init_logstd", 0.0))
    ).to(dev)
    policy.load_state_dict(checkpoint["model"])
    policy.eval()

    mid, half = ctrl_scale(model)
    lo, hi = mid - half, mid + half
    joint_qpos_idx = np.asarray(
        [model.jnt_qposadr[int(model.actuator_trnid[a, 0])] for a in range(model.nu)],
        dtype=np.int64,
    )
    delta_scale = float(cfg.get("position_delta_scale", 0.0))
    control_freq = float(cfg.get("control_freq", 20.0))
    substeps = max(1, round((1.0 / control_freq) / model.opt.timestep))
    max_steps = int(cfg.get("max_episode_steps", 220))
    success_env = make_success_env(task)

    successes = 0
    episode_results = []
    started = time.perf_counter()
    try:
        for episode in range(args.episodes):
            init_id = (args.init_start + episode) % len(init_states)
            initial = init_states[init_id]
            data = mujoco.MjData(model)
            data.time = initial[0]
            data.qpos[:] = initial[1 : 1 + model.nq]
            data.qvel[:] = initial[1 + model.nq : 1 + model.nq + model.nv]
            mujoco.mj_forward(model, data)
            success_env.set_init_state(flattened_state(data))

            success = False
            steps = max_steps
            position_targets = data.qpos[joint_qpos_idx].copy()
            for step in range(max_steps):
                obs = np.concatenate((data.qpos, data.qvel)).astype(np.float32)
                obs_t = torch.from_numpy(obs).to(dev)[None]
                with torch.no_grad():
                    action = policy.actor_mean(obs_t)[0].cpu().numpy()
                bounded = np.clip(action, -1.0, 1.0)
                if delta_scale > 0:
                    if int(checkpoint.get("format_version", 1)) >= 4:
                        position_targets += bounded * half * delta_scale
                        position_targets = np.clip(position_targets, lo, hi)
                        ctrl = position_targets
                    else:
                        ctrl = data.qpos[joint_qpos_idx] + bounded * half * delta_scale
                        ctrl = np.clip(ctrl, lo, hi)
                else:
                    ctrl = bounded * half + mid
                data.ctrl[:] = ctrl
                for _ in range(substeps):
                    mujoco.mj_step(model, data)

                success_env.set_init_state(flattened_state(data))
                if success_env.check_success():
                    success = True
                    steps = step + 1
                    break

            successes += int(success)
            episode_results.append(
                {"episode": episode, "init_id": init_id, "success": success, "steps": steps}
            )
            print(
                f"episode {episode:3d} init {init_id:2d} "
                f"{'SUCCESS' if success else 'fail':7s} steps={steps}"
            )
    finally:
        success_env.close()

    result = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "checkpoint_iter": int(checkpoint["iter"]),
        "suite": suite,
        "task_id": task_id,
        "task": task.language,
        "episodes": args.episodes,
        "successes": successes,
        "success_rate": successes / args.episodes,
        "physics": "native CPU MuJoCo, original collision model",
        "success_check": "LIBERO _check_success",
        "position_control_semantics": (
            "persistent delta targets"
            if int(checkpoint.get("format_version", 1)) >= 4
            else "legacy recentered delta targets"
        ),
        "elapsed_seconds": time.perf_counter() - started,
        "episode_results": episode_results,
    }
    print(json.dumps({k: v for k, v in result.items() if k != "episode_results"}, indent=2))
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        tmp = output.with_suffix(output.suffix + ".tmp")
        tmp.write_text(json.dumps(result, indent=2) + "\n")
        os.replace(tmp, output)


if __name__ == "__main__":
    main()
