#!/usr/bin/env python3
"""Replay an official LIBERO 7D action demo through MJWarp's OSC adapter."""
from __future__ import annotations

import argparse
import os
import sys

import h5py
import mujoco
import numpy as np
import torch
import warp as wp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _modpath import setup as _modpath_setup; _modpath_setup()
from warp_libero_reward import make_libero_reward_fn
from warp_osc_adapter import WarpOSCAdapter
from warp_position_control import make_position_actuators
from warp_vec_env import WarpVecEnv, libero_model_and_inits


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--task_id", type=int, default=0)
    parser.add_argument("--demo_id", type=int, default=0)
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--worlds", type=int, default=8)
    parser.add_argument("--control_freq", type=float, default=20.0)
    parser.add_argument("--kp", type=float, default=100.0)
    parser.add_argument("--kv", type=float, default=20.0)
    parser.add_argument("--con", type=int, default=1024)
    parser.add_argument("--jac", type=int, default=1600)
    parser.add_argument("--damping", type=float, default=0.05)
    parser.add_argument("--max_joint_delta", type=float, default=0.2)
    parser.add_argument("--position_scale", type=float, default=0.05)
    parser.add_argument("--rotation_scale", type=float, default=0.5)
    parser.add_argument("--rotation_weight", type=float, default=1.0)
    parser.add_argument(
        "--controller_mode", choices=("one_step", "closed_loop"), default="closed_loop"
    )
    parser.add_argument("--require_success", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    wp.set_device(args.device)
    model, inits, task, _xml = libero_model_and_inits(args.suite, args.task_id)
    if args.dataset is None:
        from libero.libero import get_libero_path

        dataset = os.path.join(
            get_libero_path("datasets"), args.suite, f"{task.name}_demo.hdf5"
        )
    else:
        dataset = os.path.expanduser(args.dataset)
    if not os.path.isfile(dataset):
        raise FileNotFoundError(f"LIBERO demonstration not found: {dataset}")
    with h5py.File(dataset, "r") as handle:
        demo = handle["data"][f"demo_{args.demo_id}"]
        actions = np.asarray(demo["actions"][:], dtype=np.float32)
        states = np.asarray(demo["states"][:], dtype=np.float32)
        initial_state = states[0]
    if actions.ndim != 2 or actions.shape[1] != 7:
        raise ValueError(f"expected a (T, 7) LIBERO action demo, got {actions.shape}")

    make_position_actuators(model, kp=args.kp, kv=args.kv)
    reward_fn = make_libero_reward_fn(
        model,
        args.suite,
        args.task_id,
        reward_mode="staged",
        w_reach=1.0,
    )
    substeps = max(1, round((1.0 / args.control_freq) / model.opt.timestep))
    env = WarpVecEnv(
        model,
        args.worlds,
        init_states=inits,
        reward_fn=reward_fn,
        substeps=substeps,
        nconmax_per_world=args.con,
        njmax_per_world=args.jac,
        seed=0,
    )
    qpos = np.broadcast_to(
        initial_state[1:1 + model.nq], (args.worlds, model.nq)
    ).copy()
    qvel = np.broadcast_to(
        initial_state[1 + model.nq:1 + model.nq + model.nv],
        (args.worlds, model.nv),
    ).copy()
    env.set_state(qpos, qvel)
    reward_fn.reset(env)
    adapter = WarpOSCAdapter(
        env,
        position_scale=args.position_scale,
        rotation_scale=args.rotation_scale,
        rotation_weight=args.rotation_weight,
        damping=args.damping,
        max_joint_delta=args.max_joint_delta,
    )

    first_stage = {"grasped": None, "lifted": None, "transported": None, "success": None}
    peak_stage = {"grasped": 0.0, "lifted": 0.0, "transported": 0.0}
    peak_scores = {"reach_score": 0.0, "grasp_score": 0.0, "lift_score": 0.0}
    reference_data = mujoco.MjData(model)
    reference_positions = []
    for state in states:
        reference_data.qpos[:] = state[1:1 + model.nq]
        reference_data.qvel[:] = state[1 + model.nq:1 + model.nq + model.nv]
        mujoco.mj_forward(model, reference_data)
        reference_positions.append(
            (
                reference_data.site_xpos[adapter.eef_site_id]
                if adapter.eef_site_id is not None
                else reference_data.xpos[adapter.eef_body_id]
            ).copy()
        )
    reference_positions = np.asarray(reference_positions)
    warp_positions = (
        env._d.site_xpos if adapter.eef_site_id is not None else env._d.xpos
    )
    warp_point_id = (
        adapter.eef_site_id if adapter.eef_site_id is not None else adapter.eef_body_id
    )
    actual_initial = warp_positions.numpy()[:, warp_point_id].mean(axis=0)
    position_errors = []
    actual_positions = []
    min_reach_distance = float("inf")
    try:
        for step, action in enumerate(actions):
            action_batch = torch.as_tensor(
                np.broadcast_to(action, (args.worlds, 7)).copy(),
                dtype=torch.float32,
                device=adapter.torch_device,
            )
            if args.controller_mode == "closed_loop":
                _, reward, done, _ = env.step_with_controller(
                    action_batch, adapter, return_obs=False
                )
            else:
                targets = adapter(action_batch)
                if not torch.isfinite(targets).all():
                    raise AssertionError(f"non-finite adapter targets at demo step {step}")
                _, reward, done, _ = env.step(targets, return_obs=False)
            state = env.observe(to_host=True)
            if not np.isfinite(state["qpos"]).all() or not np.isfinite(state["qvel"]).all():
                raise AssertionError(f"non-finite MJWarp state at demo step {step}")
            components = reward_fn.last_components()
            actual_position = warp_positions.numpy()[:, warp_point_id].mean(axis=0)
            actual_positions.append(actual_position)
            reference_step = min(step + 1, len(reference_positions) - 1)
            position_errors.append(
                float(np.linalg.norm(actual_position - reference_positions[reference_step]))
            )
            min_reach_distance = min(
                min_reach_distance, float(np.min(components["reach_distance"]))
            )
            for name in peak_stage:
                fraction = float(np.mean(components[name]))
                peak_stage[name] = max(peak_stage[name], fraction)
                if fraction > 0 and first_stage[name] is None:
                    first_stage[name] = step
            for name in peak_scores:
                peak_scores[name] = max(
                    peak_scores[name], float(np.max(components[name]))
                )
            if np.any(done) and first_stage["success"] is None:
                first_stage["success"] = step
                break
    finally:
        env.close()

    print(f"task: {task.language}")
    print(
        f"demo={args.demo_id} steps={len(actions)} worlds={args.worlds} "
        f"substeps={substeps} mode={args.controller_mode} device={adapter.torch_device}"
    )
    print(
        f"eef_body={adapter.eef_body_id} eef_site={adapter.eef_site_id} "
        f"arm_joints={adapter.arm_joint_ids} gripper_joints={adapter.gripper_joint_ids}"
    )
    print(f"first stages: {first_stage}")
    print(f"peak world fractions: {peak_stage}")
    print(f"peak scores: {peak_scores}")
    actual_positions = np.asarray(actual_positions)
    count = min(len(actions), len(reference_positions) - 1, len(actual_positions))
    reference_deltas = reference_positions[1:count + 1] - reference_positions[:count]
    actual_path = np.concatenate((actual_initial[None], actual_positions[:count]), axis=0)
    actual_deltas = actual_path[1:] - actual_path[:-1]
    position_commands = actions[:count, :3]
    command_norm = np.linalg.norm(position_commands, axis=1)
    valid = command_norm > 1e-6
    reference_scale = float(
        np.sum(reference_deltas[valid] * position_commands[valid])
        / np.sum(position_commands[valid] ** 2)
    )
    actual_scale = float(
        np.sum(actual_deltas[valid] * position_commands[valid])
        / np.sum(position_commands[valid] ** 2)
    )
    reference_cosine = np.sum(reference_deltas[valid] * position_commands[valid], axis=1) / (
        np.linalg.norm(reference_deltas[valid], axis=1) * command_norm[valid] + 1e-12
    )
    actual_cosine = np.sum(actual_deltas[valid] * position_commands[valid], axis=1) / (
        np.linalg.norm(actual_deltas[valid], axis=1) * command_norm[valid] + 1e-12
    )
    print(
        "eef trajectory: "
        f"reference_travel={np.linalg.norm(reference_positions[-1] - reference_positions[0]):.4f}m "
        f"actual_travel={np.linalg.norm(actual_positions[-1] - actual_initial):.4f}m "
        f"mean_error={np.mean(position_errors):.4f}m "
        f"max_error={np.max(position_errors):.4f}m "
        f"min_reach={min_reach_distance:.4f}m"
    )
    print(
        "translation response: "
        f"reference_scale={reference_scale:.4f}m/unit "
        f"actual_scale={actual_scale:.4f}m/unit "
        f"reference_cos={np.mean(reference_cosine):.3f} "
        f"actual_cos={np.mean(actual_cosine):.3f}"
    )
    if args.require_success and first_stage["success"] is None:
        raise AssertionError("expert OSC actions did not reach staged success through adapter")
    print("PASS: expert 7D actions completed a finite MJWarp adapter rollout")


if __name__ == "__main__":
    main()
