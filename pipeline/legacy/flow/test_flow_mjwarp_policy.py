#!/usr/bin/env python3
"""End-to-end checkpoint -> MJWarp observation -> batched action smoke."""
from __future__ import annotations

import argparse
import os
import sys

import torch
import warp as wp

HERE = os.path.dirname(os.path.abspath(__file__))
# 走到名为 `pipeline` 的那一层再插入，不数 dirname 层数——这些文件在 2026-09-04
# 的拆分里从 pipeline/ 下一层挪到了两层，写死的两层 dirname 就落在了
# pipeline/legacy/ 上，_modpath 从此找不到。
_p = os.path.abspath(__file__)
while os.path.basename(_p) != "pipeline" and _p != "/":
    _p = os.path.dirname(_p)
sys.path.insert(0, _p)
from _modpath import setup as _modpath_setup; _modpath_setup()
from warp_flow_observation import WarpFlowObservation
from warp_torque_osc import WarpTorqueOSC
from warp_vec_env import WarpVecEnv, libero_model_and_inits


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--flow_root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--task_id", type=int, default=0)
    parser.add_argument("--worlds", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--inference_steps", type=int, default=16)
    parser.add_argument("--execute_actions", type=int, default=2)
    return parser.parse_args()


def main():
    args = parse_args()
    flow_root = os.path.abspath(os.path.expanduser(args.flow_root))
    examples = os.path.join(flow_root, "examples")
    if not os.path.isfile(os.path.join(examples, "mjwarp_flow_policy.py")):
        raise FileNotFoundError(f"invalid flow_root: {flow_root}")
    sys.path.insert(0, examples)
    from mjwarp_flow_policy import FlowQwenPolicy

    wp.set_device(args.device)
    torch_device = wp.device_to_torch(wp.get_device())
    policy = FlowQwenPolicy(
        args.checkpoint,
        device=torch_device,
        inference_steps=args.inference_steps,
    ).eval()
    model, inits, task, _ = libero_model_and_inits(args.suite, args.task_id)
    substeps = max(1, round((1.0 / 20.0) / model.opt.timestep))
    env = WarpVecEnv(
        model,
        args.worlds,
        init_states=inits,
        substeps=substeps,
        nconmax_per_world=1024,
        njmax_per_world=1600,
        use_cuda_graph=False,
        seed=0,
    )
    env.reset(randomize=False)
    observation = WarpFlowObservation(env, resolution=256)
    controller = WarpTorqueOSC(env)
    main_image, wrist_image = observation.images()
    proprio = observation.proprio()
    condition = policy.encode_observation(
        main_image, wrist_image, proprio, task.language
    )
    with torch.inference_mode():
        trajectory = policy.sample_trajectory(condition)
    expected = (args.worlds, 16, 7)
    if tuple(trajectory.shape) != expected:
        raise AssertionError(f"flow trajectory must be {expected}, got {trajectory.shape}")
    if not torch.isfinite(trajectory).all():
        raise AssertionError("flow trajectory contains non-finite actions")
    chunk = trajectory[:, :8].float()
    before = env.as_torch()["qpos"].clone()
    for index in range(min(args.execute_actions, chunk.shape[1])):
        env.step_with_split_controller(chunk[:, index], controller, return_obs=False)
    after = env.as_torch()["qpos"]
    state_change = float(torch.max(torch.abs(after - before)).item())
    if state_change <= 0 or not torch.isfinite(after).all():
        raise AssertionError("flow actions did not produce a finite MJWarp transition")
    trainable = sum(parameter.numel() for parameter in policy.trainable_flow_parameters())
    frozen = sum(
        parameter.numel()
        for module in (policy.vision_encoder, policy.text_encoder)
        for parameter in module.parameters()
        if not parameter.requires_grad
    )
    print(f"task: {task.language}")
    print(
        f"checkpoint={policy.checkpoint_path} source_epoch={policy.source_epoch}"
    )
    print(
        f"mjwarp_device={env._d.qpos.device} torch_device={trajectory.device} "
        f"worlds={args.worlds} substeps={substeps}"
    )
    print(
        f"condition_shape={tuple(condition.shape)} trajectory_shape={tuple(trajectory.shape)} "
        f"action_range=({trajectory.min().item():.4f},{trajectory.max().item():.4f})"
    )
    print(
        f"executed_actions={min(args.execute_actions, 8)} "
        f"mjwarp_qpos_max_change={state_change:.6f}"
    )
    print(f"trainable_flow_params={trainable} frozen_encoder_params={frozen}")
    print("cp100 -> MJWarp CUDA observation -> flow action -> mjw.step2 PASS")
    observation.close()
    env.close()


if __name__ == "__main__":
    main()
