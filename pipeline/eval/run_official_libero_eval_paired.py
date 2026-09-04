#!/usr/bin/env python3
"""Run the upstream LIBERO Flow evaluation loop with paired episode output.

This keeps the official CPU MuJoCo renderer, robosuite ``OSC_POSE`` controller,
STALE ``env.step`` observations, action-chunk execution, and success semantics.  The
only attribution-specific addition is deterministic per-episode Flow noise plus a
JSON record keyed by LIBERO initial-state index.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from _modpath import setup as _modpath_setup; _modpath_setup()

from flow_mjwarp_frozen_eval import (
    atomic_json_dump,
    cpu_observation_tensors,
    load_task_and_inits,
    paired_policy_latent,
    sha256_file,
    wilson_interval,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flow_root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--task_id", type=int, default=0)
    parser.add_argument("--num_episodes", type=int, default=50)
    parser.add_argument("--max_episode_steps", type=int, default=220)
    parser.add_argument("--settle_steps", type=int, default=10)
    parser.add_argument("--action_horizon", type=int, default=8)
    parser.add_argument("--inference_steps", type=int, default=16)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--control_freq", type=float, default=20.0)
    parser.add_argument("--flow_dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model_seed", type=int, default=0)
    parser.add_argument("--expected_checkpoint_sha256")
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.num_episodes < 1 or args.max_episode_steps < 1:
        raise ValueError("episode count and limit must be positive")
    if args.settle_steps < 0 or args.action_horizon < 1 or args.inference_steps < 1:
        raise ValueError("settle, action-horizon, and inference-step values are invalid")
    if args.resolution < 1:
        raise ValueError("--resolution must be positive")

    checkpoint = Path(args.checkpoint).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    checkpoint_sha256 = sha256_file(checkpoint)
    if (
        args.expected_checkpoint_sha256
        and checkpoint_sha256 != args.expected_checkpoint_sha256
    ):
        raise ValueError(
            "checkpoint SHA256 mismatch: "
            f"expected {args.expected_checkpoint_sha256}, got {checkpoint_sha256}"
        )

    flow_examples = Path(args.flow_root).expanduser().resolve() / "examples"
    if not (flow_examples / "mjwarp_flow_policy.py").is_file():
        raise FileNotFoundError(f"invalid --flow_root: {args.flow_root}")
    sys.path.insert(0, str(flow_examples))
    from mjwarp_flow_policy import FlowQwenPolicy

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch_device = torch.device(args.device)
    if torch_device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("official paired Flow evaluation requires CUDA inference")
    torch.cuda.set_device(torch_device)
    dtype = {"bfloat16": torch.bfloat16, "float32": torch.float32}[args.flow_dtype]
    policy = FlowQwenPolicy(
        checkpoint,
        device=torch_device,
        inference_steps=args.inference_steps,
        flow_dtype=dtype,
        # CPU observations below are already rotated 180 degrees exactly as in
        # the upstream evaluation loop, so no policy-side transform is required.
        image_transform="identity",
    )
    policy.eval()
    for parameter in policy.parameters():
        parameter.requires_grad_(False)
    if args.action_horizon != policy.action_horizon:
        raise ValueError(
            f"action horizon mismatch: requested {args.action_horizon}, "
            f"checkpoint uses {policy.action_horizon}"
        )

    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    task, inits = load_task_and_inits(args.suite, args.task_id)
    if args.num_episodes > len(inits):
        raise ValueError(
            f"requested {args.num_episodes} episodes but task has only {len(inits)} states"
        )
    bddl = os.path.join(
        get_libero_path("bddl_files"), task.problem_folder, task.bddl_file
    )
    env = OffScreenRenderEnv(
        bddl_file_name=bddl,
        controller="OSC_POSE",
        control_freq=args.control_freq,
        camera_heights=args.resolution,
        camera_widths=args.resolution,
    )
    env.seed(args.model_seed)

    init_state_indices = np.arange(args.num_episodes, dtype=np.int64)
    successes = np.zeros(args.num_episodes, dtype=bool)
    success_steps = np.full(args.num_episodes, -1, dtype=np.int64)
    episode_steps = np.zeros(args.num_episodes, dtype=np.int64)
    inference_chunks = 0
    dummy = np.zeros(7, dtype=np.float32)
    dummy[-1] = -1.0
    started = time.perf_counter()
    try:
        for episode_index, init_state_index in enumerate(init_state_indices):
            env.reset()
            observation = env.set_init_state(inits[init_state_index])
            done = False
            for _ in range(args.settle_steps):
                observation, _, done, _ = env.step(dummy)
                if done:
                    break

            chunk_index = 0
            while not done:
                main, wrist, proprio = cpu_observation_tensors(
                    [observation], torch_device
                )
                with torch.inference_mode():
                    condition = policy.encode_observation(
                        main, wrist, proprio, task.language
                    )
                    latent = paired_policy_latent(
                        policy,
                        seed=args.seed,
                        episode_indices=[episode_index],
                        init_state_indices=[init_state_index],
                        chunk_index=chunk_index,
                        torch_device=torch_device,
                    )
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        action_chunk = policy.action_chunk(condition, latent=latent)
                if not bool(torch.isfinite(action_chunk).all()):
                    raise RuntimeError(
                        f"non-finite policy action in episode {episode_index}, "
                        f"chunk {chunk_index}"
                    )
                inference_chunks += 1
                chunk_index += 1

                for action in action_chunk[0].float().cpu().numpy():
                    observation, _, done, _ = env.step(action)
                    episode_steps[episode_index] += 1
                    if done:
                        successes[episode_index] = True
                        success_steps[episode_index] = episode_steps[episode_index]
                        break
                    # This deliberately matches the upstream script's strict
                    # ``step_idx > max_steps`` timeout, including its final step.
                    if episode_steps[episode_index] > args.max_episode_steps:
                        done = True
                        break
            print(
                f"episode={episode_index + 1}/{args.num_episodes} "
                f"init={init_state_index} success={bool(successes[episode_index])} "
                f"steps={episode_steps[episode_index]}",
                flush=True,
            )
    finally:
        env.close()

    torch.cuda.synchronize(torch_device)
    elapsed = time.perf_counter() - started
    success_count = int(successes.sum())
    result = {
        "format_version": 1,
        "pipeline": "upstream_LIBERO_eval_loop+CPU_MuJoCo+robosuite_OSC_POSE",
        "official_loop_contract": {
            "physics_backend": "cpu",
            "controller": "robosuite_osc_pose",
            "observation_backend": "cpu_mujoco",
            "observation_phase": "stale",
            "timeout_condition": "step_index > max_episode_steps",
            "policy_noise_mode": "paired_episode",
        },
        "source_checkpoint": str(checkpoint),
        "source_checkpoint_sha256": checkpoint_sha256,
        "source_epoch": policy.source_epoch,
        "suite": args.suite,
        "task_id": args.task_id,
        "task_language": task.language,
        "seed": args.seed,
        "model_seed": args.model_seed,
        "init_state_indices": init_state_indices.tolist(),
        "episode_success": successes.tolist(),
        "official_success_by_world": successes.tolist(),
        "success_steps": success_steps.tolist(),
        "episode_steps": episode_steps.tolist(),
        "official_successes": success_count,
        "official_trials": args.num_episodes,
        "official_success_rate": success_count / args.num_episodes,
        "official_success_wilson95": wilson_interval(
            success_count, args.num_episodes
        ),
        "settle_steps": args.settle_steps,
        "max_episode_steps": args.max_episode_steps,
        "action_horizon": args.action_horizon,
        "inference_steps": args.inference_steps,
        "flow_integration_dtype": args.flow_dtype,
        "inference_chunks": inference_chunks,
        "rollout_seconds": elapsed,
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    atomic_json_dump(result, args.output)
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
