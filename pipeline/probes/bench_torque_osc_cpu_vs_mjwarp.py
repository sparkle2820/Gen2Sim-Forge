#!/usr/bin/env python3
"""Compare serial LIBERO OSC control with batched GPU MJWarp torque OSC."""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch
import warp as wp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from _modpath import setup as _modpath_setup; _modpath_setup()
from warp_torque_osc import WarpTorqueOSC
from warp_vec_env import WarpVecEnv, libero_model_and_inits


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--task_id", type=int, default=0)
    parser.add_argument("--worlds", default="1,16,32,64")
    parser.add_argument("--control_steps", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--control_freq", type=float, default=20.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--con", type=int, default=1024)
    parser.add_argument("--jac", type=int, default=1600)
    parser.add_argument("--no_graph", action="store_true")
    return parser.parse_args()


def cpu_libero_rate(task, action, warmup, control_steps, control_freq):
    from libero.libero import get_libero_path
    from libero.libero.envs.env_wrapper import ControlEnv

    bddl = os.path.join(
        get_libero_path("bddl_files"), task.problem_folder, task.bddl_file
    )
    env = ControlEnv(
        bddl_file_name=bddl,
        controller="OSC_POSE",
        control_freq=control_freq,
        use_camera_obs=False,
        has_offscreen_renderer=False,
    )
    try:
        env.reset()
        for _ in range(warmup):
            env.step(action)
        started = time.perf_counter()
        for _ in range(control_steps):
            env.step(action)
        elapsed = time.perf_counter() - started
        return control_steps / elapsed, elapsed
    finally:
        env.close()


def main():
    args = parse_args()
    if args.control_steps < 1 or args.warmup < 0:
        raise ValueError("control_steps must be positive and warmup nonnegative")
    worlds = [int(value) for value in args.worlds.split(",") if value]
    if not worlds or min(worlds) < 1:
        raise ValueError("worlds must contain positive integers")

    wp.set_device(args.device)
    model, inits, task, _ = libero_model_and_inits(args.suite, args.task_id)
    substeps = max(1, round((1.0 / args.control_freq) / model.opt.timestep))
    action = np.zeros(7, dtype=np.float32)
    action[-1] = -1.0
    cpu_rate, cpu_elapsed = cpu_libero_rate(
        task, action, args.warmup, args.control_steps, args.control_freq
    )
    print(f"task={task.language}")
    print(
        f"contract=original_collision+OSC_POSE+{args.control_freq:g}Hz+"
        f"{substeps}_physics_substeps"
    )
    print(
        f"cpu_serial_libero_control_steps_per_second={cpu_rate:.3f} "
        f"elapsed={cpu_elapsed:.3f}"
    )
    print("worlds,seconds_per_batch,aggregate_control_steps_per_second,speedup_vs_cpu")

    for num_worlds in worlds:
        env = WarpVecEnv(
            model,
            num_worlds,
            init_states=inits,
            substeps=substeps,
            nconmax_per_world=args.con,
            njmax_per_world=args.jac,
            use_cuda_graph=not args.no_graph,
            seed=0,
        )
        controller = WarpTorqueOSC(env)
        try:
            env.reset(randomize=False)
            controller.reset()
            actions = torch.as_tensor(
                action, dtype=torch.float32, device=controller.torch_device
            ).expand(num_worlds, -1)
            for _ in range(args.warmup):
                env.step_with_split_controller(
                    actions, controller, return_obs=False
                )
            wp.synchronize()
            started = time.perf_counter()
            for _ in range(args.control_steps):
                env.step_with_split_controller(
                    actions, controller, return_obs=False
                )
            wp.synchronize()
            elapsed = time.perf_counter() - started
            aggregate_rate = num_worlds * args.control_steps / elapsed
            finite = all(
                torch.isfinite(value).all()
                for value in env.as_torch().values()
            )
            if not finite:
                raise AssertionError(f"non-finite state at {num_worlds} worlds")
            print(
                f"{num_worlds},{elapsed / args.control_steps:.6f},"
                f"{aggregate_rate:.3f},{aggregate_rate / cpu_rate:.3f}"
            )
        finally:
            env.close()
            wp.synchronize()


if __name__ == "__main__":
    main()
