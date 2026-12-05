#!/usr/bin/env python3
"""Verify short-horizon split-step CUDA graph torque-OSC equivalence.

Long contact-rich GPU trajectories are not bitwise reproducible even between
two eager MJWarp allocations.  Keep this gate short enough to test graph
ordering before that ordinary solver variation is chaotically amplified; the
long-horizon semantic gate lives in ``test_warp_torque_osc_libero.py``.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
import warp as wp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _modpath import setup as _modpath_setup; _modpath_setup()
from warp_torque_osc import WarpTorqueOSC
from warp_vec_env import (
    MJWARP_COMPATIBILITY_MODES,
    WarpVecEnv,
    libero_model_and_inits,
)


def rollout(
    model, inits, actions, use_graph, device, matrix_damping, mjwarp_compatibility
):
    wp.set_device(device)
    env = WarpVecEnv(
        model,
        actions.shape[1],
        init_states=inits,
        substeps=25,
        nconmax_per_world=1024,
        njmax_per_world=1600,
        use_cuda_graph=use_graph,
        seed=0,
        mjwarp_compatibility=mjwarp_compatibility,
    )
    try:
        env.reset(randomize=False)
        controller = WarpTorqueOSC(env, matrix_damping=matrix_damping)
        controller.reset()
        for action in actions:
            env.step_with_split_controller(
                torch.as_tensor(
                    action, dtype=torch.float32, device=controller.torch_device
                ),
                controller,
                return_obs=False,
            )
        wp.synchronize()
        state = env.observe(to_host=True)
        captured = (
            env._split_step1_graph is not None
            and env._split_step2_graph is not None
        )
        return state, captured
    finally:
        env.close()
        wp.synchronize()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--task_id", type=int, default=0)
    parser.add_argument("--worlds", type=int, default=4)
    parser.add_argument("--control_steps", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--matrix_damping", type=float, default=0.0)
    parser.add_argument(
        "--mjwarp_compatibility",
        choices=MJWARP_COMPATIBILITY_MODES,
        default="strict",
    )
    parser.add_argument("--coacd_output")
    parser.add_argument("--coacd_bodies", nargs="+")
    parser.add_argument("--coacd_asset")
    parser.add_argument(
        "--coacd_translation", nargs=3, type=float, default=(0.0, 0.0, 0.0)
    )
    args = parser.parse_args()
    if args.control_steps < 2:
        raise ValueError("--control_steps must be at least 2 to capture the graph")
    if args.matrix_damping < 0:
        raise ValueError("--matrix_damping must be nonnegative")
    if bool(args.coacd_output) != bool(args.coacd_bodies):
        raise ValueError("--coacd_output and --coacd_bodies must be provided together")

    model, inits, task, xml = libero_model_and_inits(args.suite, args.task_id)
    if args.coacd_output:
        from mjcf_coacd_candidate import apply_coacd_to_model_xml

        model, xml, stats = apply_coacd_to_model_xml(
            model,
            xml,
            args.coacd_output,
            args.coacd_bodies,
            asset_name=args.coacd_asset,
            part_translation=tuple(args.coacd_translation),
        )
        print(f"CoACD runtime candidate: {stats}")
    rng = np.random.default_rng(0)
    actions = rng.uniform(
        -0.2, 0.2, size=(args.control_steps, args.worlds, 7)
    ).astype(np.float32)
    actions[..., 6] = np.where(
        np.arange(args.control_steps)[:, None] < args.control_steps // 2,
        -1.0,
        1.0,
    )

    eager, _ = rollout(
        model,
        inits,
        actions,
        False,
        args.device,
        args.matrix_damping,
        args.mjwarp_compatibility,
    )
    graphed, captured = rollout(
        model,
        inits,
        actions,
        True,
        args.device,
        args.matrix_damping,
        args.mjwarp_compatibility,
    )
    if not captured:
        raise AssertionError("split-step CUDA graphs were not captured")
    qpos_error = float(np.max(np.abs(eager["qpos"] - graphed["qpos"])))
    qvel_error = float(np.max(np.abs(eager["qvel"] - graphed["qvel"])))
    if qpos_error > 2e-5 or qvel_error > 2e-4:
        raise AssertionError(
            f"eager/graph trajectory mismatch qpos={qpos_error:.3e} "
            f"qvel={qvel_error:.3e}"
        )
    print(f"task: {task.language}")
    print(
        f"worlds={args.worlds} control_steps={args.control_steps} "
        f"matrix_damping={args.matrix_damping:g} "
        f"mjwarp_compatibility={args.mjwarp_compatibility} "
        f"qpos_max_error={qpos_error:.3e} qvel_max_error={qvel_error:.3e}"
    )
    print("split-step torque OSC CUDA graph equivalence PASS")


if __name__ == "__main__":
    main()
