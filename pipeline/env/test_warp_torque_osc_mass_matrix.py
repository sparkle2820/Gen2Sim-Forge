#!/usr/bin/env python3
"""Numerical gate for the sparse arm inertia gather used by WarpTorqueOSC."""
from __future__ import annotations

import argparse
import os
import sys

import torch
import warp as wp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _modpath import setup as _modpath_setup; _modpath_setup()
from warp_torque_osc import WarpTorqueOSC
from warp_vec_env import WarpVecEnv, libero_model_and_inits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--task_id", type=int, default=0)
    parser.add_argument("--worlds", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    wp.set_device(args.device)
    model, inits, task, _ = libero_model_and_inits(args.suite, args.task_id)
    env = WarpVecEnv(
        model,
        args.worlds,
        init_states=inits,
        substeps=1,
        nconmax_per_world=1024,
        njmax_per_world=1600,
        use_cuda_graph=False,
        seed=0,
    )
    try:
        env.reset(randomize=False)
        controller = WarpTorqueOSC(env)
        if not controller._arm_mass_gather_supported:
            raise AssertionError("sparse arm inertia gather is unavailable")
        import mujoco_warp as mjw

        mjw.step1(env._m, env._d)
        gathered = controller._arm_mass_matrix()
        reference = controller._arm_mass_matrix_mul_m()
        max_error = torch.max(torch.abs(gathered - reference)).item()
        symmetry_error = torch.max(
            torch.abs(gathered - gathered.transpose(1, 2))
        ).item()
        if max_error > 1e-6 or symmetry_error > 1e-6:
            raise AssertionError(
                f"arm inertia gather mismatch={max_error:.3e} "
                f"symmetry={symmetry_error:.3e}"
            )
        if not torch.isfinite(gathered).all():
            raise AssertionError("arm inertia gather produced non-finite values")
        print(f"task: {task.language}")
        print(
            f"worlds={args.worlds} arm_dofs={controller.arm_dof_ids} "
            f"mass_matrix_max_error={max_error:.3e} "
            f"symmetry_error={symmetry_error:.3e}"
        )
        print("MJWarp sparse arm inertia gather PASS")
    finally:
        env.close()


if __name__ == "__main__":
    main()
