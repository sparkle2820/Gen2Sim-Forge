#!/usr/bin/env python3
"""Replay official LIBERO actions with GPU torque OSC and CPU success QA."""
from __future__ import annotations

import argparse
import hashlib
import os
import sys

import h5py
import numpy as np
import torch
import warp as wp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _modpath import setup as _modpath_setup; _modpath_setup()
from warp_libero_reward import make_libero_reward_fn
from mjwarp_libero_env import apply_solver_override
from warp_torque_osc import WarpTorqueOSC
from cpu_oracle import semantic_oracle
from warp_vec_env import (
    MJWARP_COMPATIBILITY_MODES,
    WarpVecEnv,
    libero_model_and_inits,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--task_id", type=int, default=0)
    parser.add_argument("--demo_ids", default="0,1,2,3,4")
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--worlds", type=int, default=4)
    parser.add_argument("--control_freq", type=float, default=20.0)
    parser.add_argument("--con", type=int, default=1024)
    parser.add_argument("--jac", type=int, default=1600)
    parser.add_argument("--matrix_damping", type=float, default=0.0)
    parser.add_argument("--model_seed", type=int, default=0)
    parser.add_argument("--cuda_graph", action="store_true")
    parser.add_argument("--coacd_output")
    parser.add_argument("--coacd_bodies", nargs="+")
    parser.add_argument("--coacd_asset")
    parser.add_argument("--coacd_translation", nargs=3, type=float,
                        default=(0.0, 0.0, 0.0))
    parser.add_argument("--min_world_success_rate", type=float, default=0.0)
    parser.add_argument("--require_all", action="store_true")
    parser.add_argument("--diagnose_failures", action="store_true")
    parser.add_argument(
        "--physics_solver",
        choices=("benchmark", "cg", "newton"),
        default="benchmark",
        help="one solver policy for the whole replay invocation",
    )
    parser.add_argument(
        "--mjwarp_compatibility",
        choices=MJWARP_COMPATIBILITY_MODES,
        default="strict",
    )
    parser.add_argument(
        "--skip_reward",
        action="store_true",
        help=(
            "disable the approximate GPU reward; expert actions are still "
            "replayed and every final state is judged by CPU LIBERO"
        ),
    )
    return parser.parse_args()


def make_cpu_checker(task, control_freq, model_seed):
    """Delegates to the shared CPU adapter (was one of three copies)."""
    # ⚠ Was missing `ignore_done=True` while production had it, so this
    # oracle terminated on `done` and production's did not. Preserved
    # rather than fixed -- which behaviour this test wants is a question
    # about the test, and changing it inside a refactor would be a
    # behaviour change wearing a cleanup's clothes.
    return semantic_oracle(task, control_freq=control_freq, seed=model_seed,
                           ignore_done=False)


def official_on_diagnostics(checker, spec):
    model = checker.sim.model
    data = checker.sim.data

    def body_id(logical_name):
        for candidate in (f"{logical_name}_main", logical_name):
            try:
                return model.body_name2id(candidate)
            except Exception:
                continue
        raise ValueError(f"CPU checker body not found for {logical_name!r}")

    body_a = body_id(spec["A"])
    body_b = body_id(spec["B"])
    pos_a = np.asarray(data.body_xpos[body_a]).copy()
    pos_b = np.asarray(data.body_xpos[body_b]).copy()
    contacts = 0
    for contact_id in range(data.ncon):
        contact = data.contact[contact_id]
        pair = {
            int(model.geom_bodyid[contact.geom1]),
            int(model.geom_bodyid[contact.geom2]),
        }
        if pair == {body_a, body_b}:
            contacts += 1
    return {
        "A": spec["A"],
        "B": spec["B"],
        "xy": float(np.linalg.norm(pos_a[:2] - pos_b[:2])),
        "z_A_minus_B": float(pos_a[2] - pos_b[2]),
        "contacts_A_B": contacts,
        "pos_A": pos_a.tolist(),
        "pos_B": pos_b.tolist(),
    }


def main():
    args = parse_args()
    demo_ids = [int(value) for value in args.demo_ids.split(",") if value.strip()]
    if not demo_ids:
        raise ValueError("--demo_ids must contain at least one id")
    if not 0.0 <= args.min_world_success_rate <= 1.0:
        raise ValueError("--min_world_success_rate must be in [0, 1]")
    if args.matrix_damping < 0:
        raise ValueError("--matrix_damping must be nonnegative")
    if args.model_seed < 0:
        raise ValueError("--model_seed must be nonnegative")
    if bool(args.coacd_output) != bool(args.coacd_bodies):
        raise ValueError("--coacd_output and --coacd_bodies must be provided together")
    wp.set_device(args.device)
    model, inits, task, xml = libero_model_and_inits(
        args.suite, args.task_id, model_seed=args.model_seed
    )
    source_model_xml_sha256 = hashlib.sha256(xml.encode()).hexdigest()
    source_body_pos = np.asarray(model.body_pos, dtype=np.float64).copy()
    source_body_quat = np.asarray(model.body_quat, dtype=np.float64).copy()
    collision_variant = "original"
    coacd_stats = None
    if args.coacd_output:
        from mjcf_coacd_candidate import apply_coacd_to_model_xml

        model, xml, coacd_stats = apply_coacd_to_model_xml(
            model,
            xml,
            args.coacd_output,
            args.coacd_bodies,
            asset_name=args.coacd_asset,
            part_translation=tuple(args.coacd_translation),
        )
        collision_variant = "coacd"
        print(f"CoACD runtime candidate: {coacd_stats}")
    original_solver, effective_solver = apply_solver_override(
        model, args.physics_solver
    )
    if args.dataset is None:
        from libero.libero import get_libero_path

        dataset = os.path.join(
            get_libero_path("datasets"), args.suite, f"{task.name}_demo.hdf5"
        )
    else:
        dataset = os.path.expanduser(args.dataset)
    if not os.path.isfile(dataset):
        raise FileNotFoundError(f"LIBERO demonstration not found: {dataset}")

    reward_fn = None
    if not args.skip_reward:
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
        use_cuda_graph=args.cuda_graph,
        seed=0,
        mjwarp_compatibility=args.mjwarp_compatibility,
    )
    print(f"MJWarp compatibility: {env.mjwarp_compatibility}")
    controller = WarpTorqueOSC(env, matrix_damping=args.matrix_damping)
    cpu_checker = make_cpu_checker(task, args.control_freq, args.model_seed)
    cpu_body_pos = np.asarray(cpu_checker.sim.model.body_pos, dtype=np.float64)
    cpu_body_quat = np.asarray(cpu_checker.sim.model.body_quat, dtype=np.float64)
    fixed_body_position_error = float(
        np.max(np.abs(source_body_pos - cpu_body_pos))
    )
    fixed_body_quaternion_error = float(
        np.max(np.abs(source_body_quat - cpu_body_quat))
    )
    fixed_body_atol = 1e-6
    if (
        fixed_body_position_error > fixed_body_atol
        or fixed_body_quaternion_error > fixed_body_atol
    ):
        raise RuntimeError(
            "seeded CPU checker and MJWarp source model differ: "
            f"body_pos={fixed_body_position_error:.3e} "
            f"body_quat={fixed_body_quaternion_error:.3e}"
        )
    summaries = []
    graph_captured = False
    try:
        with h5py.File(dataset, "r") as handle:
            for demo_id in demo_ids:
                key = f"demo_{demo_id}"
                if key not in handle["data"]:
                    raise KeyError(f"{key} not found in {dataset}")
                demo = handle["data"][key]
                actions = np.asarray(demo["actions"][:], dtype=np.float32)
                states = np.asarray(demo["states"][:], dtype=np.float32)
                initial = states[0]
                qpos = np.broadcast_to(
                    initial[1 : 1 + model.nq], (args.worlds, model.nq)
                ).copy()
                qvel = np.broadcast_to(
                    initial[1 + model.nq : 1 + model.nq + model.nv],
                    (args.worlds, model.nv),
                ).copy()
                env.set_state(qpos, qvel)
                env._steps[:] = 0
                if reward_fn is not None:
                    reward_fn.reset(env)
                controller.reset()

                first = {
                    "grasped": None,
                    "lifted": None,
                    "transported": None,
                    "staged_success": None,
                }
                for step, action in enumerate(actions):
                    action_batch = torch.as_tensor(
                        np.broadcast_to(action, (args.worlds, 7)).copy(),
                        dtype=torch.float32,
                        device=controller.torch_device,
                    )
                    _, _, done, _ = env.step_with_split_controller(
                        action_batch, controller, return_obs=False
                    )
                    if reward_fn is not None:
                        components = reward_fn.last_components()
                        for name in ("grasped", "lifted", "transported"):
                            if first[name] is None and np.any(components[name] > 0):
                                first[name] = step
                        if first["staged_success"] is None and np.any(done):
                            first["staged_success"] = step
                    if not torch.isfinite(env.as_torch()["qpos"]).all():
                        raise AssertionError(f"demo {demo_id}: non-finite qpos at step {step}")
                    if not torch.isfinite(env.as_torch()["qvel"]).all():
                        raise AssertionError(f"demo {demo_id}: non-finite qvel at step {step}")

                final_qpos = env._d.qpos.numpy().copy()
                final_qvel = env._d.qvel.numpy().copy()
                world_successes = []
                failure_diagnostics = []
                for world_id in range(args.worlds):
                    flattened = np.concatenate(
                        ([0.0], final_qpos[world_id], final_qvel[world_id])
                    )
                    cpu_checker.set_init_state(flattened)
                    success = bool(cpu_checker.check_success())
                    world_successes.append(success)
                    if (
                        args.diagnose_failures
                        and not success
                        and reward_fn is not None
                        and reward_fn.specs
                        and reward_fn.specs[0].get("pred") == "on"
                    ):
                        failure_diagnostics.append(
                            (world_id, official_on_diagnostics(cpu_checker, reward_fn.specs[0]))
                        )
                official_success = all(world_successes)
                summaries.append((demo_id, official_success, world_successes, first))
                print(
                    f"demo={demo_id} steps={len(actions)} "
                    f"official_success_worlds={sum(world_successes)}/{args.worlds} "
                    f"milestones={first}"
                )
                if failure_diagnostics:
                    world_id, diagnostic = failure_diagnostics[0]
                    print(
                        f"demo={demo_id} first_failed_world={world_id} "
                        f"official_on={diagnostic}"
                    )
            graph_captured = (
                env._split_step1_graph is not None
                and env._split_step2_graph is not None
            )
    finally:
        cpu_checker.close()
        env.close()

    success_count = sum(success for _, success, _, _ in summaries)
    world_success_count = sum(
        sum(world_successes) for _, _, world_successes, _ in summaries
    )
    world_trial_count = args.worlds * len(summaries)
    print(f"task: {task.language}")
    print(
        f"controller=WarpTorqueOSC device={args.device} worlds={args.worlds} "
        f"substeps={substeps} collision_variant={collision_variant} "
        f"cuda_graph={args.cuda_graph} "
        f"graph_captured={graph_captured} matrix_damping={args.matrix_damping:g} "
        f"model_seed={args.model_seed} "
        f"source_model_xml_sha256={source_model_xml_sha256} "
        f"fixed_body_position_error={fixed_body_position_error:.3e} "
        f"fixed_body_quaternion_error={fixed_body_quaternion_error:.3e} "
        f"fixed_body_atol={fixed_body_atol:.1e} "
        f"physics_solver={args.physics_solver} "
        f"solver_original={original_solver} solver_effective={effective_solver} "
        f"mjwarp_compatibility={args.mjwarp_compatibility} "
        f"reward_adapter={'disabled' if reward_fn is None else 'staged'}"
    )
    print(f"CPU LIBERO _check_success: {success_count}/{len(summaries)}")
    print(
        f"CPU LIBERO _check_success worlds: "
        f"{world_success_count}/{world_trial_count}"
    )
    world_success_rate = world_success_count / world_trial_count
    if world_success_rate < args.min_world_success_rate:
        raise AssertionError(
            f"expert replay world success rate {world_success_rate:.3f} is below "
            f"{args.min_world_success_rate:.3f}"
        )
    if args.require_all and success_count != len(summaries):
        raise AssertionError(
            f"expert replay gate failed: {success_count}/{len(summaries)} official successes"
        )


if __name__ == "__main__":
    main()
