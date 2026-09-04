#!/usr/bin/env python3
"""Locate the first divergence between repeated MJWarp worlds.

Worlds assigned the same LIBERO initial state are given identical settle actions
and an identical Flow latent.  The report measures within-init differences after
reset, after every settle control step, in both rendered cameras, in policy
features, and in the first predicted action chunk.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch
import warp as wp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from _modpath import setup as _modpath_setup; _modpath_setup()
from flow_mjwarp_frozen_eval import (
    atomic_json_dump,
    load_task_and_inits,
    make_cpu_checker,
    sha256_file,
)
from warp_flow_observation import WarpFlowObservation
from warp_torque_osc import WarpTorqueOSC
from warp_vec_env import MJWARP_COMPATIBILITY_MODES, WarpVecEnv


THRESHOLDS = (0.0, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--flow_root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--task_id", type=int, default=0)
    parser.add_argument("--num_worlds", type=int, default=100)
    parser.add_argument(
        "--single_init_id",
        type=int,
        help="assign every world this one LIBERO init instead of cycling the bank",
    )
    parser.add_argument("--settle_steps", type=int, default=10)
    parser.add_argument(
        "--settle_mode",
        choices=("osc_native", "osc_shared_by_init", "raw_zero"),
        default="osc_native",
    )
    parser.add_argument("--control_freq", type=float, default=20.0)
    parser.add_argument("--inference_steps", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--con", type=int, default=1024)
    parser.add_argument("--jac", type=int, default=1600)
    parser.add_argument("--osc_matrix_damping", type=float, default=0.0)
    parser.add_argument("--cuda_graph", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model_seed", type=int, default=0)
    parser.add_argument(
        "--mjwarp_compatibility",
        choices=MJWARP_COMPATIBILITY_MODES,
        default="strict",
    )
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def _group_difference(tensor: torch.Tensor, init_ids: torch.Tensor) -> dict:
    value = tensor.detach().float()
    if value.shape[0] != init_ids.numel():
        raise ValueError(
            f"batch mismatch: tensor={tuple(value.shape)} init_ids={init_ids.numel()}"
        )
    if not torch.isfinite(value).all():
        raise RuntimeError("non-finite value in batch-consistency diagnostic")

    group_maxima = []
    group_sizes = []
    largest = None
    for init_id in torch.unique(init_ids, sorted=True):
        world_ids = torch.nonzero(init_ids == init_id, as_tuple=False).flatten()
        rows = value.index_select(0, world_ids)
        if rows.shape[0] < 2:
            continue
        differences = (rows - rows[:1]).abs()
        difference = differences.amax()
        group_maxima.append(difference)
        group_sizes.append(int(rows.shape[0]))
        flat_index = int(differences.argmax().item())
        location = np.unravel_index(flat_index, tuple(differences.shape))
        candidate = {
            "init_id": int(init_id.item()),
            "reference_world": int(world_ids[0].item()),
            "comparison_world": int(world_ids[location[0]].item()),
            "feature_index": [int(index) for index in location[1:]],
            "max_abs": float(difference.item()),
        }
        if largest is None or candidate["max_abs"] > largest["max_abs"]:
            largest = candidate
    if not group_maxima:
        raise ValueError("num_worlds must repeat at least one initial state")

    maxima = torch.stack(group_maxima).cpu()
    return {
        "repeated_groups": len(group_maxima),
        "group_sizes": group_sizes,
        "max_abs": float(maxima.max().item()),
        "mean_group_max_abs": float(maxima.mean().item()),
        "max_location": largest,
        "groups_above": {
            f"{threshold:g}": int((maxima > threshold).sum().item())
            for threshold in THRESHOLDS
        },
    }


def _same_world_difference(first: torch.Tensor, second: torch.Tensor) -> dict:
    """Compare two renders of exactly the same, unstepped world states."""
    lhs = first.detach().float()
    rhs = second.detach().float()
    if lhs.shape != rhs.shape:
        raise ValueError(f"repeat-render shape mismatch: {lhs.shape} != {rhs.shape}")
    if not torch.isfinite(lhs).all() or not torch.isfinite(rhs).all():
        raise RuntimeError("non-finite value in repeat-render diagnostic")
    difference = (lhs - rhs).abs()
    return {
        "shape": list(lhs.shape),
        "max_abs": float(difference.max().item()),
        "mean_abs": float(difference.mean().item()),
        "different_elements": int(torch.count_nonzero(difference).item()),
        "total_elements": int(difference.numel()),
    }


def _stage(env: WarpVecEnv, init_ids: torch.Tensor) -> dict:
    metrics = {
        "qpos": _group_difference(wp.to_torch(env._d.qpos), init_ids),
        "qvel": _group_difference(wp.to_torch(env._d.qvel), init_ids),
        "ctrl": _group_difference(wp.to_torch(env._d.ctrl), init_ids),
    }
    for output_name, field_name in (
        ("qacc", "qacc"),
        ("qfrc_bias", "qfrc_bias"),
        ("mass_matrix_sparse", "M"),
        ("body_position", "xpos"),
        ("body_orientation", "xquat"),
        ("site_position", "site_xpos"),
    ):
        field = getattr(env._d, field_name, None)
        if field is not None:
            metrics[output_name] = _group_difference(wp.to_torch(field), init_ids)
    return metrics


class _SharedByInitController:
    """Copy each init group's reference-world OSC output to its duplicates."""

    def __init__(self, controller: WarpTorqueOSC, source_world: torch.Tensor):
        self.controller = controller
        self.source_world = source_world

    def begin_action(self, actions) -> None:
        self.controller.begin_action(actions)

    def substep_controls(self) -> torch.Tensor:
        controls = self.controller.substep_controls()
        return controls.index_select(0, self.source_world)


def main() -> None:
    args = parse_args()
    if args.num_worlds < 2 or args.settle_steps < 0:
        raise ValueError("num_worlds must be at least 2 and settle_steps nonnegative")
    if args.control_freq <= 0 or args.inference_steps < 1:
        raise ValueError("control_freq and inference_steps must be positive")
    if args.osc_matrix_damping < 0:
        raise ValueError("osc_matrix_damping must be nonnegative")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    wp.set_device(args.device)
    torch_device = torch.device(wp.device_to_torch(wp.get_device()))
    if torch_device.type != "cuda":
        raise RuntimeError("this diagnostic requires a CUDA device")
    torch.cuda.set_device(torch_device)

    flow_root = Path(args.flow_root).expanduser().resolve()
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    flow_examples = flow_root / "examples"
    if not checkpoint.is_file() or not (flow_examples / "mjwarp_flow_policy.py").is_file():
        raise FileNotFoundError("invalid Flow root or checkpoint")
    sys.path.insert(0, str(flow_examples))
    from mjwarp_flow_policy import FlowQwenPolicy

    policy = FlowQwenPolicy(
        checkpoint,
        device=torch_device,
        flow_dtype=torch.bfloat16,
        image_transform="hflip",
        inference_steps=args.inference_steps,
    )
    policy.eval()
    for parameter in policy.parameters():
        parameter.requires_grad_(False)

    task, inits = load_task_and_inits(args.suite, args.task_id)
    if args.single_init_id is None and args.num_worlds <= len(inits):
        raise ValueError(
            f"num_worlds={args.num_worlds} does not repeat the {len(inits)} init states"
        )
    if args.single_init_id is not None and not 0 <= args.single_init_id < len(inits):
        raise ValueError(
            f"single_init_id must be in [0, {len(inits) - 1}], got {args.single_init_id}"
        )
    checker = make_cpu_checker(task, args.control_freq, args.model_seed)
    model_xml = checker.sim.model.get_xml()
    model = mujoco.MjModel.from_xml_string(model_xml)
    substeps = max(1, round((1.0 / args.control_freq) / model.opt.timestep))
    init_ids_cpu = (
        np.full(args.num_worlds, args.single_init_id, dtype=np.int64)
        if args.single_init_id is not None
        else np.arange(args.num_worlds, dtype=np.int64) % len(inits)
    )
    init_ids = torch.as_tensor(init_ids_cpu, device=torch_device)

    env = None
    observation = None
    try:
        env = WarpVecEnv(
            model,
            args.num_worlds,
            init_states=inits,
            substeps=substeps,
            nconmax_per_world=args.con,
            njmax_per_world=args.jac,
            use_cuda_graph=args.cuda_graph,
            seed=args.seed,
            mjwarp_compatibility=args.mjwarp_compatibility,
        )
        if args.single_init_id is None:
            env.reset(randomize=False)
        else:
            state = inits[args.single_init_id]
            env.set_state(
                state[1 : 1 + model.nq],
                state[1 + model.nq : 1 + model.nq + model.nv],
            )
        controller = WarpTorqueOSC(env, matrix_damping=args.osc_matrix_damping)
        robosuite_reference = np.asarray(
            checker.env.robots[0].controller.initial_joint, dtype=np.float32
        )
        controller.reset(nullspace_reference=robosuite_reference)
        controller.set_next_pose_reference(
            checker.env.robots[0].controller.initial_ee_pos,
            checker.env.robots[0].controller.initial_ee_ori_mat,
        )
        observation = WarpFlowObservation(env, resolution=256)

        first_world_by_init = {}
        for world_id, init_id in enumerate(init_ids_cpu):
            first_world_by_init.setdefault(int(init_id), world_id)
        source_world = torch.as_tensor(
            [first_world_by_init[int(init_id)] for init_id in init_ids_cpu],
            dtype=torch.long,
            device=torch_device,
        )
        settle_controller = (
            _SharedByInitController(controller, source_world)
            if args.settle_mode == "osc_shared_by_init"
            else controller
        )

        stages = [{"name": "reset", **_stage(env, init_ids)}]
        reset_proprio = observation.proprio()
        stages[-1]["proprio"] = _group_difference(reset_proprio, init_ids)

        dummy = torch.zeros(
            (args.num_worlds, 7), dtype=torch.float32, device=torch_device
        )
        dummy[:, -1] = -1.0
        for settle_index in range(args.settle_steps):
            if args.settle_mode == "raw_zero":
                raw_zero = torch.zeros(
                    (args.num_worlds, model.nu),
                    dtype=torch.float32,
                    device=torch_device,
                )
                env.step(raw_zero, return_obs=False)
            else:
                env.step_with_split_controller(
                    dummy, settle_controller, return_obs=False
                )
            stages.append(
                {
                    "name": f"settle_control_{settle_index + 1}",
                    **_stage(env, init_ids),
                }
            )

        with torch.inference_mode():
            main_image, wrist_image = observation.images()
            # Render again without stepping or touching qpos.  This distinguishes
            # same-state renderer nondeterminism from physics divergence between
            # duplicate worlds in the batch.
            main_image_repeat, wrist_image_repeat = observation.images()
            proprio = observation.proprio()
            condition = policy.encode_observation(
                main_image, wrist_image, proprio, task.language
            )
            latent_by_init = torch.rand(
                (len(inits), policy.pred_horizon, policy.action_dim),
                dtype=policy.compute_dtype,
                device=torch_device,
            )
            latent = latent_by_init.index_select(0, init_ids)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                action_chunk = policy.action_chunk(condition, latent=latent)

        observation_metrics = {
            "main_image": _group_difference(main_image, init_ids),
            "wrist_image": _group_difference(wrist_image, init_ids),
            "proprio": _group_difference(proprio, init_ids),
            "condition": _group_difference(condition, init_ids),
            "shared_latent": _group_difference(latent, init_ids),
            "action_chunk": _group_difference(action_chunk, init_ids),
        }
        repeat_render_metrics = {
            "main_image": _same_world_difference(main_image, main_image_repeat),
            "wrist_image": _same_world_difference(wrist_image, wrist_image_repeat),
        }
        first_divergence = None
        stage_fields = (
            "qpos",
            "qvel",
            "ctrl",
            "qacc",
            "qfrc_bias",
            "mass_matrix_sparse",
            "body_position",
            "body_orientation",
            "site_position",
            "proprio",
        )
        for stage in stages:
            for field in stage_fields:
                metric = stage.get(field)
                if metric and metric["max_abs"] > 0:
                    first_divergence = {
                        "stage": stage["name"],
                        "field": field,
                        "max_abs": metric["max_abs"],
                    }
                    break
            if first_divergence is not None:
                break
        if first_divergence is None:
            for field, metric in observation_metrics.items():
                if metric["max_abs"] > 0:
                    first_divergence = {
                        "stage": "policy_observation",
                        "field": field,
                        "max_abs": metric["max_abs"],
                    }
                    break

        import mujoco_warp as mjw

        payload = {
            "format_version": 1,
            "purpose": "repeated_init_shared_latent_batch_consistency",
            "suite": args.suite,
            "task_id": args.task_id,
            "task_language": task.language,
            "num_worlds": args.num_worlds,
            "init_state_bank_size": int(len(inits)),
            "init_state_indices": init_ids_cpu.tolist(),
            "single_init_id": args.single_init_id,
            "seed": args.seed,
            "model_seed": args.model_seed,
            "model_xml_sha256": hashlib.sha256(model_xml.encode()).hexdigest(),
            "source_checkpoint": str(checkpoint),
            "source_checkpoint_sha256": sha256_file(checkpoint),
            "source_epoch": policy.source_epoch,
            "mujoco_version": mujoco.__version__,
            "mujoco_warp_version": getattr(mjw, "__version__", None),
            "physics_substeps_per_control": substeps,
            "settle_steps": args.settle_steps,
            "settle_mode": args.settle_mode,
            "cuda_graph_requested": args.cuda_graph,
            "cuda_graph_captured": bool(
                env._graph is not None
                if args.settle_mode == "raw_zero"
                else env._split_step1_graph is not None
                and env._split_step2_graph is not None
            ),
            "osc_matrix_damping": args.osc_matrix_damping,
            "mjwarp_compatibility": env.mjwarp_compatibility,
            "comparison_thresholds": list(THRESHOLDS),
            "first_divergence": first_divergence,
            "stages": stages,
            "policy_observation": observation_metrics,
            "repeat_render_same_state": repeat_render_metrics,
        }
        atomic_json_dump(payload, args.output)
        print(json.dumps(payload, sort_keys=True))
    finally:
        if observation is not None:
            observation.close()
        if env is not None:
            env.close()
        checker.close()


if __name__ == "__main__":
    main()
