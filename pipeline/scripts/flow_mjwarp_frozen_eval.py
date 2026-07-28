#!/usr/bin/env python3
"""Evaluate an unchanged Flow-Qwen policy in batched MJWarp worlds.

The policy runs without an optimizer or backward pass. Candidate terminal states
from the GPU rollout are judged by LIBERO's original CPU MuJoCo
``_check_success`` implementation so geometric reward shaping is never reported
as task success.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import torch
import warp as wp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from warp_libero_reward import make_libero_reward_fn
from warp_torque_osc import WarpTorqueOSC
from warp_vec_env import (
    MJWARP_COMPATIBILITY_MODES,
    WarpVecEnv,
)


DEFAULT_MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--flow_root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--task_id", type=int, default=0)
    parser.add_argument("--num_worlds", type=int, default=50)
    parser.add_argument("--max_episode_steps", type=int)
    parser.add_argument("--settle_steps", type=int, default=10)
    parser.add_argument("--action_horizon", type=int, default=8)
    parser.add_argument("--inference_steps", type=int, default=16)
    parser.add_argument(
        "--flow_dtype",
        choices=("bfloat16", "float32"),
        default="bfloat16",
        help=(
            "Flow UNet and ODE integration dtype; bfloat16 matches the upstream "
            "training/evaluation contract, while float32 is diagnostic only"
        ),
    )
    parser.add_argument(
        "--image_transform",
        choices=("identity", "hflip", "vflip", "rot180"),
        default="hflip",
        help="orientation applied before the frozen vision encoder",
    )
    parser.add_argument("--image_gain", type=float, default=1.0)
    parser.add_argument("--image_bias", type=float, default=0.0)
    parser.add_argument("--mjwarp_use_shadows", action="store_true")
    parser.add_argument("--control_freq", type=float, default=20.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--con", type=int, default=1024)
    parser.add_argument("--jac", type=int, default=1600)
    parser.add_argument("--solver_iterations", type=int)
    parser.add_argument("--ls_iterations", type=int)
    parser.add_argument("--osc_matrix_damping", type=float, default=1e-4)
    parser.add_argument(
        "--nullspace_reference",
        choices=("current_state", "cpu_robosuite"),
        default="cpu_robosuite",
        help=(
            "arm nullspace target; cpu_robosuite matches the paired LIBERO "
            "OSC controller, while current_state is retained for attribution"
        ),
    )
    parser.add_argument(
        "--initial_pose_reference",
        choices=("current_state", "cpu_robosuite"),
        default="cpu_robosuite",
        help=(
            "reference pose for the first post-reset action; cpu_robosuite "
            "reproduces LIBERO's reset-then-set_init_state evaluation protocol"
        ),
    )
    parser.add_argument("--coacd_output")
    parser.add_argument("--coacd_bodies", nargs="+")
    parser.add_argument("--coacd_asset")
    parser.add_argument(
        "--coacd_translation", nargs=3, type=float, default=(0.0, 0.0, 0.0)
    )
    parser.add_argument("--expected_collision_sha256")
    parser.add_argument("--expected_source_epoch", type=int)
    parser.add_argument("--cuda_graph", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model_seed", type=int, default=0)
    parser.add_argument(
        "--shared_policy_noise_by_init",
        action="store_true",
        help=(
            "diagnostic only: worlds mapped to the same LIBERO initial state "
            "share one Flow latent per inference chunk"
        ),
    )
    parser.add_argument("--progress_every", type=int, default=25)
    parser.add_argument(
        "--official_check_interval",
        type=int,
        default=1,
        help=(
            "run CPU LIBERO success checks every N control steps; values above 1 "
            "are throughput approximations and may miss transient success"
        ),
    )
    parser.add_argument(
        "--mjwarp_compatibility",
        choices=MJWARP_COMPATIBILITY_MODES,
        default="strict",
    )
    parser.add_argument(
        "--observation_backend",
        choices=("mjwarp", "cpu_mujoco", "cpu_main", "cpu_wrist"),
        default="mjwarp",
        help=(
            "image source; cpu_mujoco and mixed cpu_main/cpu_wrist modes are "
            "slow attribution diagnostics and do not qualify as GPU pipelines"
        ),
    )
    parser.add_argument("--min_success_rate", type=float, default=0.0)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def sha256_file(path, chunk_size=8 * 1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def load_task_and_inits(suite_name, task_id):
    from libero.libero import benchmark

    suite = benchmark.get_benchmark_dict()[suite_name]()
    task = suite.get_task(task_id)
    inits = np.asarray(suite.get_task_init_states(task_id), dtype=np.float32)
    return task, inits


def make_cpu_checker(task, control_freq, model_seed):
    from libero.libero import get_libero_path
    from libero.libero.envs.env_wrapper import ControlEnv

    bddl = os.path.join(
        get_libero_path("bddl_files"), task.problem_folder, task.bddl_file
    )
    checker = ControlEnv(
        bddl_file_name=bddl,
        controller="OSC_POSE",
        control_freq=control_freq,
        use_camera_obs=False,
        has_offscreen_renderer=False,
        ignore_done=True,
    )
    checker.seed(model_seed)
    checker.reset()
    return checker


class CpuMujocoFlowImages:
    """Slow policy-image oracle for attributing MJWarp rendering domain shift."""

    def __init__(self, task, resolution, torch_device, model_xml):
        from libero.libero import get_libero_path
        from libero.libero.envs import OffScreenRenderEnv

        bddl = os.path.join(
            get_libero_path("bddl_files"), task.problem_folder, task.bddl_file
        )
        self.env = OffScreenRenderEnv(
            bddl_file_name=bddl,
            camera_heights=resolution,
            camera_widths=resolution,
        )
        self.env.reset_from_xml_string(model_xml)
        self.model_xml_sha256 = hashlib.sha256(model_xml.encode()).hexdigest()
        self.torch_device = torch_device

    def images(self, warp_env):
        qpos = warp_env._d.qpos.numpy()
        qvel = warp_env._d.qvel.numpy()
        main_images = []
        wrist_images = []
        for world_id in range(warp_env.N):
            flattened = np.concatenate(
                (np.zeros(1, dtype=np.float32), qpos[world_id], qvel[world_id])
            )
            observation = self.env.set_init_state(flattened)
            main_images.append(
                np.ascontiguousarray(observation["agentview_image"][::-1, ::-1])
            )
            wrist_images.append(
                np.ascontiguousarray(
                    observation["robot0_eye_in_hand_image"][::-1, ::-1]
                )
            )

        def to_tensor(images):
            array = np.stack(images).astype(np.float32) / 255.0
            return (
                torch.from_numpy(array)
                .permute(0, 3, 1, 2)
                .contiguous()
                .to(self.torch_device)
            )

        return to_tensor(main_images), to_tensor(wrist_images)

    def close(self):
        self.env.close()


def official_success(checker, qpos, qvel):
    flattened = np.concatenate(
        (np.zeros(1, dtype=np.float32), qpos, qvel)
    )
    checker.set_init_state(flattened)
    return bool(checker.check_success())


def wilson_interval(successes, trials, z=1.959963984540054):
    if trials == 0:
        return [0.0, 1.0]
    rate = successes / trials
    denominator = 1.0 + z * z / trials
    center = (rate + z * z / (2.0 * trials)) / denominator
    radius = (
        z
        * math.sqrt(rate * (1.0 - rate) / trials + z * z / (4.0 * trials * trials))
        / denominator
    )
    return [center - radius, center + radius]


def atomic_json_dump(payload, path):
    destination = Path(path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + f".tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, destination)


def main():
    args = parse_args()
    if args.num_worlds < 1:
        raise ValueError("--num_worlds must be positive")
    if args.model_seed < 0:
        raise ValueError("--model_seed must be nonnegative")
    if args.settle_steps < 0 or args.action_horizon < 1 or args.inference_steps < 1:
        raise ValueError("settle, action-horizon, and inference-step values are invalid")
    if args.progress_every < 1 or args.official_check_interval < 1:
        raise ValueError("progress and official-check intervals must be positive")
    if not 0.0 <= args.min_success_rate <= 1.0:
        raise ValueError("--min_success_rate must be in [0, 1]")
    if args.osc_matrix_damping < 0:
        raise ValueError("--osc_matrix_damping must be nonnegative")
    if not math.isfinite(args.image_gain) or args.image_gain <= 0:
        raise ValueError("--image_gain must be finite and positive")
    if not math.isfinite(args.image_bias):
        raise ValueError("--image_bias must be finite")
    if args.solver_iterations is not None and args.solver_iterations < 1:
        raise ValueError("--solver_iterations must be positive")
    if args.ls_iterations is not None and args.ls_iterations < 1:
        raise ValueError("--ls_iterations must be positive")
    if bool(args.coacd_output) != bool(args.coacd_bodies):
        raise ValueError("--coacd_output and --coacd_bodies must be provided together")
    if args.official_check_interval > 1:
        print(
            "WARNING: official_check_interval>1 is a throughput approximation; "
            "it can miss transient LIBERO success and is not quality-equivalent "
            "to interval=1",
            flush=True,
        )

    max_episode_steps = args.max_episode_steps
    if max_episode_steps is None:
        try:
            max_episode_steps = DEFAULT_MAX_STEPS[args.suite]
        except KeyError as exc:
            raise ValueError(
                f"no default episode limit for {args.suite!r}; pass --max_episode_steps"
            ) from exc
    if max_episode_steps < 1:
        raise ValueError("--max_episode_steps must be positive")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    wp.set_device(args.device)
    torch_device = torch.device(wp.device_to_torch(wp.get_device()))
    if torch_device.type != "cuda":
        raise RuntimeError("frozen Flow+MJWarp evaluation requires a CUDA device")
    torch.cuda.set_device(torch_device)

    flow_root = Path(args.flow_root).expanduser().resolve()
    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    flow_examples = flow_root / "examples"
    if not (flow_examples / "mjwarp_flow_policy.py").is_file():
        raise FileNotFoundError(f"invalid --flow_root: {flow_root}")
    sys.path.insert(0, str(flow_examples))
    from mjwarp_flow_policy import FlowQwenPolicy

    checkpoint_sha256 = sha256_file(checkpoint_path)
    flow_dtype = {
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[args.flow_dtype]
    flow_policy = FlowQwenPolicy(
        checkpoint_path,
        device=torch_device,
        inference_steps=args.inference_steps,
        flow_dtype=flow_dtype,
        image_transform=args.image_transform,
    )
    flow_policy.eval()
    for parameter in flow_policy.parameters():
        parameter.requires_grad_(False)
    if args.action_horizon != flow_policy.action_horizon:
        raise ValueError(
            "action horizon mismatch: "
            f"requested {args.action_horizon}, checkpoint uses "
            f"{flow_policy.action_horizon}"
        )
    if args.expected_source_epoch is not None:
        if flow_policy.source_epoch != args.expected_source_epoch:
            raise ValueError(
                "source epoch mismatch: "
                f"expected {args.expected_source_epoch}, got {flow_policy.source_epoch}"
            )
    probe_parameter = next(flow_policy.noise_pred_net.parameters())
    frozen_probe_before = probe_parameter.detach().reshape(-1)[:4096].clone()

    task, inits = load_task_and_inits(args.suite, args.task_id)
    checker = make_cpu_checker(task, args.control_freq, args.model_seed)
    xml = checker.sim.model.get_xml()
    model = mujoco.MjModel.from_xml_string(xml)
    model_xml_sha256 = hashlib.sha256(xml.encode()).hexdigest()
    collision_contract = {"variant": "original"}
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
        collision_contract = {
            "variant": "coacd",
            "asset": stats["coacd_asset"],
            "index_sha256": stats["coacd_index_sha256"],
            "body_names": stats["body_names"],
            "part_count": stats["part_count"],
            "part_translation": stats["part_translation"],
        }
    if args.expected_collision_sha256:
        actual = collision_contract.get("index_sha256")
        if actual != args.expected_collision_sha256:
            raise ValueError(
                "collision SHA256 mismatch: "
                f"expected {args.expected_collision_sha256}, got {actual}"
            )

    # Legacy mode exposes the raw goal-geometry predicate as a cheap candidate
    # gate. LIBERO's CPU checker remains the only source of reported success.
    reward_fn = make_libero_reward_fn(
        model,
        args.suite,
        args.task_id,
        reward_mode="legacy",
    )
    substeps = max(1, round((1.0 / args.control_freq) / model.opt.timestep))
    env = WarpVecEnv(
        model,
        args.num_worlds,
        init_states=inits,
        reward_fn=reward_fn,
        substeps=substeps,
        nconmax_per_world=args.con,
        njmax_per_world=args.jac,
        solver_iterations=args.solver_iterations,
        ls_iterations=args.ls_iterations,
        use_cuda_graph=args.cuda_graph,
        seed=args.seed,
        mjwarp_compatibility=args.mjwarp_compatibility,
    )
    observation = None
    cpu_observation = None
    try:
        from warp_flow_observation import WarpFlowObservation as Observation

        observation = Observation(
            env,
            resolution=256,
            render_kwargs={"use_shadows": args.mjwarp_use_shadows},
            image_gain=args.image_gain,
            image_bias=args.image_bias,
        )
        if args.observation_backend != "mjwarp":
            if os.environ.get("MUJOCO_GL", "").lower() != "osmesa":
                raise RuntimeError(
                    "CPU observation diagnostics require MUJOCO_GL=osmesa"
                )
            cpu_observation = CpuMujocoFlowImages(
                task, 256, torch_device, xml
            )
            if args.observation_backend == "cpu_mujoco":
                flow_policy.image_transform = "identity"
        controller = WarpTorqueOSC(env, matrix_damping=args.osc_matrix_damping)
        if checker.sim.model.nq != model.nq or checker.sim.model.nv != model.nv:
            raise RuntimeError("CPU checker and MJWarp state dimensions differ")
        robosuite_reference = np.asarray(
            checker.env.robots[0].controller.initial_joint, dtype=np.float32
        )
        robosuite_initial_eef_position = np.asarray(
            checker.env.robots[0].controller.initial_ee_pos, dtype=np.float32
        )
        robosuite_initial_eef_rotation = np.asarray(
            checker.env.robots[0].controller.initial_ee_ori_mat, dtype=np.float32
        )
        if robosuite_reference.shape != (len(controller.arm_qpos_ids),):
            raise RuntimeError(
                "CPU and MJWarp arm joint counts differ: "
                f"{robosuite_reference.shape} versus "
                f"({len(controller.arm_qpos_ids)},)"
            )

        env.reset(randomize=False)
        controller.reset(
            nullspace_reference=(
                robosuite_reference
                if args.nullspace_reference == "cpu_robosuite"
                else None
            )
        )
        if args.initial_pose_reference == "cpu_robosuite":
            controller.set_next_pose_reference(
                robosuite_initial_eef_position,
                robosuite_initial_eef_rotation,
            )
        dummy = torch.zeros(
            (args.num_worlds, 7), dtype=torch.float32, device=torch_device
        )
        dummy[:, -1] = -1.0
        for _ in range(args.settle_steps):
            env.step_with_split_controller(dummy, controller, return_obs=False)
        if args.cuda_graph and (
            env._split_step1_graph is None or env._split_step2_graph is None
        ):
            raise RuntimeError(
                "requested split-step CUDA Graph was not captured during settle"
            )

        active = np.ones(args.num_worlds, dtype=bool)
        init_state_indices = np.arange(args.num_worlds) % len(inits)
        init_state_indices_torch = torch.as_tensor(
            init_state_indices, dtype=torch.long, device=torch_device
        )
        successes = np.zeros(args.num_worlds, dtype=bool)
        success_steps = np.full(args.num_worlds, -1, dtype=np.int64)
        episode_steps = np.zeros(args.num_worlds, dtype=np.int64)
        official_checks = 0
        candidate_checks = 0
        candidate_false_positives = 0
        cpu_check_seconds = 0.0
        control_calls = 0
        active_world_steps = 0
        inference_chunks = 0
        unstable_worlds = set()
        inactive_nonfinite_policy_worlds = set()
        observation_image_seconds = 0.0
        cpu_image_seconds = 0.0

        def pretransform_cpu_image(image):
            transform = flow_policy.image_transform
            if transform == "hflip":
                return torch.flip(image, dims=(-1,))
            if transform == "vflip":
                return torch.flip(image, dims=(-2,))
            if transform == "rot180":
                return torch.flip(image, dims=(-2, -1))
            return image

        rollout_start = time.perf_counter()
        while active.any():
            with torch.inference_mode():
                image_start = time.perf_counter()
                if args.observation_backend == "mjwarp":
                    main_image, wrist_image = observation.images()
                elif args.observation_backend == "cpu_mujoco":
                    cpu_image_start = time.perf_counter()
                    main_image, wrist_image = cpu_observation.images(env)
                    cpu_image_seconds += time.perf_counter() - cpu_image_start
                else:
                    main_image, wrist_image = observation.images()
                    cpu_image_start = time.perf_counter()
                    cpu_main, cpu_wrist = cpu_observation.images(env)
                    cpu_image_seconds += time.perf_counter() - cpu_image_start
                    if args.observation_backend == "cpu_main":
                        main_image = pretransform_cpu_image(cpu_main)
                    else:
                        wrist_image = pretransform_cpu_image(cpu_wrist)
                observation_image_seconds += time.perf_counter() - image_start
                proprio = observation.proprio()
                condition = flow_policy.encode_observation(
                    main_image, wrist_image, proprio, task.language
                )
                latent_worlds = (
                    len(inits)
                    if args.shared_policy_noise_by_init
                    else args.num_worlds
                )
                latent = torch.rand(
                    (
                        latent_worlds,
                        flow_policy.pred_horizon,
                        flow_policy.action_dim,
                    ),
                    dtype=flow_policy.compute_dtype,
                    device=torch_device,
                )
                if args.shared_policy_noise_by_init:
                    latent = latent.index_select(0, init_state_indices_torch)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    action_chunk = flow_policy.action_chunk(condition, latent=latent)
            inference_chunks += 1
            finite_action_rows = (
                torch.isfinite(action_chunk)
                .all(dim=(1, 2))
                .detach()
                .cpu()
                .numpy()
            )
            active_nonfinite_ids = np.flatnonzero(active & ~finite_action_rows)
            if active_nonfinite_ids.size:
                raise RuntimeError(
                    "Flow policy produced non-finite actions for active worlds "
                    f"{active_nonfinite_ids.tolist()} at control call "
                    f"{control_calls}"
                )
            inactive_nonfinite_ids = np.flatnonzero(~active & ~finite_action_rows)
            new_inactive_nonfinite_ids = set(
                int(value) for value in inactive_nonfinite_ids
            ).difference(inactive_nonfinite_policy_worlds)
            if new_inactive_nonfinite_ids:
                inactive_nonfinite_policy_worlds.update(
                    new_inactive_nonfinite_ids
                )
                print(
                    "ignored non-finite policy rows for inactive worlds "
                    f"{sorted(new_inactive_nonfinite_ids)} at control call "
                    f"{control_calls}",
                    flush=True,
                )

            for action_index in range(args.action_horizon):
                if not active.any():
                    break
                active_before = active.copy()
                action = action_chunk[:, action_index].float().clone()
                action[torch.as_tensor(~active_before, device=torch_device)] = 0.0
                _, _, candidate, _ = env.step_with_split_controller(
                    action, controller, return_obs=False
                )
                control_calls += 1
                active_world_steps += int(active_before.sum())
                episode_steps[active_before] += 1

                state = env.as_torch()
                finite = (
                    torch.isfinite(state["qpos"]).all(dim=1)
                    & torch.isfinite(state["qvel"]).all(dim=1)
                    & torch.isfinite(state["ctrl"]).all(dim=1)
                ).detach().cpu().numpy()
                bad_ids = np.flatnonzero(active_before & ~finite)
                if bad_ids.size:
                    unstable_worlds.update(int(value) for value in bad_ids)
                    raise RuntimeError(
                        f"non-finite MJWarp state in worlds {bad_ids.tolist()} "
                        f"at control call {control_calls}"
                    )

                candidate_ids = np.flatnonzero(active & np.asarray(candidate, dtype=bool))
                timeout_ids = np.flatnonzero(
                    active & (episode_steps >= max_episode_steps)
                )
                periodic_ids = (
                    np.flatnonzero(active)
                    if control_calls % args.official_check_interval == 0
                    else np.empty(0, dtype=np.int64)
                )
                check_ids = np.union1d(
                    np.union1d(candidate_ids, timeout_ids), periodic_ids
                )
                checked = {}
                if check_ids.size:
                    cpu_check_start = time.perf_counter()
                    qpos = env._d.qpos.numpy()
                    qvel = env._d.qvel.numpy()
                    for world_id in check_ids:
                        result = official_success(checker, qpos[world_id], qvel[world_id])
                        checked[int(world_id)] = result
                        official_checks += 1
                        if world_id in candidate_ids:
                            candidate_checks += 1
                        if result:
                            successes[world_id] = True
                            success_steps[world_id] = episode_steps[world_id]
                            active[world_id] = False
                        elif world_id in candidate_ids:
                            candidate_false_positives += 1
                    cpu_check_seconds += time.perf_counter() - cpu_check_start
                for world_id in timeout_ids:
                    if active[world_id] and not checked.get(int(world_id), False):
                        active[world_id] = False

                if control_calls % args.progress_every == 0 or not active.any():
                    print(
                        f"control={control_calls}/{max_episode_steps} "
                        f"active={int(active.sum())} "
                        f"official_success={int(successes.sum())}/{args.num_worlds} "
                        f"official_checks={official_checks}",
                        flush=True,
                    )

        torch.cuda.synchronize(torch_device)
        rollout_seconds = time.perf_counter() - rollout_start
        gpu_path_seconds = max(
            rollout_seconds - cpu_check_seconds - cpu_image_seconds, 1e-12
        )
        frozen_probe_after = probe_parameter.detach().reshape(-1)[:4096]
        frozen_probe_max_delta = float(
            (frozen_probe_after - frozen_probe_before).abs().max().item()
        )
        if frozen_probe_max_delta != 0.0:
            raise RuntimeError(
                f"frozen policy parameter probe changed by {frozen_probe_max_delta}"
            )

        success_count = int(successes.sum())
        pipeline = "frozen_flow_qwen+MJWarp_rollout+CPU_LIBERO_success"
        if args.observation_backend == "cpu_mujoco":
            pipeline = (
                "diagnostic_CPU_MuJoCo_images+frozen_flow_qwen+"
                "MJWarp_rollout+CPU_LIBERO_success"
            )
        elif args.observation_backend in ("cpu_main", "cpu_wrist"):
            pipeline = (
                f"diagnostic_mixed_{args.observation_backend}+frozen_flow_qwen+"
                "MJWarp_rollout+CPU_LIBERO_success"
            )
        summary = {
            "format_version": 1,
            "pipeline": pipeline,
            "policy_update_mode": "frozen_no_optimizer_no_backward",
            "optimizer_constructed": False,
            "source_checkpoint": str(checkpoint_path),
            "source_checkpoint_sha256": checkpoint_sha256,
            "source_epoch": flow_policy.source_epoch,
            "suite": args.suite,
            "task_id": args.task_id,
            "task_language": task.language,
            "model_source": "cpu_success_checker_compiled_xml",
            "model_xml_sha256": model_xml_sha256,
            "collision_contract": collision_contract,
            "seed": args.seed,
            "model_seed": args.model_seed,
            "num_worlds": args.num_worlds,
            "init_state_bank_size": int(len(inits)),
            "init_state_indices": init_state_indices.tolist(),
            "shared_policy_noise_by_init": args.shared_policy_noise_by_init,
            "settle_steps": args.settle_steps,
            "max_episode_steps": max_episode_steps,
            "action_horizon": args.action_horizon,
            "inference_steps": args.inference_steps,
            "flow_integration_dtype": args.flow_dtype,
            "observation_backend": args.observation_backend,
            "observation_image_transform": flow_policy.image_transform,
            "requested_image_transform": args.image_transform,
            "observation_image_gain": args.image_gain,
            "observation_image_bias": args.image_bias,
            "mjwarp_render_use_shadows": args.mjwarp_use_shadows,
            "observation_image_seconds": observation_image_seconds,
            "cpu_observation_image_seconds": cpu_image_seconds,
            "cpu_observation_model_xml_sha256": (
                cpu_observation.model_xml_sha256
                if cpu_observation is not None
                else None
            ),
            "gpu_observation_pipeline": args.observation_backend == "mjwarp",
            "control_freq": args.control_freq,
            "physics_substeps_per_control": substeps,
            "osc_matrix_damping": args.osc_matrix_damping,
            "nullspace_reference": args.nullspace_reference,
            "cpu_robosuite_nullspace_qpos": robosuite_reference.tolist(),
            "initial_pose_reference": args.initial_pose_reference,
            "cpu_robosuite_initial_eef_position": (
                robosuite_initial_eef_position.tolist()
            ),
            "cpu_robosuite_initial_eef_rotation": (
                robosuite_initial_eef_rotation.tolist()
            ),
            "solver_iterations": int(model.opt.iterations),
            "line_search_iterations": int(model.opt.ls_iterations),
            "cuda_graph_requested": args.cuda_graph,
            "cuda_graph_captured": bool(
                env._split_step1_graph is not None
                and env._split_step2_graph is not None
            ),
            "official_success_checker": "CPU LIBERO _check_success",
            "official_successes": success_count,
            "official_trials": args.num_worlds,
            "official_success_rate": success_count / args.num_worlds,
            "official_success_by_world": successes.tolist(),
            "official_success_wilson95": wilson_interval(
                success_count, args.num_worlds
            ),
            "success_steps": success_steps.tolist(),
            "official_check_interval": args.official_check_interval,
            "official_check_semantics": (
                "quality_equivalent_every_control_step"
                if args.official_check_interval == 1
                else "throughput_approximation_may_miss_transient_success"
            ),
            "mjwarp_compatibility": env.mjwarp_compatibility,
            "official_checks": official_checks,
            "candidate_checks": candidate_checks,
            "candidate_false_positives": candidate_false_positives,
            "inference_chunks": inference_chunks,
            "control_calls": control_calls,
            "allocated_control_world_steps": args.num_worlds * control_calls,
            "active_control_world_steps": active_world_steps,
            "rollout_seconds": rollout_seconds,
            "cpu_official_check_seconds": cpu_check_seconds,
            "gpu_rollout_path_seconds": gpu_path_seconds,
            "allocated_control_world_steps_per_second": (
                args.num_worlds * control_calls / gpu_path_seconds
            ),
            "active_control_world_steps_per_second": (
                active_world_steps / gpu_path_seconds
            ),
            "end_to_end_allocated_control_world_steps_per_second": (
                args.num_worlds * control_calls / rollout_seconds
            ),
            "unstable_worlds": sorted(unstable_worlds),
            "inactive_nonfinite_policy_worlds": sorted(
                inactive_nonfinite_policy_worlds
            ),
            "frozen_parameter_probe_max_delta": frozen_probe_max_delta,
            "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        atomic_json_dump(summary, args.output)
        print(json.dumps(summary, sort_keys=True), flush=True)
        if summary["official_success_rate"] < args.min_success_rate:
            raise SystemExit(
                "official success rate "
                f"{summary['official_success_rate']:.4f} is below "
                f"{args.min_success_rate:.4f}"
            )
    finally:
        if checker is not None:
            checker.close()
        if observation is not None:
            observation.close()
        if cpu_observation is not None:
            cpu_observation.close()
        env.close()


if __name__ == "__main__":
    main()
