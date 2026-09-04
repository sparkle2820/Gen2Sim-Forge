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
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from _modpath import setup as _modpath_setup; _modpath_setup()
from warp_libero_reward import make_libero_reward_fn
from warp_torque_osc import WarpTorqueOSC
from warp_vec_env import (
    MJWARP_COMPATIBILITY_MODES,
    WarpVecEnv,
)
from contracts import to_policy_frame_cpu
from cpu_oracle import semantic_oracle
from eval_criteria import (
    success_check_is_exact,
    settled_success_is_not_a_policy_success,
    wilson_interval,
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
    parser.add_argument(
        "--physics_backend",
        choices=("cpu", "mjwarp"),
        default="mjwarp",
        help="physics integrator used for the closed-loop rollout",
    )
    parser.add_argument(
        "--controller",
        choices=("robosuite_osc_pose", "warp_torque_osc"),
        default="warp_torque_osc",
        help=(
            "robosuite's native OSC_POSE or the project WarpTorqueOSC; "
            "robosuite_osc_pose is supported with CPU physics only"
        ),
    )
    parser.add_argument(
        "--observation_phase",
        choices=("fresh", "stale"),
        default="stale",
        help=(
            "whether derived poses and rendered pixels are refreshed to current "
            "qpos before policy inference; official LIBERO evaluation is stale"
        ),
    )
    parser.add_argument(
        "--policy_noise_mode",
        choices=("global_stream", "paired_episode"),
        default="global_stream",
        help=(
            "paired_episode derives every Flow latent from seed, episode index, "
            "and chunk index so sequential CPU and batched MJWarp rungs use the "
            "same stochastic policy samples"
        ),
    )
    parser.add_argument(
        "--require_gpu_rollout_contract",
        action="store_true",
        help=(
            "fail before environment creation unless physics, control, and policy "
            "images all use the MJWarp CUDA path; the read-only CPU LIBERO success "
            "checker remains allowed"
        ),
    )
    # --- policy selection -------------------------------------------------
    # The evaluator is policy-agnostic apart from the construction block below
    # and two calls (encode_observation / action_chunk).  `turbovla` swaps in a
    # shim exposing that same surface; the `flow` path is untouched.
    parser.add_argument("--policy", choices=("flow", "turbovla"), default="flow")
    parser.add_argument("--turbovla_assets",
                        default=os.path.join(
                            os.environ.get("TURBOVLA_ASSETS", ""), "weights"),
                        help="root holding TurboVLA/, dinov3-*/ and bert-base-uncased/")
    parser.add_argument("--turbovla_precision", default="bf16")
    # NOT --image_transform: the two policies use different vocabularies
    # (flow: hflip/vflip/rot180/identity; turbovla: libero_rot180/mjwarp_hflip/
    # none).  Sharing one flag would make `none` silently mean the wrong thing
    # on one side -- and a wrong image convention lets the policy run, emit
    # plausible actions, and fail every episode (docs/07).
    parser.add_argument("--turbovla_image_transform", default="mjwarp_hflip",
                        choices=("libero_rot180", "mjwarp_hflip", "none"))
    parser.add_argument("--min_success_rate", type=float, default=0.0)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def validate_gpu_rollout_contract(args):
    """Fail closed when a claimed GPU rollout would consume a CPU runtime path."""
    if not args.require_gpu_rollout_contract:
        return
    violations = []
    expected = {
        "physics_backend": "mjwarp",
        "controller": "warp_torque_osc",
        "observation_backend": "mjwarp",
    }
    for field, required in expected.items():
        actual = getattr(args, field)
        if actual != required:
            violations.append(f"{field}={actual!r} (required {required!r})")
    if not str(args.device).startswith("cuda"):
        violations.append(f"device={args.device!r} (required a CUDA device)")
    if violations:
        raise ValueError(
            "GPU rollout contract violation: " + "; ".join(violations)
        )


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
    """Delegates to the shared CPU adapter (was one of three copies)."""
    return semantic_oracle(task, control_freq=control_freq, seed=model_seed)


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

    def observations(self, warp_env, *, phase="fresh"):
        """Copy MJWarp data into robosuite and return per-world observations.

        ``mjw.get_data_into`` preserves all derived arrays.  Reading immediately
        therefore reproduces MJWarp's post-step STALE phase; an explicit CPU
        ``forward`` produces the FRESH phase without changing qpos/qvel.
        """
        if phase not in ("fresh", "stale"):
            raise ValueError(f"unknown observation phase {phase!r}")
        observations = []
        mjd = self.env.sim.data._data
        for world_id in range(warp_env.N):
            mjw.get_data_into(mjd, self.env.sim.model._model, warp_env._d, world_id)
            if phase == "fresh":
                self.env.sim.forward()
            self.env.env._post_process()
            self.env.env._update_observables(force=True)
            observations.append(self.env.env._get_observations())
        return observations

    def images(self, warp_env, *, phase="fresh"):
        main_images = []
        wrist_images = []
        for observation in self.observations(warp_env, phase=phase):
            main_images.append(
                to_policy_frame_cpu(observation["agentview_image"])
            )
            wrist_images.append(
                to_policy_frame_cpu(observation["robot0_eye_in_hand_image"])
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


def flow_proprio_from_observation(observation):
    """Return the upstream Flow-Qwen 8D state from a robosuite observation."""
    quaternion = np.asarray(observation["robot0_eef_quat"], dtype=np.float64).copy()
    quaternion[3] = np.clip(quaternion[3], -1.0, 1.0)
    denominator = math.sqrt(max(0.0, 1.0 - quaternion[3] * quaternion[3]))
    if math.isclose(denominator, 0.0):
        axis_angle = np.zeros(3, dtype=np.float64)
    else:
        axis_angle = quaternion[:3] * (2.0 * math.acos(quaternion[3]) / denominator)
    state = np.concatenate(
        (
            np.asarray(observation["robot0_eef_pos"], dtype=np.float64),
            axis_angle,
            np.asarray(observation["robot0_gripper_qpos"], dtype=np.float64),
        )
    )
    if state.shape != (8,):
        raise RuntimeError(f"Flow proprio must have shape (8,), got {state.shape}")
    return state


def cpu_observation_tensors(observations, torch_device):
    """Convert official CPU observations into Flow policy tensors."""
    main = np.stack(
        [to_policy_frame_cpu(obs["agentview_image"]) for obs in observations]
    ).astype(np.float32) / 255.0
    wrist = np.stack(
        [
            to_policy_frame_cpu(obs["robot0_eye_in_hand_image"])
            for obs in observations
        ]
    ).astype(np.float32) / 255.0
    proprio = np.stack([flow_proprio_from_observation(obs) for obs in observations])

    def image_tensor(array):
        return (
            torch.from_numpy(array)
            .permute(0, 3, 1, 2)
            .contiguous()
            .to(torch_device)
        )

    return (
        image_tensor(main),
        image_tensor(wrist),
        torch.from_numpy(proprio.astype(np.float32)).to(torch_device),
    )


def paired_policy_latent(
    flow_policy,
    *,
    seed,
    episode_indices,
    init_state_indices,
    chunk_index,
    torch_device,
):
    """Generate policy noise invariant to sequential versus batched execution."""
    rows = []
    modulus = (1 << 63) - 1
    for episode_index, init_state_index in zip(episode_indices, init_state_indices):
        mixed_seed = (
            int(seed) * 6364136223846793005
            + int(episode_index) * 1442695040888963407
            + int(init_state_index) * 22695477
            + int(chunk_index) * 1103515245
        ) % modulus
        generator = torch.Generator(device=torch_device)
        generator.manual_seed(mixed_seed)
        rows.append(
            torch.rand(
                (flow_policy.pred_horizon, flow_policy.action_dim),
                dtype=flow_policy.compute_dtype,
                device=torch_device,
                generator=generator,
            )
        )
    return torch.stack(rows, dim=0)





def atomic_json_dump(payload, path):
    destination = Path(path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + f".tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, destination)


class CpuPhysicsWarpTorqueController:
    """Run the project torque OSC while CPU MuJoCo owns integration.

    A one-world MJWarp mirror computes the exact same Jacobian, inertia, bias, and
    torque path as the GPU rollout controller.  Only the resulting actuator ctrl is
    copied to CPU MuJoCo before ``mj_step2``; MJWarp never integrates the episode.
    """

    def __init__(self, cpu_env, model, *, substeps, args, references):
        self.cpu_env = cpu_env
        self.substeps = int(substeps)
        self.mirror = WarpVecEnv(
            model,
            1,
            substeps=1,
            nconmax_per_world=args.con,
            njmax_per_world=args.jac,
            solver_iterations=args.solver_iterations,
            ls_iterations=args.ls_iterations,
            use_cuda_graph=False,
            seed=args.seed,
            mjwarp_compatibility=args.mjwarp_compatibility,
        )
        self.controller = WarpTorqueOSC(
            self.mirror, matrix_damping=args.osc_matrix_damping
        )
        self.nullspace_reference, self.pose_position, self.pose_rotation = references
        if self.nullspace_reference.shape != (len(self.controller.arm_qpos_ids),):
            raise RuntimeError(
                "CPU robosuite and WarpTorqueOSC arm joint counts differ: "
                f"{self.nullspace_reference.shape} versus "
                f"({len(self.controller.arm_qpos_ids)},)"
            )

    def _sync_mirror(self):
        mjd = self.cpu_env.sim.data._data
        self.mirror.set_state(mjd.qpos[None], mjd.qvel[None])

    def reset(self, args):
        self._sync_mirror()
        self.controller.reset(
            nullspace_reference=(
                self.nullspace_reference
                if args.nullspace_reference == "cpu_robosuite"
                else None
            )
        )
        if args.initial_pose_reference == "cpu_robosuite":
            self.controller.set_next_pose_reference(
                self.pose_position, self.pose_rotation
            )

    def step(self, action):
        mjm = self.cpu_env.sim.model._model
        mjd = self.cpu_env.sim.data._data
        began = False
        for _ in range(self.substeps):
            mujoco.mj_step1(mjm, mjd)
            self._sync_mirror()
            if not began:
                self.controller.begin_action(
                    torch.as_tensor(
                        action,
                        dtype=torch.float32,
                        device=self.controller.torch_device,
                    )[None]
                )
                began = True
            controls = self.controller.substep_controls()[0].detach().cpu().numpy()
            mjd.ctrl[:] = controls
            mujoco.mj_step2(mjm, mjd)
        self.cpu_env.env._post_process()
        self.cpu_env.env._update_observables(force=True)
        observation = self.cpu_env.env._get_observations()
        return observation, bool(self.cpu_env.check_success())

    def close(self):
        self.mirror.close()


def run_cpu_rollout(
    args,
    *,
    flow_policy,
    task,
    inits,
    model,
    model_xml,
    max_episode_steps,
    checkpoint_path,
    checkpoint_sha256,
    model_xml_sha256,
    collision_contract,
    torch_device,
    probe_parameter,
    frozen_probe_before,
):
    """Sequential CPU-physics rung using the same frozen policy/chunk contract."""
    if args.observation_backend != "cpu_mujoco":
        raise ValueError(
            "--physics_backend cpu currently requires --observation_backend cpu_mujoco"
        )
    if args.cuda_graph:
        raise ValueError("--cuda_graph is incompatible with --physics_backend cpu")
    if args.coacd_output:
        raise ValueError(
            "CPU attribution rungs intentionally use the original model; "
            "collision overrides are not supported"
        )
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    bddl = os.path.join(
        get_libero_path("bddl_files"), task.problem_folder, task.bddl_file
    )
    cpu_env = OffScreenRenderEnv(
        bddl_file_name=bddl,
        controller="OSC_POSE",
        control_freq=args.control_freq,
        camera_heights=256,
        camera_widths=256,
        ignore_done=True,
    )
    cpu_env.seed(args.model_seed)
    cpu_env.reset_from_xml_string(model_xml)
    flow_policy.image_transform = "identity"
    substeps = max(
        1, round((1.0 / args.control_freq) / cpu_env.sim.model.opt.timestep)
    )
    native_controller = cpu_env.robots[0].controller
    references = (
        np.asarray(native_controller.initial_joint, dtype=np.float32).copy(),
        np.asarray(native_controller.initial_ee_pos, dtype=np.float32).copy(),
        np.asarray(native_controller.initial_ee_ori_mat, dtype=np.float32).copy(),
    )
    torque_controller = None
    if args.controller == "warp_torque_osc":
        torque_model = mujoco.MjModel.from_xml_string(model_xml)
        torque_controller = CpuPhysicsWarpTorqueController(
            cpu_env,
            torque_model,
            substeps=substeps,
            args=args,
            references=references,
        )

    init_state_indices = np.arange(args.num_worlds) % len(inits)
    episode_success = np.zeros(args.num_worlds, dtype=bool)
    success_steps = np.full(args.num_worlds, -1, dtype=np.int64)
    episode_steps = np.zeros(args.num_worlds, dtype=np.int64)
    inference_chunks = 0
    control_calls = 0
    image_seconds = 0.0
    rollout_start = time.perf_counter()
    dummy = np.zeros(7, dtype=np.float32)
    dummy[-1] = -1.0

    try:
        for episode_index, init_state_index in enumerate(init_state_indices):
            cpu_env.reset()
            observation = cpu_env.set_init_state(inits[init_state_index])
            if torque_controller is not None:
                torque_controller.reset(args)

            for _ in range(args.settle_steps):
                if torque_controller is None:
                    observation, _, _, _ = cpu_env.step(dummy)
                    settled_success = bool(cpu_env.check_success())
                else:
                    observation, settled_success = torque_controller.step(dummy)
                if settled_success:
                    episode_success[episode_index] = True
                    success_steps[episode_index] = 0

                    break

            chunk_index = 0
            while (
                not episode_success[episode_index]
                and episode_steps[episode_index] < max_episode_steps
            ):
                if args.observation_phase == "fresh":
                    cpu_env.sim.forward()
                    cpu_env.env._update_observables(force=True)
                    observation = cpu_env.env._get_observations()

                image_start = time.perf_counter()
                main_image, wrist_image, proprio = cpu_observation_tensors(
                    [observation], torch_device
                )
                image_seconds += time.perf_counter() - image_start
                with torch.inference_mode():
                    condition = flow_policy.encode_observation(
                        main_image, wrist_image, proprio, task.language,
                        observation_source=(
                            "mjwarp" if args.observation_backend == "mjwarp"
                            else "cpu"),
                    )
                    latent = None
                    if args.policy_noise_mode == "paired_episode":
                        latent = paired_policy_latent(
                            flow_policy,
                            seed=args.seed,
                            episode_indices=[episode_index],
                            init_state_indices=[init_state_index],
                            chunk_index=chunk_index,
                            torch_device=torch_device,
                        )
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        action_chunk = flow_policy.action_chunk(condition, latent=latent)
                if not bool(torch.isfinite(action_chunk).all()):
                    raise RuntimeError(
                        "Flow policy produced non-finite action in CPU episode "
                        f"{episode_index}, chunk {chunk_index}"
                    )
                inference_chunks += 1
                chunk_index += 1

                for action in action_chunk[0].float().cpu().numpy():
                    if torque_controller is None:
                        observation, _, done, _ = cpu_env.step(action)
                        success = bool(done or cpu_env.check_success())
                    else:
                        observation, success = torque_controller.step(action)
                    control_calls += 1
                    episode_steps[episode_index] += 1
                    if success:
                        episode_success[episode_index] = True
                        success_steps[episode_index] = episode_steps[episode_index]
                        break
                    if episode_steps[episode_index] >= max_episode_steps:
                        break
            print(
                f"episode={episode_index + 1}/{args.num_worlds} "
                f"init={init_state_index} success={bool(episode_success[episode_index])} "
                f"steps={episode_steps[episode_index]}",
                flush=True,
            )
    finally:
        if torque_controller is not None:
            torque_controller.close()
        cpu_env.close()

    torch.cuda.synchronize(torch_device)
    rollout_seconds = time.perf_counter() - rollout_start
    frozen_probe_after = probe_parameter.detach().reshape(-1)[:4096]
    frozen_probe_max_delta = float(
        (frozen_probe_after - frozen_probe_before).abs().max().item()
    )
    if frozen_probe_max_delta != 0.0:
        raise RuntimeError(
            f"frozen policy parameter probe changed by {frozen_probe_max_delta}"
        )
    success_count = int(episode_success.sum())
    summary = {
        "format_version": 2,
        "pipeline": (
            f"frozen_flow_qwen+CPU_MuJoCo_physics+{args.controller}+"
            "CPU_LIBERO_success"
        ),
        "policy_update_mode": "frozen_no_optimizer_no_backward",
        "optimizer_constructed": False,
        "source_checkpoint": str(checkpoint_path),
        "source_checkpoint_sha256": checkpoint_sha256,
        "source_epoch": flow_policy.source_epoch,
        "suite": args.suite,
        "task_id": args.task_id,
        "task_language": task.language,
        "model_xml_sha256": model_xml_sha256,
        "collision_contract": collision_contract,
        "seed": args.seed,
        "model_seed": args.model_seed,
        "num_worlds": args.num_worlds,
        "init_state_bank_size": int(len(inits)),
        "init_state_indices": init_state_indices.tolist(),
        "episode_success": episode_success.tolist(),
        "official_success_by_world": episode_success.tolist(),
        "success_steps": success_steps.tolist(),
        "episode_steps": episode_steps.tolist(),
        "settle_steps": args.settle_steps,
        "max_episode_steps": max_episode_steps,
        "action_horizon": args.action_horizon,
        "inference_steps": args.inference_steps,
        "flow_integration_dtype": args.flow_dtype,
        "policy_noise_mode": args.policy_noise_mode,
        "physics_backend": "cpu",
        "controller": args.controller,
        "observation_backend": args.observation_backend,
        "observation_phase": args.observation_phase,
        "observation_image_transform": flow_policy.image_transform,
        "control_freq": args.control_freq,
        "physics_substeps_per_control": substeps,
        "osc_matrix_damping": args.osc_matrix_damping,
        "nullspace_reference": args.nullspace_reference,
        "initial_pose_reference": args.initial_pose_reference,
        "cuda_graph_requested": False,
        "cuda_graph_captured": False,
        "official_success_checker": "CPU LIBERO _check_success",
        "official_successes": success_count,
        "official_trials": args.num_worlds,
        "official_success_rate": success_count / args.num_worlds,
        "official_success_wilson95": wilson_interval(success_count, args.num_worlds),
        # A sampled success check under-counts transient success, so the rate is
        # a lower bound rather than a measurement. Recorded, because nothing
        # downstream could otherwise tell which of the two it is holding.
        "success_check_exact": success_check_is_exact(args.official_check_interval),
        # Successes latched at step 0: the initial state already satisfied the
        # goal predicate, so the policy did nothing. Derived from success_steps
        # via the predicate rather than a parallel counter -- a counter can drift
        # from the array it is supposed to summarise.
        "settled_successes": sum(
            1 for s in success_steps.tolist()
            if s >= 0 and settled_success_is_not_a_policy_success(s)),
        "inference_chunks": inference_chunks,
        "control_calls": control_calls,
        "active_control_world_steps": control_calls,
        "rollout_seconds": rollout_seconds,
        "observation_image_seconds": image_seconds,
        "end_to_end_active_control_world_steps_per_second": (
            control_calls / max(rollout_seconds, 1e-12)
        ),
        "unstable_worlds": [],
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
    return summary


def main():
    args = parse_args()
    validate_gpu_rollout_contract(args)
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
    if args.physics_backend == "mjwarp" and args.controller != "warp_torque_osc":
        raise ValueError(
            "robosuite_osc_pose is a per-environment CPU controller and cannot "
            "drive batched MJWarp; use --physics_backend cpu for that control rung"
        )
    if args.physics_backend == "cpu" and args.observation_backend != "cpu_mujoco":
        raise ValueError(
            "CPU physics attribution currently requires CPU MuJoCo observations"
        )
    if args.policy_noise_mode == "paired_episode" and args.shared_policy_noise_by_init:
        raise ValueError(
            "--shared_policy_noise_by_init conflicts with paired_episode noise"
        )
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
    # Enable the MJWarp-only vision bypass iff this checkpoint carries one.
    # Whether it actually fires is decided per call via observation_source,
    # so a CPU-image rung is unaffected even with the module loaded.
    if args.policy == "turbovla":
        # TurboVLA has its own protocol (chunk 12, DINOv3+BERT encoders); the
        # shim adapts it to this evaluator without forking the rollout loop.
        # Reported success still comes from LIBERO's CPU _check_success.
        import os as _os
        from mjwarp_turbovla_policy import MJWarpTurboVLAPolicy
        from turbovla_batch_policy import TurboVLABatchPolicy
        from turbovla.evaluation.policy import TurboVLAPolicy

        _assets = args.turbovla_assets
        _dino = _os.path.join(_assets, "dinov3-vitb16-pretrain-lvd1689m")
        _bert = _os.path.join(_assets, "bert-base-uncased")
        for _p in (_dino, _bert, str(checkpoint_path)):
            if not _os.path.exists(_p):
                raise FileNotFoundError(
                    f"TurboVLA asset missing: {_p}\n"
                    f"  contents of {_assets}: {sorted(_os.listdir(_assets)) if _os.path.isdir(_assets) else 'not a directory'}")
        _base = TurboVLAPolicy(
            ckpt_path=str(checkpoint_path),
            dinov3_path=_dino,
            bert_path=_bert,
            precision=args.turbovla_precision,
            verbose=False,
        )
        if args.policy_noise_mode == "paired_episode":
            raise ValueError(
                "--policy_noise_mode paired_episode pairs episodes through the "
                "Flow latent; TurboVLA has no such input, so the pairing would "
                "be reported but not real. Use --policy_noise_mode global_stream.")
        flow_policy = MJWarpTurboVLAPolicy(
            TurboVLABatchPolicy(_base, image_transform=args.turbovla_image_transform),
            device=torch_device,
            compute_dtype=flow_dtype,
            image_transform=args.turbovla_image_transform,
            source_tag=f"turbovla:{_os.path.basename(str(checkpoint_path))}",
            ignore_latent=True,   # safe: paired_episode was rejected above
        )
        flow_policy.eval()
        for parameter in flow_policy.parameters():
            parameter.requires_grad_(False)
        if args.action_horizon != flow_policy.action_horizon:
            raise ValueError(
                "action horizon mismatch: requested "
                f"{args.action_horizon}, TurboVLA protocol uses "
                f"{flow_policy.action_horizon} (pass --action_horizon "
                f"{flow_policy.action_horizon})")
        probe_parameter = next(flow_policy.noise_pred_net.parameters())
        frozen_probe_before = probe_parameter.detach().reshape(-1)[:4096].clone()
        task, inits = load_task_and_inits(args.suite, args.task_id)
    else:
        _bypass_state = torch.load(args.checkpoint, map_location="cpu")
        _has_bypass = "mjwarp_vision_bypass" in _bypass_state
        del _bypass_state
        flow_policy = FlowQwenPolicy(
            checkpoint_path,
            device=torch_device,
            inference_steps=args.inference_steps,
            flow_dtype=flow_dtype,
            image_transform=args.image_transform,
            mjwarp_vision_bypass=_has_bypass,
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

    if args.physics_backend == "cpu":
        try:
            run_cpu_rollout(
                args,
                flow_policy=flow_policy,
                task=task,
                inits=inits,
                model=model,
                model_xml=xml,
                max_episode_steps=max_episode_steps,
                checkpoint_path=checkpoint_path,
                checkpoint_sha256=checkpoint_sha256,
                model_xml_sha256=model_xml_sha256,
                collision_contract=collision_contract,
                torch_device=torch_device,
                probe_parameter=probe_parameter,
                frozen_probe_before=frozen_probe_before,
            )
        finally:
            checker.close()
        return

    # Legacy mode exposes the raw goal-geometry predicate as a cheap candidate
    # gate. LIBERO's CPU checker remains the only source of reported success.
    # The reward is ONLY a cheap candidate gate -- reported success comes from
    # LIBERO's CPU _check_success (see official_success), and reward_fn is passed
    # to WarpVecEnv, whose signature is Optional and whose default is a no-op.
    # Building it unconditionally blocked whole suites for a reason unrelated to
    # adjudication: warp_libero_reward implements exactly one goal predicate
    # (`on` with 3 terms, both resolving to bodies), so libero_object (10/10
    # `In`) and most of libero_goal (region targets like flat_stove_1_cook_region)
    # raised here and could not be evaluated at all.  Degrade to no reward
    # instead, and say so loudly rather than silently.
    try:
        reward_fn = make_libero_reward_fn(
            model,
            args.suite,
            args.task_id,
            reward_mode="legacy",
        )
    except (ValueError, KeyError) as exc:
        print(
            "[reward] no geometric gate for %s/task%d: %s" % (args.suite, args.task_id, exc),
            flush=True,
        )
        print(
            "[reward] continuing WITHOUT it -- reported success is unaffected; "
            "CPU LIBERO _check_success is the only source.",
            flush=True,
        )
        reward_fn = None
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
                if args.observation_phase == "fresh":
                    # step2 leaves derived fields at the pre-integration (STALE)
                    # phase. An explicit forward refreshes them without moving state.
                    mjw.forward(env._m, env._d)
                image_start = time.perf_counter()
                if args.observation_backend == "mjwarp":
                    main_image, wrist_image = observation.images()
                elif args.observation_backend == "cpu_mujoco":
                    cpu_image_start = time.perf_counter()
                    main_image, wrist_image = cpu_observation.images(
                        env, phase=args.observation_phase
                    )
                    cpu_image_seconds += time.perf_counter() - cpu_image_start
                else:
                    main_image, wrist_image = observation.images()
                    cpu_image_start = time.perf_counter()
                    cpu_main, cpu_wrist = cpu_observation.images(
                        env, phase=args.observation_phase
                    )
                    cpu_image_seconds += time.perf_counter() - cpu_image_start
                    if args.observation_backend == "cpu_main":
                        main_image = pretransform_cpu_image(cpu_main)
                    else:
                        wrist_image = pretransform_cpu_image(cpu_wrist)
                observation_image_seconds += time.perf_counter() - image_start
                proprio = observation.proprio()
                condition = flow_policy.encode_observation(
                    main_image, wrist_image, proprio, task.language,
                    observation_source=(
                        "mjwarp" if args.observation_backend == "mjwarp"
                        else "cpu"),
                )
                if args.policy_noise_mode == "paired_episode":
                    latent = paired_policy_latent(
                        flow_policy,
                        seed=args.seed,
                        episode_indices=np.arange(args.num_worlds),
                        init_state_indices=init_state_indices,
                        chunk_index=inference_chunks,
                        torch_device=torch_device,
                    )
                else:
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
            "format_version": 2,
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
            "episode_success": successes.tolist(),
            "shared_policy_noise_by_init": args.shared_policy_noise_by_init,
            "policy_noise_mode": args.policy_noise_mode,
            "settle_steps": args.settle_steps,
            "max_episode_steps": max_episode_steps,
            "action_horizon": args.action_horizon,
            "inference_steps": args.inference_steps,
            "flow_integration_dtype": args.flow_dtype,
            "physics_backend": args.physics_backend,
            "controller": args.controller,
            "observation_backend": args.observation_backend,
            "observation_phase": args.observation_phase,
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
            "gpu_rollout_contract": {
                "required": args.require_gpu_rollout_contract,
                "passed": (
                    args.physics_backend == "mjwarp"
                    and args.controller == "warp_torque_osc"
                    and args.observation_backend == "mjwarp"
                    and str(args.device).startswith("cuda")
                ),
                "physics": "MJWarp CUDA",
                "controller": "WarpTorqueOSC CUDA",
                "policy_images": "MJWarp CUDA renderer",
                "cpu_mujoco_role": "read_only_official_success_checker",
            },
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
