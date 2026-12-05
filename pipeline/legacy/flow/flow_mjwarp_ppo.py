#!/usr/bin/env python3
"""PPO fine-tuning of the flow UNet with GPU-parallel MJWarp rollouts."""
from __future__ import annotations

import argparse
from collections import deque
import copy
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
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
from warp_libero_reward import make_libero_reward_fn
from warp_torque_osc import WarpTorqueOSC
from warp_vec_env import (
    MJWARP_COMPATIBILITY_MODES,
    WarpVecEnv,
    libero_model_and_inits,
)


def layer_init(layer, std=math.sqrt(2.0)):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class FlowActorCritic(nn.Module):
    """Flow UNet actor plus a condition-value critic and chunk exploration."""

    def __init__(
        self,
        flow_policy,
        init_logstd=-2.5,
        critic_hidden=512,
        action_mean_eps=1e-6,
    ):
        super().__init__()
        if not 0.0 < action_mean_eps < 0.5:
            raise ValueError("action_mean_eps must be in (0, 0.5)")
        self.flow_policy = flow_policy
        self.action_mean_eps = float(action_mean_eps)
        self.actor_logstd = nn.Parameter(
            torch.full(
                (1, flow_policy.action_horizon, flow_policy.action_dim),
                float(init_logstd),
                dtype=torch.float32,
                device=flow_policy.device_ref,
            )
        )
        self.critic = nn.Sequential(
            layer_init(nn.Linear(flow_policy.condition_dim, critic_hidden)),
            nn.Tanh(),
            layer_init(nn.Linear(critic_hidden, critic_hidden)),
            nn.Tanh(),
            layer_init(nn.Linear(critic_hidden, 1), std=1.0),
        ).to(flow_policy.device_ref)

    def value(self, condition):
        return self.critic(condition.float()).squeeze(-1)

    def distribution(self, mean):
        logstd = self.actor_logstd.clamp(-5.0, 1.0)
        bounded_mean = mean.float().clamp(
            -1.0 + self.action_mean_eps, 1.0 - self.action_mean_eps
        )
        pre_tanh_mean = torch.atanh(bounded_mean)
        return torch.distributions.Normal(
            pre_tanh_mean, logstd.exp().expand_as(pre_tanh_mean)
        )

    @staticmethod
    def squashed_log_prob(distribution, pre_tanh_action):
        # Stable log(1 - tanh(x)^2), including actions close to +/-1.
        log_jacobian = 2.0 * (
            math.log(2.0)
            - pre_tanh_action
            - torch.nn.functional.softplus(-2.0 * pre_tanh_action)
        )
        return distribution.log_prob(pre_tanh_action) - log_jacobian

    def rollout(self, condition, latent):
        with torch.inference_mode():
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                mean = self.flow_policy.action_chunk(condition, latent=latent)
            distribution = self.distribution(mean)
            pre_tanh_action = distribution.sample()
            action = torch.tanh(pre_tanh_action)
            step_logprob = self.squashed_log_prob(
                distribution, pre_tanh_action
            ).sum(dim=2)
            value = self.value(condition)
        return action, pre_tanh_action, step_logprob, value

    def evaluate(self, condition, latent, pre_tanh_action, gradient_checkpointing=True):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            mean = self.flow_policy.action_chunk(
                condition,
                latent=latent,
                gradient_checkpointing=gradient_checkpointing,
            )
        distribution = self.distribution(mean)
        step_logprob = self.squashed_log_prob(
            distribution, pre_tanh_action.float()
        ).sum(dim=2)
        entropy_pre_tanh = distribution.rsample()
        step_entropy = -self.squashed_log_prob(
            distribution, entropy_pre_tanh
        ).sum(dim=2)
        return step_logprob, step_entropy, self.value(condition)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--flow_root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--task_id", type=int, default=0)
    parser.add_argument("--num_worlds", type=int, default=16)
    parser.add_argument("--macro_rollout_len", type=int, default=2)
    parser.add_argument("--action_horizon", type=int, default=8)
    parser.add_argument("--max_episode_steps", type=int, default=220)
    parser.add_argument(
        "--settle_steps",
        type=int,
        default=0,
        help="zero-action settling controls applied once after the full startup reset",
    )
    parser.add_argument("--control_freq", type=float, default=20.0)
    parser.add_argument("--iters", type=int, default=2)
    parser.add_argument("--ppo_epochs", type=int, default=1)
    parser.add_argument("--minibatches", type=int, default=2)
    parser.add_argument("--critic_warmup_iters", type=int, default=0)
    parser.add_argument("--inference_steps", type=int, default=16)
    parser.add_argument(
        "--flow_integration_dtype",
        choices=("bfloat16", "float32"),
        default="bfloat16",
    )
    parser.add_argument("--flow_lr", type=float, default=1e-6)
    parser.add_argument("--critic_lr", type=float, default=3e-4)
    parser.add_argument("--logstd_lr", type=float, default=1e-4)
    parser.add_argument("--init_logstd", type=float, default=-2.5)
    parser.add_argument("--action_mean_eps", type=float, default=1e-6)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae_lambda", type=float, default=0.95)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--target_kl", type=float, default=0.02)
    parser.add_argument("--kl_probe_size", type=int, default=0)
    parser.add_argument("--no_kl_rollback", action="store_true")
    parser.add_argument("--vf_coef", type=float, default=0.5)
    parser.add_argument("--ent_coef", type=float, default=0.0)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--con", type=int, default=1024)
    parser.add_argument("--jac", type=int, default=1600)
    parser.add_argument("--solver_iterations", type=int)
    parser.add_argument("--ls_iterations", type=int)
    parser.add_argument("--osc_matrix_damping", type=float, default=0.0)
    parser.add_argument("--model_seed", type=int, default=0)
    parser.add_argument(
        "--nullspace_reference",
        choices=("current_state", "cpu_robosuite"),
        default="current_state",
    )
    parser.add_argument(
        "--initial_pose_reference",
        choices=("current_state", "cpu_robosuite"),
        default="current_state",
    )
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
    parser.add_argument("--cuda_graph", action="store_true")
    parser.add_argument("--save", default=None)
    parser.add_argument("--save_every", type=int, default=1)
    parser.add_argument("--keep_every", type=int, default=0)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fail_on_unstable", action="store_true")
    parser.add_argument("--disable_gradient_checkpointing", action="store_true")
    return parser.parse_args()


def atomic_torch_save(payload, path):
    temporary = path + ".tmp"
    torch.save(payload, temporary)
    os.replace(temporary, path)


def robosuite_controller_references(task, control_freq, model_seed):
    """Read the official LIBERO OSC reset references from a throwaway CPU env."""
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
    try:
        checker.seed(model_seed)
        checker.reset()
        controller = checker.env.robots[0].controller
        return (
            np.asarray(controller.initial_joint, dtype=np.float32).copy(),
            np.asarray(controller.initial_ee_pos, dtype=np.float32).copy(),
            np.asarray(controller.initial_ee_ori_mat, dtype=np.float32).copy(),
        )
    finally:
        checker.close()


def main():
    args = parse_args()
    if args.action_horizon != 8:
        raise ValueError("cp100 contract requires --action_horizon 8")
    if args.num_worlds < 1 or args.macro_rollout_len < 1 or args.iters < 1:
        raise ValueError("world, rollout, and iteration counts must be positive")
    if args.settle_steps < 0:
        raise ValueError("--settle_steps must be nonnegative")
    if args.minibatches < 1 or args.ppo_epochs < 1:
        raise ValueError("PPO epoch/minibatch counts must be positive")
    if args.critic_warmup_iters < 0:
        raise ValueError("--critic_warmup_iters must be nonnegative")
    if args.target_kl < 0:
        raise ValueError("target_kl must be nonnegative (zero disables the guard)")
    if not 0.0 < args.action_mean_eps < 0.5:
        raise ValueError("--action_mean_eps must be in (0, 0.5)")
    if args.kl_probe_size < 0:
        raise ValueError("kl_probe_size must be nonnegative (zero uses the full batch)")
    if args.osc_matrix_damping < 0:
        raise ValueError("osc_matrix_damping must be nonnegative")
    if args.model_seed < 0:
        raise ValueError("--model_seed must be nonnegative")
    if args.solver_iterations is not None and args.solver_iterations < 1:
        raise ValueError("--solver_iterations must be positive")
    if args.ls_iterations is not None and args.ls_iterations < 1:
        raise ValueError("--ls_iterations must be positive")
    if args.save_every < 0 or args.keep_every < 0:
        raise ValueError("save intervals must be nonnegative")
    if bool(args.coacd_output) != bool(args.coacd_bodies):
        raise ValueError("--coacd_output and --coacd_bodies must be provided together")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    wp.set_device(args.device)
    torch_device = torch.device(wp.device_to_torch(wp.get_device()))
    if torch_device.type != "cuda":
        raise RuntimeError("flow-MJWarp training requires a CUDA Warp device")
    torch.cuda.set_device(torch_device)

    flow_root = os.path.abspath(os.path.expanduser(args.flow_root))
    flow_examples = os.path.join(flow_root, "examples")
    if not os.path.isfile(os.path.join(flow_examples, "mjwarp_flow_policy.py")):
        raise FileNotFoundError(f"invalid --flow_root: {flow_root}")
    sys.path.insert(0, flow_examples)
    from mjwarp_flow_policy import FlowQwenPolicy

    flow_integration_dtype = {
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[args.flow_integration_dtype]
    flow_policy = FlowQwenPolicy(
        args.checkpoint,
        device=torch_device,
        inference_steps=args.inference_steps,
        flow_dtype=torch.float32,
        integration_dtype=flow_integration_dtype,
    )
    actor_critic = FlowActorCritic(
        flow_policy,
        init_logstd=args.init_logstd,
        action_mean_eps=args.action_mean_eps,
    ).to(torch_device)
    flow_parameters = flow_policy.trainable_flow_parameters()
    policy_parameters = [*flow_parameters, actor_critic.actor_logstd]
    optimizer = torch.optim.AdamW(
        [
            {
                "params": flow_parameters,
                "lr": args.flow_lr,
                "weight_decay": 1e-6,
                "name": "flow_unet",
            },
            {
                "params": actor_critic.critic.parameters(),
                "lr": args.critic_lr,
                "weight_decay": 0.0,
                "name": "critic",
            },
            {
                "params": [actor_critic.actor_logstd],
                "lr": args.logstd_lr,
                "weight_decay": 0.0,
                "name": "chunk_logstd",
            },
        ],
        eps=1e-5,
    )

    def snapshot_policy_optimizer_state():
        snapshot = []
        for parameter in policy_parameters:
            optimizer_state = optimizer.state.get(parameter)
            state_copy = None
            if optimizer_state is not None:
                state_copy = {
                    key: value.detach().clone()
                    if torch.is_tensor(value)
                    else copy.deepcopy(value)
                    for key, value in optimizer_state.items()
                }
            snapshot.append((parameter, parameter.detach().clone(), state_copy))
        return snapshot

    @torch.no_grad()
    def restore_policy_optimizer_state(snapshot):
        for parameter, value, state_copy in snapshot:
            parameter.copy_(value)
            if state_copy is None:
                optimizer.state.pop(parameter, None)
            else:
                optimizer_state = optimizer.state[parameter]
                optimizer_state.clear()
                optimizer_state.update(state_copy)

    model, inits, task, xml = libero_model_and_inits(
        args.suite, args.task_id, model_seed=args.model_seed
    )
    collision_contract = {"variant": "original"}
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
        collision_contract = {
            "variant": "coacd",
            "asset": coacd_stats["coacd_asset"],
            "index_sha256": coacd_stats["coacd_index_sha256"],
            "body_names": coacd_stats["body_names"],
            "part_count": coacd_stats["part_count"],
            "part_translation": coacd_stats["part_translation"],
        }
        print(f"CoACD runtime candidate: {coacd_stats}")
    reward_fn = make_libero_reward_fn(
        model,
        args.suite,
        args.task_id,
        reward_mode="staged",
        success_bonus=1.0,
        w_reach=1.0,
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
    env.reset(randomize=True)
    observation = WarpFlowObservation(env, resolution=256)
    controller = WarpTorqueOSC(env, matrix_damping=args.osc_matrix_damping)
    robosuite_nullspace_qpos = None
    robosuite_initial_eef_position = None
    robosuite_initial_eef_rotation = None
    if (
        args.nullspace_reference == "cpu_robosuite"
        or args.initial_pose_reference == "cpu_robosuite"
    ):
        (
            robosuite_nullspace_qpos,
            robosuite_initial_eef_position,
            robosuite_initial_eef_rotation,
        ) = robosuite_controller_references(
            task, args.control_freq, args.model_seed
        )
        if robosuite_nullspace_qpos.shape != (len(controller.arm_qpos_ids),):
            raise RuntimeError(
                "CPU and MJWarp arm joint counts differ: "
                f"{robosuite_nullspace_qpos.shape} versus "
                f"({len(controller.arm_qpos_ids)},)"
            )
    controller.reset(
        nullspace_reference=(
            robosuite_nullspace_qpos
            if args.nullspace_reference == "cpu_robosuite"
            else None
        )
    )
    pose_reference_pending = np.zeros(args.num_worlds, dtype=bool)
    if args.initial_pose_reference == "cpu_robosuite":
        pose_reference_pending[:] = True

    def apply_pending_pose_references():
        pending_ids = np.flatnonzero(pose_reference_pending)
        if pending_ids.size:
            controller.set_next_pose_reference(
                robosuite_initial_eef_position,
                robosuite_initial_eef_rotation,
                indices=pending_ids,
            )
            pose_reference_pending[pending_ids] = False

    if args.settle_steps:
        settle_action = torch.zeros(
            (args.num_worlds, 7), dtype=torch.float32, device=torch_device
        )
        settle_action[:, -1] = -1.0
        for _ in range(args.settle_steps):
            apply_pending_pose_references()
            env.step_with_split_controller(
                settle_action, controller, return_obs=False
            )
        reward_fn.reset(env)
        if args.cuda_graph and (
            env._split_step1_graph is None or env._split_step2_graph is None
        ):
            raise RuntimeError(
                "requested split-step CUDA Graph was not captured during settle"
            )

    episode_steps = np.zeros(args.num_worlds, dtype=np.int64)
    episode_returns = np.zeros(args.num_worlds, dtype=np.float64)
    recent_successes = deque(maxlen=1000)
    recent_returns = deque(maxlen=1000)
    total_completed = 0
    total_successes = 0
    start_iter = 0
    metrics_file = None
    initial_probe = next(flow_policy.noise_pred_net.parameters()).detach().float().clone()

    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        if checkpoint.get("format_version") != 2:
            raise ValueError("unsupported flow-MJWarp checkpoint format")
        if checkpoint.get("action_distribution") != "tanh_squashed_normal":
            raise ValueError("checkpoint action distribution is incompatible")
        saved_collision_contract = checkpoint.get(
            "collision_contract", {"variant": "original"}
        )
        if saved_collision_contract != collision_contract:
            raise ValueError(
                "resume collision contract mismatch: "
                f"{saved_collision_contract!r} != {collision_contract!r}"
            )
        saved_args = checkpoint.get("args", {})
        for key in (
            "suite",
            "task_id",
            "num_worlds",
            "macro_rollout_len",
            "action_horizon",
            "max_episode_steps",
            "control_freq",
            "ppo_epochs",
            "minibatches",
            "inference_steps",
            "flow_lr",
            "critic_lr",
            "logstd_lr",
            "init_logstd",
            "gamma",
            "gae_lambda",
            "clip",
            "target_kl",
            "vf_coef",
            "ent_coef",
            "max_grad_norm",
            "con",
            "jac",
        ):
            if saved_args.get(key) != getattr(args, key):
                raise ValueError(
                    f"resume mismatch {key}: {saved_args.get(key)!r} != {getattr(args, key)!r}"
                )
        saved_cuda_graph = bool(saved_args.get("cuda_graph", False))
        if saved_cuda_graph != args.cuda_graph:
            raise ValueError(
                f"resume mismatch cuda_graph: {saved_cuda_graph!r} != {args.cuda_graph!r}"
            )
        saved_damping = float(saved_args.get("osc_matrix_damping", 0.0))
        if saved_damping != args.osc_matrix_damping:
            raise ValueError(
                "resume mismatch osc_matrix_damping: "
                f"{saved_damping!r} != {args.osc_matrix_damping!r}"
            )
        saved_no_rollback = bool(saved_args.get("no_kl_rollback", True))
        if saved_no_rollback != args.no_kl_rollback:
            raise ValueError(
                "resume mismatch no_kl_rollback: "
                f"{saved_no_rollback!r} != {args.no_kl_rollback!r}"
            )
        saved_probe_size = int(saved_args.get("kl_probe_size", 0))
        if saved_probe_size != args.kl_probe_size:
            raise ValueError(
                "resume mismatch kl_probe_size: "
                f"{saved_probe_size!r} != {args.kl_probe_size!r}"
            )
        legacy_protocol_defaults = {
            "action_mean_eps": 1e-6,
            "flow_integration_dtype": "float32",
            "critic_warmup_iters": 0,
            "settle_steps": 0,
            "solver_iterations": None,
            "ls_iterations": None,
            "model_seed": 0,
            "nullspace_reference": "current_state",
            "initial_pose_reference": "current_state",
            "mjwarp_compatibility": "strict",
        }
        for key, legacy_default in legacy_protocol_defaults.items():
            saved_value = saved_args.get(key, legacy_default)
            if saved_value != getattr(args, key):
                raise ValueError(
                    f"resume mismatch {key}: "
                    f"{saved_value!r} != {getattr(args, key)!r}"
                )
        flow_policy.noise_pred_net.load_state_dict(checkpoint["flow_unet"])
        actor_critic.critic.load_state_dict(checkpoint["critic"])
        actor_critic.actor_logstd.data.copy_(checkpoint["actor_logstd"].to(torch_device))
        optimizer.load_state_dict(checkpoint["optimizer"])
        env.set_state(checkpoint["env_qpos"], checkpoint["env_qvel"])
        reward_fn.load_state_dict(checkpoint["reward_state"])
        controller._initial_arm_qpos.copy_(
            checkpoint["controller_initial_arm_qpos"].to(torch_device)
        )
        controller._gripper_command.copy_(
            checkpoint["controller_gripper_command"].to(torch_device)
        )
        saved_pose_pending = np.asarray(
            checkpoint.get(
                "controller_pose_reference_pending",
                np.zeros(args.num_worlds, dtype=bool),
            ),
            dtype=bool,
        )
        if saved_pose_pending.shape != (args.num_worlds,):
            raise ValueError(
                "resume controller pose-reference shape mismatch: "
                f"{saved_pose_pending.shape} != ({args.num_worlds},)"
            )
        pose_reference_pending[:] = saved_pose_pending
        episode_steps[:] = checkpoint["episode_steps"]
        episode_returns[:] = checkpoint["episode_returns"]
        recent_successes.extend(checkpoint.get("recent_successes", []))
        recent_returns.extend(checkpoint.get("recent_returns", []))
        total_completed = int(checkpoint.get("total_completed", 0))
        total_successes = int(checkpoint.get("total_successes", 0))
        env._rng.bit_generator.state = checkpoint["env_rng_state"]
        np.random.set_state(checkpoint["numpy_rng_state"])
        torch.set_rng_state(checkpoint["torch_rng_state"])
        torch.cuda.set_rng_state(checkpoint["cuda_rng_state"], device=torch_device)
        start_iter = int(checkpoint["iter"]) + 1
        initial_probe = next(flow_policy.noise_pred_net.parameters()).detach().float().clone()
        print(f"resumed {args.resume} at iter {start_iter}")

    if args.save:
        os.makedirs(args.save, exist_ok=True)
        metrics_file = open(
            os.path.join(args.save, "metrics.jsonl"), "a", buffering=1
        )

    def encode_current_observation():
        main_image, wrist_image = observation.images()
        proprio = observation.proprio()
        return flow_policy.encode_observation(
            main_image, wrist_image, proprio, task.language
        )

    def checkpoint_payload(iteration):
        state = env.observe(to_host=True)
        return {
            "format_version": 2,
            "action_distribution": "tanh_squashed_normal",
            "collision_contract": collision_contract,
            "iter": iteration,
            "args": vars(args),
            "source_checkpoint": flow_policy.checkpoint_path,
            "source_epoch": flow_policy.source_epoch,
            "flow_unet": flow_policy.noise_pred_net.state_dict(),
            "critic": actor_critic.critic.state_dict(),
            "actor_logstd": actor_critic.actor_logstd.detach().cpu(),
            "optimizer": optimizer.state_dict(),
            "env_qpos": state["qpos"],
            "env_qvel": state["qvel"],
            "reward_state": reward_fn.state_dict(),
            "controller_initial_arm_qpos": controller._initial_arm_qpos.detach().cpu(),
            "controller_gripper_command": controller._gripper_command.detach().cpu(),
            "controller_pose_reference_pending": pose_reference_pending.copy(),
            "cpu_robosuite_nullspace_qpos": (
                None
                if robosuite_nullspace_qpos is None
                else robosuite_nullspace_qpos.copy()
            ),
            "cpu_robosuite_initial_eef_position": (
                None
                if robosuite_initial_eef_position is None
                else robosuite_initial_eef_position.copy()
            ),
            "cpu_robosuite_initial_eef_rotation": (
                None
                if robosuite_initial_eef_rotation is None
                else robosuite_initial_eef_rotation.copy()
            ),
            "episode_steps": episode_steps.copy(),
            "episode_returns": episode_returns.copy(),
            "recent_successes": list(recent_successes),
            "recent_returns": list(recent_returns),
            "total_completed": total_completed,
            "total_successes": total_successes,
            "env_rng_state": env._rng.bit_generator.state,
            "numpy_rng_state": np.random.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state(torch_device).cpu(),
        }

    print(f"task: {task.language}")
    print(
        "pipeline=flow_qwen_unet_actor+MJWarp_rollout "
        f"source_epoch={flow_policy.source_epoch} mjwarp_device={env._d.qpos.device} "
        f"torch_device={torch_device} worlds={args.num_worlds} "
        f"macro_rollout={args.macro_rollout_len} chunk={args.action_horizon} "
        f"substeps={substeps} inference_steps={args.inference_steps} "
        f"flow_integration_dtype={args.flow_integration_dtype} "
        f"action_mean_eps={args.action_mean_eps:g} "
        f"cuda_graph_requested={args.cuda_graph} "
        f"collision_variant={collision_contract['variant']} "
        f"osc_matrix_damping={args.osc_matrix_damping:g} "
        f"solver={model.opt.iterations}/{model.opt.ls_iterations} "
        f"settle_steps={args.settle_steps} "
        f"references={args.nullspace_reference}/{args.initial_pose_reference} "
        f"mjwarp_compatibility={env.mjwarp_compatibility['mode']}"
    )
    print(
        f"optimizer_flow_params={sum(p.numel() for p in flow_parameters)} "
        f"critic_params={sum(p.numel() for p in actor_critic.critic.parameters())} "
        f"frozen_vision={not any(p.requires_grad for p in flow_policy.vision_encoder.parameters())} "
        f"frozen_text={not any(p.requires_grad for p in flow_policy.text_encoder.parameters())}"
    )

    N = args.num_worlds
    H = args.macro_rollout_len
    batch_size = N * H
    if batch_size % args.minibatches:
        raise ValueError("num_worlds*macro_rollout_len must divide by minibatches")
    minibatch_size = batch_size // args.minibatches
    gradient_checkpointing = not args.disable_gradient_checkpointing

    try:
        for iteration in range(start_iter, args.iters):
            iteration_start = time.perf_counter()
            critic_warmup = iteration < args.critic_warmup_iters
            actor_critic.eval()
            conditions = []
            latents = []
            pre_tanh_actions = []
            action_masks = []
            old_logprobs = []
            values = []
            rewards = []
            continuation_discounts = []
            trace_discounts = []
            unstable_worlds = 0
            completed_this_iter = 0
            success_this_iter = 0

            for _macro_index in range(H):
                apply_pending_pose_references()
                # Clone outside inference_mode so PPO backward can safely save it.
                condition = encode_current_observation().clone()
                latent = torch.rand(
                    (N, flow_policy.pred_horizon, flow_policy.action_dim),
                    dtype=flow_policy.compute_dtype,
                    device=torch_device,
                )
                action_chunk, pre_tanh_action, step_logprob, value = actor_critic.rollout(
                    condition, latent
                )
                conditions.append(condition.detach())
                latents.append(latent.detach())
                pre_tanh_actions.append(pre_tanh_action.detach().clone())
                values.append(value.detach())

                macro_reward = np.zeros(N, dtype=np.float32)
                active = np.ones(N, dtype=bool)
                terminal = np.zeros(N, dtype=bool)
                executed = np.zeros(N, dtype=np.int64)
                action_mask = torch.zeros(
                    (N, args.action_horizon), dtype=torch.float32, device=torch_device
                )
                for action_index in range(args.action_horizon):
                    action_mask[:, action_index] = torch.as_tensor(
                        active, dtype=torch.float32, device=torch_device
                    )
                    action = action_chunk[:, action_index].float()
                    if not active.all():
                        inactive = torch.as_tensor(
                            ~active, dtype=torch.bool, device=torch_device
                        )
                        action = action.clone()
                        action[inactive] = 0.0
                    _, reward, success, _ = env.step_with_split_controller(
                        action, controller, return_obs=False
                    )
                    if (
                        args.cuda_graph
                        and _macro_index == 0
                        and action_index >= 1
                        and (
                            env._split_step1_graph is None
                            or env._split_step2_graph is None
                        )
                    ):
                        raise RuntimeError(
                            "requested split-step CUDA graph was not captured: "
                            f"{env._split_graph_capture_error}"
                        )
                    reward = np.asarray(reward, dtype=np.float32)
                    reward_finite = np.isfinite(reward)
                    state = env.as_torch()
                    finite_state = (
                        torch.isfinite(state["qpos"]).all(dim=1)
                        & torch.isfinite(state["qvel"]).all(dim=1)
                    ).detach().cpu().numpy()
                    bad = active & (~reward_finite | ~finite_state)
                    unstable_worlds += int(bad.sum())
                    if args.fail_on_unstable and bad.any():
                        bad_ids = np.flatnonzero(bad)
                        overflow = (
                            env._d.overflow.numpy().copy()
                            if hasattr(env._d, "overflow")
                            else np.zeros(N, dtype=np.int32)
                        )
                        ctrl = state["ctrl"].detach().cpu().numpy().copy()
                        qpos = state["qpos"].detach().cpu().numpy().copy()
                        qvel = state["qvel"].detach().cpu().numpy().copy()
                        if args.save:
                            np.savez_compressed(
                                os.path.join(
                                    args.save,
                                    f"unstable_iter{iteration:06d}_macro{_macro_index}_action{action_index}.npz",
                                ),
                                bad_worlds=bad_ids,
                                action=action.detach().cpu().numpy(),
                                reward=reward,
                                success=np.asarray(success, dtype=bool),
                                qpos=qpos,
                                qvel=qvel,
                                ctrl=ctrl,
                                overflow=overflow,
                                episode_steps=episode_steps,
                            )
                        bad_ctrl = ctrl[bad_ids]
                        raise RuntimeError(
                            f"unstable flow-MJWarp rollout at iter={iteration} "
                            f"macro={_macro_index} action={action_index} worlds={bad_ids.tolist()} "
                            f"overflow={overflow[bad_ids].tolist()} "
                            f"qpos_finite={np.isfinite(qpos[bad_ids]).all(axis=1).tolist()} "
                            f"qvel_finite={np.isfinite(qvel[bad_ids]).all(axis=1).tolist()} "
                            f"ctrl_finite={np.isfinite(bad_ctrl).all(axis=1).tolist()} "
                            f"ctrl_absmax={np.nanmax(np.abs(bad_ctrl), axis=1).tolist()}"
                        )
                    safe_reward = np.nan_to_num(
                        reward, nan=0.0, posinf=0.0, neginf=0.0
                    )
                    macro_reward[active] += (
                        args.gamma ** executed[active]
                    ) * safe_reward[active]
                    episode_returns[active] += safe_reward[active]
                    episode_steps[active] += 1
                    executed[active] += 1
                    timeout = episode_steps >= args.max_episode_steps
                    newly_terminal = active & (
                        np.asarray(success, dtype=bool) | timeout | bad
                    )
                    for world_id in np.flatnonzero(newly_terminal):
                        succeeded = bool(success[world_id]) and not bool(bad[world_id])
                        recent_successes.append(float(succeeded))
                        recent_returns.append(float(episode_returns[world_id]))
                        total_completed += 1
                        completed_this_iter += 1
                        if succeeded:
                            total_successes += 1
                            success_this_iter += 1
                    terminal |= newly_terminal
                    active &= ~newly_terminal

                action_masks.append(action_mask)
                old_logprobs.append(
                    (step_logprob.detach().clone() * action_mask).sum(dim=1)
                )

                continuation = np.where(
                    terminal, 0.0, args.gamma ** executed
                ).astype(np.float32)
                trace = np.where(
                    terminal,
                    0.0,
                    (args.gamma * args.gae_lambda) ** executed,
                ).astype(np.float32)
                rewards.append(torch.as_tensor(macro_reward, device=torch_device))
                continuation_discounts.append(
                    torch.as_tensor(continuation, device=torch_device)
                )
                trace_discounts.append(torch.as_tensor(trace, device=torch_device))

                reset_ids = np.flatnonzero(terminal)
                if reset_ids.size:
                    env.reset_worlds(reset_ids)
                    controller.reset(
                        reset_ids,
                        nullspace_reference=(
                            robosuite_nullspace_qpos
                            if args.nullspace_reference == "cpu_robosuite"
                            else None
                        ),
                    )
                    if args.initial_pose_reference == "cpu_robosuite":
                        pose_reference_pending[reset_ids] = True
                    episode_steps[reset_ids] = 0
                    episode_returns[reset_ids] = 0.0

            with torch.inference_mode():
                next_condition = encode_current_observation()
                next_value = actor_critic.value(next_condition)
            value_tensor = torch.stack(values)
            reward_tensor = torch.stack(rewards)
            continuation_tensor = torch.stack(continuation_discounts)
            trace_tensor = torch.stack(trace_discounts)
            advantages = torch.zeros_like(reward_tensor)
            gae = torch.zeros(N, device=torch_device)
            for macro_index in reversed(range(H)):
                future_value = (
                    next_value
                    if macro_index == H - 1
                    else value_tensor[macro_index + 1]
                )
                delta = (
                    reward_tensor[macro_index]
                    + continuation_tensor[macro_index] * future_value
                    - value_tensor[macro_index]
                )
                gae = delta + trace_tensor[macro_index] * gae
                advantages[macro_index] = gae
            returns = advantages + value_tensor

            flat_condition = torch.stack(conditions).reshape(
                batch_size, flow_policy.condition_dim
            )
            flat_latent = torch.stack(latents).reshape(
                batch_size, flow_policy.pred_horizon, flow_policy.action_dim
            )
            flat_pre_tanh_action = torch.stack(pre_tanh_actions).reshape(
                batch_size, args.action_horizon, flow_policy.action_dim
            )
            flat_action_mask = torch.stack(action_masks).reshape(
                batch_size, args.action_horizon
            )
            flat_old_logprob = torch.stack(old_logprobs).reshape(batch_size)
            flat_value = value_tensor.reshape(batch_size)
            flat_advantage = advantages.reshape(batch_size)
            flat_return = returns.reshape(batch_size)

            def explained_variance(prediction, target):
                target_variance = torch.var(target, unbiased=False)
                if target_variance <= 1e-12:
                    return 0.0
                residual_variance = torch.var(
                    target - prediction, unbiased=False
                )
                return float((1.0 - residual_variance / target_variance).item())

            critic_explained_variance_before = explained_variance(
                flat_value, flat_return
            )
            flat_advantage = (
                flat_advantage - flat_advantage.mean()
            ) / (flat_advantage.std(unbiased=False) + 1e-8)

            actor_critic.train()
            indices = torch.randperm(batch_size, device=torch_device)
            policy_losses = []
            value_losses = []
            entropy_values = []
            gradient_norms = []
            approx_kls = []
            post_update_kls = []
            updates_completed = 0
            policy_updates_completed = 0
            policy_updates_rejected = 0
            kl_early_stop = False
            probe_size = batch_size if args.kl_probe_size == 0 else min(
                args.kl_probe_size, batch_size
            )
            if probe_size % N:
                raise ValueError(
                    "kl_probe_size must be zero or resolve to a multiple of "
                    f"num_worlds={N}; got {probe_size}"
                )
            probe_macro_count = probe_size // N
            probe_macro_start = iteration % H
            probe_indices = torch.cat(
                [
                    torch.arange(
                        ((probe_macro_start + offset) % H) * N,
                        ((probe_macro_start + offset) % H + 1) * N,
                        device=torch_device,
                    )
                    for offset in range(probe_macro_count)
                ]
            )
            for _epoch in range(args.ppo_epochs):
                for start in range(0, batch_size, minibatch_size):
                    mb = indices[start : start + minibatch_size]
                    step_logprob, step_entropy, new_value = actor_critic.evaluate(
                        flat_condition[mb],
                        flat_latent[mb],
                        flat_pre_tanh_action[mb],
                        gradient_checkpointing=gradient_checkpointing,
                    )
                    new_logprob = (
                        step_logprob * flat_action_mask[mb]
                    ).sum(dim=1)
                    entropy = (step_entropy * flat_action_mask[mb]).sum(dim=1)
                    logratio = new_logprob - flat_old_logprob[mb]
                    ratio = logratio.exp()
                    unclipped = -flat_advantage[mb] * ratio
                    clipped = -flat_advantage[mb] * ratio.clamp(
                        1.0 - args.clip, 1.0 + args.clip
                    )
                    policy_loss = torch.maximum(unclipped, clipped).mean()
                    value_loss = 0.5 * (new_value - flat_return[mb]).square().mean()
                    entropy_mean = entropy.mean()
                    approx_kl = ((ratio - 1.0) - logratio).mean()
                    approx_kls.append(float(approx_kl.detach()))
                    if (
                        not critic_warmup
                        and args.target_kl
                        and approx_kl.detach() > args.target_kl
                    ):
                        kl_early_stop = True
                        break
                    if critic_warmup:
                        loss = args.vf_coef * value_loss
                    else:
                        loss = (
                            policy_loss
                            + args.vf_coef * value_loss
                            - args.ent_coef * entropy_mean
                        )
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    grad_norm = nn.utils.clip_grad_norm_(
                        [
                            *flow_parameters,
                            *actor_critic.critic.parameters(),
                            actor_critic.actor_logstd,
                        ],
                        args.max_grad_norm,
                    )
                    if not torch.isfinite(grad_norm):
                        raise RuntimeError("non-finite flow PPO gradient norm")
                    rollback_snapshot = None
                    if (
                        not critic_warmup
                        and args.target_kl
                        and not args.no_kl_rollback
                    ):
                        rollback_snapshot = snapshot_policy_optimizer_state()
                    optimizer.step()
                    updates_completed += 1
                    post_update_kl_value = 0.0
                    if critic_warmup:
                        pass
                    elif args.target_kl and not args.no_kl_rollback:
                        with torch.no_grad():
                            probe_means = []
                            for probe_chunk in probe_indices.split(N):
                                with torch.autocast(
                                    device_type="cuda", dtype=torch.bfloat16
                                ):
                                    probe_means.append(
                                        flow_policy.action_chunk(
                                            flat_condition[probe_chunk],
                                            latent=flat_latent[probe_chunk],
                                            gradient_checkpointing=False,
                                        )
                                    )
                            probe_mean = torch.cat(probe_means, dim=0)
                            probe_distribution = actor_critic.distribution(probe_mean)
                            probe_step_logprob = actor_critic.squashed_log_prob(
                                probe_distribution,
                                flat_pre_tanh_action[probe_indices].float(),
                            ).sum(dim=2)
                            probe_logprob = (
                                probe_step_logprob * flat_action_mask[probe_indices]
                            ).sum(dim=1)
                            probe_logratio = (
                                probe_logprob - flat_old_logprob[probe_indices]
                            )
                            probe_ratio = probe_logratio.exp()
                            post_update_kl = (
                                (probe_ratio - 1.0) - probe_logratio
                            ).mean()
                            post_update_kl_value = float(
                                torch.nan_to_num(
                                    post_update_kl,
                                    nan=1e30,
                                    posinf=1e30,
                                    neginf=1e30,
                                )
                            )
                        post_update_kls.append(post_update_kl_value)
                        if post_update_kl_value > args.target_kl:
                            restore_policy_optimizer_state(rollback_snapshot)
                            policy_updates_rejected += 1
                            kl_early_stop = True
                        else:
                            policy_updates_completed += 1
                    else:
                        policy_updates_completed += 1
                    rollback_snapshot = None
                    policy_losses.append(float(policy_loss.detach()))
                    value_losses.append(float(value_loss.detach()))
                    entropy_values.append(float(entropy_mean.detach()))
                    gradient_norms.append(float(grad_norm.detach()))
                    if kl_early_stop:
                        break
                if kl_early_stop:
                    break

            if updates_completed == 0:
                raise RuntimeError("PPO completed no optimizer updates")

            with torch.no_grad():
                updated_value = actor_critic.value(flat_condition)
            critic_explained_variance_after = explained_variance(
                updated_value, flat_return
            )

            torch.cuda.synchronize(torch_device)
            elapsed = time.perf_counter() - iteration_start
            control_steps = int(N * H * args.action_horizon)
            current_probe = next(flow_policy.noise_pred_net.parameters()).detach().float()
            parameter_delta = float(torch.max(torch.abs(current_probe - initial_probe)).item())
            success_rate = (
                float(np.mean(recent_successes)) if recent_successes else 0.0
            )
            mean_return = float(np.mean(recent_returns)) if recent_returns else 0.0
            components = reward_fn.last_components()
            row = {
                "iter": iteration,
                "update_phase": (
                    "critic_warmup" if critic_warmup else "actor_critic"
                ),
                "critic_warmup_iters": args.critic_warmup_iters,
                "pipeline": "flow_qwen_unet_actor+MJWarp_rollout",
                "collision_variant": collision_contract["variant"],
                "collision_contract": collision_contract,
                "source_epoch": flow_policy.source_epoch,
                "flow_parameter_dtype": str(flow_policy.flow_dtype),
                "flow_integration_dtype": args.flow_integration_dtype,
                "mjwarp_device": str(env._d.qpos.device),
                "cuda_graph_requested": args.cuda_graph,
                "cuda_graph_captured": (
                    env._split_step1_graph is not None
                    and env._split_step2_graph is not None
                ),
                "osc_matrix_damping": args.osc_matrix_damping,
                "settle_steps": args.settle_steps,
                "post_reset_settle_mode": "none_asynchronous_worlds",
                "nullspace_reference": args.nullspace_reference,
                "initial_pose_reference": args.initial_pose_reference,
                "model_seed": args.model_seed,
                "solver_iterations": int(model.opt.iterations),
                "line_search_iterations": int(model.opt.ls_iterations),
                "mjwarp_compatibility": env.mjwarp_compatibility,
                "worlds": N,
                "macro_rollout_len": H,
                "action_horizon": args.action_horizon,
                "control_steps": control_steps,
                "seconds": elapsed,
                "env_steps_per_second": control_steps / elapsed,
                "policy_loss": float(np.mean(policy_losses)),
                "value_loss": float(np.mean(value_losses)),
                "critic_explained_variance_before": (
                    critic_explained_variance_before
                ),
                "critic_explained_variance_after": critic_explained_variance_after,
                "entropy": float(np.mean(entropy_values)),
                "grad_norm": float(np.mean(gradient_norms)),
                "approx_kl": float(np.mean(approx_kls)),
                "max_approx_kl": float(np.max(approx_kls)),
                "max_post_update_kl": float(
                    np.max(post_update_kls) if post_update_kls else 0.0
                ),
                "target_kl": args.target_kl,
                "kl_early_stop": kl_early_stop,
                "updates_completed": updates_completed,
                "policy_updates_completed": policy_updates_completed,
                "policy_updates_rejected": policy_updates_rejected,
                "flow_parameter_max_delta": parameter_delta,
                "flow_changed_from_start": parameter_delta > 0.0,
                "chunk_logstd_mean": float(actor_critic.actor_logstd.mean().detach()),
                "action_distribution": "tanh_squashed_normal",
                "action_mean_eps": args.action_mean_eps,
                "action_abs_mean": float(flat_pre_tanh_action.tanh().abs().mean()),
                "action_abs_max": float(flat_pre_tanh_action.tanh().abs().max()),
                "action_saturated_fraction": float(
                    (flat_pre_tanh_action.tanh().abs() > 0.99).float().mean()
                ),
                "recent_success_rate": success_rate,
                "recent_return": mean_return,
                "completed_episodes": total_completed,
                "successful_episodes": total_successes,
                "completed_this_iter": completed_this_iter,
                "success_this_iter": success_this_iter,
                "unstable_worlds": unstable_worlds,
                "grasped_fraction": float(np.mean(components.get("grasped", 0.0))),
                "lifted_fraction": float(np.mean(components.get("lifted", 0.0))),
                "transported_fraction": float(
                    np.mean(components.get("transported", 0.0))
                ),
            }
            if not all(
                math.isfinite(value)
                for key, value in row.items()
                if isinstance(value, float)
            ):
                raise RuntimeError(f"non-finite metrics: {row}")
            print(
                f"iter {iteration:4d} | phase {row['update_phase']} "
                f"flow_ploss {row['policy_loss']:+.4f} "
                f"vloss {row['value_loss']:.4f} grad {row['grad_norm']:.3f} "
                f"unet_delta {parameter_delta:.3e} kl {row['max_approx_kl']:.3g} "
                f"postkl={row['max_post_update_kl']:.3g} "
                f"updates={updates_completed}/{policy_updates_completed} "
                f"rejected={policy_updates_rejected} stop={kl_early_stop} | "
                f"success {100*success_rate:.1f}% return {mean_return:.3f} | "
                f"{row['env_steps_per_second']:.2f} env-steps/s "
                f"unstable={unstable_worlds} stage="
                f"{row['grasped_fraction']:.3f}/{row['lifted_fraction']:.3f}/"
                f"{row['transported_fraction']:.3f}"
            )
            if metrics_file is not None:
                metrics_file.write(json.dumps(row, sort_keys=True) + "\n")
            if args.save and args.save_every and (
                (iteration + 1) % args.save_every == 0 or iteration + 1 == args.iters
            ):
                payload = checkpoint_payload(iteration)
                atomic_torch_save(
                    payload,
                    os.path.join(args.save, "latest.pt"),
                )
                if args.keep_every and (iteration + 1) % args.keep_every == 0:
                    atomic_torch_save(
                        payload,
                        os.path.join(args.save, f"iter{iteration:06d}.pt"),
                    )
    finally:
        if metrics_file is not None:
            metrics_file.close()
        observation.close()
        env.close()


if __name__ == "__main__":
    main()
