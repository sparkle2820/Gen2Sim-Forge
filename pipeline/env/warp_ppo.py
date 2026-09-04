#!/usr/bin/env python3
"""
Minimal PPO for WarpVecEnv (batched GPU LIBERO sim) — a self-contained,
CleanRL/Isaac-Gym-style loop that treats the N warp worlds AS the vectorization.

This is the "get RL running end-to-end" deliverable: rollout -> GAE -> PPO update,
looped, with the batched geometric LIBERO reward. It runs on CPU torch for a
laptop smoke; real training uses CUDA torch on the 3090 (the laptop's torch
predates RTX 5060 / sm_120).

Honesty: solving the full pick-and-place with RAW JOINT-TORQUE control from this
geometric reward is a hard exploration problem — a short run mainly proves the
pipeline works (finite losses, updates, logged return/success). Expect to need
much more (reward shaping / curriculum / long training, possibly position control)
for real task success; validate final success with the original robosuite env.

Usage:
  # laptop smoke (CPU nn + GPU warp sim, small):
  PYTHONPATH=~/sim/mujoco_warp MUJOCO_GL=egl python scripts/warp_ppo.py \
      --num_worlds 64 --rollout_len 32 --iters 5 --device cpu --simplify
  # monitored GPU run (GPU selection is optional):
  GPU=0 RUN_TAG=spatial_t0 bash scripts/run_warp_ppo_monitored.sh
"""
import argparse
from collections import deque
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _modpath import setup as _modpath_setup; _modpath_setup()
from warp_vec_env import WarpVecEnv, libero_model_and_inits


def layer_init(layer, std=np.sqrt(2)):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=256, init_logstd=0.0):
        super().__init__()
        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden)), nn.Tanh(),
            layer_init(nn.Linear(hidden, hidden)), nn.Tanh(),
            layer_init(nn.Linear(hidden, 1), std=1.0),
        )
        self.actor_mean = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden)), nn.Tanh(),
            layer_init(nn.Linear(hidden, hidden)), nn.Tanh(),
            layer_init(nn.Linear(hidden, act_dim), std=0.01),
        )
        self.actor_logstd = nn.Parameter(torch.full((1, act_dim), float(init_logstd)))

    def get_value(self, x):
        return self.critic(x).squeeze(-1)

    def get_action_and_value(self, x, action=None):
        mean = self.actor_mean(x)
        std = torch.exp(torch.clamp(self.actor_logstd, -5.0, 2.0)).expand_as(mean)
        dist = torch.distributions.Normal(mean, std)
        if action is None:
            action = dist.sample()
        logprob = dist.log_prob(action).sum(-1)
        entropy = dist.entropy().sum(-1)
        return action, logprob, entropy, self.critic(x).squeeze(-1)


def ctrl_scale(mjm):
    """Per-actuator (mid, half) mapping normalized action [-1,1] -> ctrl.
    Unlimited actuators (ctrllimited=0) get a default range."""
    lo = mjm.actuator_ctrlrange[:, 0].astype(np.float32).copy()
    hi = mjm.actuator_ctrlrange[:, 1].astype(np.float32).copy()
    limited = mjm.actuator_ctrllimited.astype(bool)
    default = float(np.max(np.abs(np.concatenate([lo[limited], hi[limited]])))) if limited.any() else 50.0
    lo[~limited] = -default
    hi[~limited] = default
    return (0.5 * (lo + hi), 0.5 * (hi - lo))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="libero_spatial")
    ap.add_argument("--task_id", type=int, default=0)
    ap.add_argument("--num_worlds", type=int, default=64)
    ap.add_argument("--rollout_len", type=int, default=32)
    ap.add_argument("--max_episode_steps", type=int, default=220,
                    help="control steps before a failed episode is reset (spatial default: 220)")
    ap.add_argument("--control_freq", type=float, default=20.0,
                    help="policy control rate (Hz); sets sim substeps per env.step so each action has real duration")
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatches", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--gae_lambda", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ent_coef", type=float, default=0.0)
    ap.add_argument("--vf_coef", type=float, default=0.5)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--position_control", action="store_true",
                    help="PD position servos (recommended — far more learnable than raw torque)")
    ap.add_argument("--position_delta_scale", type=float, default=0.0,
                    help="if >0, command joint targets relative to current qpos by this fraction of ctrl half-range")
    ap.add_argument("--init_logstd", type=float, default=0.0,
                    help="initial Gaussian policy log standard deviation (e.g. -1 for gentler exploration)")
    ap.add_argument("--kp", type=float, default=100.0)
    ap.add_argument("--kv", type=float, default=10.0)
    ap.add_argument("--solver_iterations", type=int, default=None,
                    help="override MJWarp solver iterations; default keeps the MuJoCo model value")
    ap.add_argument("--solver_ls_iterations", type=int, default=None,
                    help="override MJWarp line-search iterations")
    ap.add_argument("--reach", type=float, default=0.0,
                    help="end-effector reaching shaping weight (e.g. 1.0) — guides early exploration")
    ap.add_argument("--reward_mode", choices=("legacy", "staged"), default="legacy")
    ap.add_argument("--success_bonus", type=float, default=1.0)
    ap.add_argument("--w_grasp", type=float, default=2.0)
    ap.add_argument("--w_lift", type=float, default=3.0)
    ap.add_argument("--w_transport", type=float, default=4.0)
    ap.add_argument("--w_place", type=float, default=5.0)
    ap.add_argument("--lift_height", type=float, default=0.08)
    ap.add_argument("--success_xy_tol", type=float, default=0.03)
    # No --success_z_max: LIBERO's `on` puts no upper bound on the height
    # difference (see warp_libero_reward.evaluate_goal_predicates). The 0.02 band
    # that used to live here made "put X in the bowl" unreachable.
    ap.add_argument("--success_z_min", type=float, default=0.0)
    ap.add_argument("--success_open_min", type=float, default=0.5,
                    help="minimum normalized gripper opening for staged placement success")
    ap.add_argument("--eef_body", default=None,
                    help="end-effector body name; default auto-discovers it")
    ap.add_argument("--finger_tip_bodies", default=None,
                    help="comma-separated left,right tip body names; default auto-discovers them")
    ap.add_argument("--gripper_joints", default=None,
                    help="comma-separated left,right gripper joints; default auto-discovers them")
    ap.add_argument("--simplify", action="store_true")
    ap.add_argument("--con", type=int, default=None)
    ap.add_argument("--jac", type=int, default=None)
    ap.add_argument("--save", default=None, help="checkpoint dir")
    ap.add_argument("--save_every", type=int, default=25,
                    help="write latest.pt every N iterations (0 disables periodic saves)")
    ap.add_argument("--fail_on_unstable", action="store_true",
                    help="abort on any non-finite/exploding MJWarp world (recommended for budget validation)")
    ap.add_argument("--resume", default=None,
                    help="resume from a latest.pt/best.pt checkpoint; --iters remains the final target")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    def split_pair(value, flag):
        if value is None:
            return None
        names = tuple(name.strip() for name in value.split(",") if name.strip())
        if len(names) != 2:
            raise ValueError(f"{flag} requires exactly two comma-separated names")
        return names

    finger_tip_bodies = split_pair(args.finger_tip_bodies, "--finger_tip_bodies")
    gripper_joints = split_pair(args.gripper_joints, "--gripper_joints")

    dev = torch.device(args.device)
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    mjm, inits, task, xml = libero_model_and_inits(args.suite, args.task_id)
    if args.simplify:
        from warp_collision_simplify import merge_object_collision
        mjm, _ = merge_object_collision(mjm, xml)
    if args.position_control:
        from warp_position_control import make_position_actuators
        make_position_actuators(mjm, kp=args.kp, kv=args.kv)
    from warp_libero_reward import make_libero_reward_fn
    rfn = make_libero_reward_fn(
        mjm, args.suite, args.task_id,
        reward_mode=args.reward_mode,
        success_bonus=args.success_bonus,
        w_reach=args.reach,
        w_grasp=args.w_grasp,
        w_lift=args.w_lift,
        w_transport=args.w_transport,
        w_place=args.w_place,
        lift_height=args.lift_height,
        success_xy_tol=args.success_xy_tol,
        success_z_min=args.success_z_min,
        success_open_min=args.success_open_min,
        eef_body=args.eef_body,
        finger_tip_bodies=finger_tip_bodies,
        gripper_joints=gripper_joints,
    )
    # per-world budgets (make_data semantics): keep tight but with headroom.
    con = args.con or (64 if args.simplify else 1024)
    jac = args.jac or (128 if args.simplify else 1600)
    substeps = max(1, round((1.0 / args.control_freq) / mjm.opt.timestep))
    env = WarpVecEnv(mjm, args.num_worlds, init_states=inits, reward_fn=rfn,
                     substeps=substeps, nconmax_per_world=con, njmax_per_world=jac,
                     solver_iterations=args.solver_iterations,
                     ls_iterations=args.solver_ls_iterations,
                     seed=args.seed)
    print(f"sim dt={mjm.opt.timestep:.4f}s → substeps={substeps} "
          f"(each env.step = {substeps*mjm.opt.timestep*1000:.0f} ms of control)")

    N, H = args.num_worlds, args.rollout_len
    obs_dim, act_dim = mjm.nq + mjm.nv, mjm.nu
    mid, half = ctrl_scale(mjm)
    mid_t = torch.tensor(mid, device=dev); half_t = torch.tensor(half, device=dev)
    lo_t, hi_t = mid_t - half_t, mid_t + half_t
    position_qpos_idx = None
    if args.position_delta_scale > 0:
        if not args.position_control:
            raise ValueError("--position_delta_scale requires --position_control")
        joint_ids = [int(mjm.actuator_trnid[a, 0]) for a in range(mjm.nu)]
        if any(jid < 0 for jid in joint_ids):
            raise ValueError("delta position control requires every actuator to target a joint")
        position_qpos_idx = torch.tensor(
            [int(mjm.jnt_qposadr[jid]) for jid in joint_ids], device=dev, dtype=torch.long
        )

    ac = ActorCritic(obs_dim, act_dim, init_logstd=args.init_logstd).to(dev)
    opt = torch.optim.Adam(ac.parameters(), lr=args.lr, eps=1e-5)

    start_it = 0
    best_success = float("-inf")
    best_return = float("-inf")
    resume_checkpoint = None
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=dev, weights_only=False)
        if not isinstance(checkpoint, dict) or "model" not in checkpoint:
            raise ValueError(
                "--resume requires a structured latest.pt/best.pt checkpoint, "
                "not the legacy ppo_actorcritic.pt state_dict"
            )
        if (
            int(checkpoint.get("format_version", 1)) < 4
            and args.position_delta_scale > 0
        ):
            raise ValueError(
                "checkpoint predates persistent position targets and used the old "
                "recentered delta controller; start a new run or evaluate it with "
                "the legacy checkpoint code"
            )
        saved_args = checkpoint.get("args", {})
        for name in (
            "suite", "task_id", "num_worlds", "rollout_len", "control_freq",
            "max_episode_steps", "epochs", "minibatches", "lr", "gamma",
            "gae_lambda", "clip", "ent_coef", "vf_coef", "position_control",
            "position_delta_scale", "init_logstd", "kp", "kv", "reach",
            "solver_iterations", "solver_ls_iterations",
            "reward_mode", "success_bonus", "w_grasp", "w_lift",
            "w_transport", "w_place", "lift_height", "success_xy_tol",
            "success_z_min",
            "success_open_min",
            "eef_body", "finger_tip_bodies", "gripper_joints",
            "simplify", "con", "jac",
        ):
            if name in saved_args and saved_args[name] != getattr(args, name):
                raise ValueError(
                    f"resume configuration mismatch for {name}: "
                    f"checkpoint={saved_args[name]!r}, command={getattr(args, name)!r}"
                )
        ac.load_state_dict(checkpoint["model"])
        opt.load_state_dict(checkpoint["optimizer"])
        start_it = int(checkpoint["iter"]) + 1
        best_success = float(checkpoint.get("best_success", best_success))
        best_return = float(checkpoint.get("best_return", best_return))
        if "torch_rng_state" in checkpoint:
            torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
        if torch.cuda.is_available() and checkpoint.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state_all([state.cpu() for state in checkpoint["cuda_rng_state"]])
        if "numpy_rng_state" in checkpoint:
            np.random.set_state(checkpoint["numpy_rng_state"])
        if "env_rng_state" in checkpoint:
            env._rng.bit_generator.state = checkpoint["env_rng_state"]
        resume_checkpoint = checkpoint
        print(f"resumed {args.resume} at iter {start_it}")

    resume_prior_rows = []
    if args.resume and args.save:
        metrics_path = os.path.join(args.save, "metrics.jsonl")
        if os.path.exists(metrics_path):
            with open(metrics_path) as f:
                all_rows = [json.loads(line) for line in f if line.strip()]
            resume_prior_rows = [row for row in all_rows if int(row["iter"]) < start_it]
            expected_iters = list(range(start_it))
            actual_iters = [int(row["iter"]) for row in resume_prior_rows]
            if actual_iters != expected_iters:
                raise ValueError(
                    f"metrics history is not contiguous before resume: "
                    f"expected 0..{start_it - 1}, got {actual_iters[:5]}...{actual_iters[-5:]}"
                )
            tmp = metrics_path + ".resume.tmp"
            with open(tmp, "w") as f:
                for row in resume_prior_rows:
                    f.write(json.dumps(row, sort_keys=True) + "\n")
            os.replace(tmp, metrics_path)
            if len(all_rows) != len(resume_prior_rows):
                print(
                    f"trimmed metrics after checkpoint iter {start_it - 1}: "
                    f"{len(all_rows)} -> {len(resume_prior_rows)} rows"
                )

    metrics_file = None
    if args.save:
        os.makedirs(args.save, exist_ok=True)
        metrics_file = open(os.path.join(args.save, "metrics.jsonl"), "a", buffering=1)

    def checkpoint_payload(iteration):
        env_state = env.observe(to_host=True)
        return {
            "format_version": 4,
            "iter": iteration,
            "model": ac.state_dict(),
            "optimizer": opt.state_dict(),
            "best_success": best_success,
            "best_return": best_return,
            "args": vars(args),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "numpy_rng_state": np.random.get_state(),
            "env_rng_state": env._rng.bit_generator.state,
            "env_qpos": env_state["qpos"],
            "env_qvel": env_state["qvel"],
            "episode_steps": episode_steps,
            "episode_returns": episode_returns,
            "recent_successes": list(recent_successes),
            "recent_returns": list(recent_returns),
            "total_completed_episodes": total_completed_episodes,
            "total_successes": total_successes,
            "reward_state": rfn.state_dict() if hasattr(rfn, "state_dict") else None,
            "position_targets": (
                None if position_targets is None
                else position_targets.detach().cpu().numpy()
            ),
        }

    def save_checkpoint(name, iteration):
        path = os.path.join(args.save, name)
        tmp = path + ".tmp"
        torch.save(checkpoint_payload(iteration), tmp)
        os.replace(tmp, path)

    print(f"task: {task.language}")
    print(f"PPO: worlds={N} rollout={H} obs={obs_dim} act={act_dim} device={dev} "
          f"simplify={args.simplify} delta_scale={args.position_delta_scale:g} "
          f"init_logstd={args.init_logstd:g} reward={args.reward_mode} "
          f"(steps/iter={N*H:,})")

    def get_obs():
        o = env.observe_flat()  # (N, obs_dim) host numpy
        bad = ~np.isfinite(o).all(axis=1) | (np.abs(o).max(axis=1) > 1e3)
        if bad.any():           # physics exploded in these worlds -> reset them
            env.reset_worlds(np.nonzero(bad)[0])
            o = env.observe_flat()
        o = np.clip(np.nan_to_num(o, nan=0.0, posinf=1e3, neginf=-1e3), -1e3, 1e3)
        return torch.tensor(o, dtype=torch.float32, device=dev), bad

    # storage
    b_obs = torch.zeros((H, N, obs_dim), device=dev)
    b_act = torch.zeros((H, N, act_dim), device=dev)
    b_logp = torch.zeros((H, N), device=dev)
    b_val = torch.zeros((H, N), device=dev)
    b_rew = torch.zeros((H, N), device=dev)
    b_done = torch.zeros((H, N), device=dev)

    # PPO rollouts are optimization chunks, not episode boundaries. Keep the
    # worlds alive across iterations and reset only completed/failed worlds.
    episode_steps = np.zeros(N, dtype=np.int64)
    episode_returns = np.zeros(N, dtype=np.float32)
    recent_successes = deque(maxlen=1000)
    recent_returns = deque(maxlen=1000)
    total_completed_episodes = 0
    total_successes = 0
    if resume_checkpoint is not None and "env_qpos" in resume_checkpoint:
        env.set_state(resume_checkpoint["env_qpos"], resume_checkpoint["env_qvel"])
        if resume_checkpoint.get("reward_state") is not None and hasattr(rfn, "load_state_dict"):
            rfn.load_state_dict(resume_checkpoint["reward_state"])
        episode_steps[:] = resume_checkpoint["episode_steps"]
        episode_returns[:] = resume_checkpoint["episode_returns"]
        recent_successes.extend(resume_checkpoint.get("recent_successes", []))
        recent_returns.extend(resume_checkpoint.get("recent_returns", []))
        total_completed_episodes = int(resume_checkpoint.get("total_completed_episodes", 0))
        total_successes = int(resume_checkpoint.get("total_successes", 0))
        if "total_completed_episodes" not in resume_checkpoint and args.save:
            total_completed_episodes = sum(
                int(row["completed_episodes"]) for row in resume_prior_rows
            )
            total_successes = sum(
                int(row["rollout_success_events"]) for row in resume_prior_rows
            )
        if int(resume_checkpoint.get("format_version", 1)) < 2:
            best_success, best_return = float("-inf"), float("-inf")
        env._steps[:] = episode_steps * substeps
    else:
        env.reset(randomize=True)
    obs, _ = get_obs()
    position_targets = None
    if position_qpos_idx is not None:
        saved_targets = (
            resume_checkpoint.get("position_targets")
            if resume_checkpoint is not None else None
        )
        if saved_targets is None:
            position_targets = obs[:, position_qpos_idx].clone()
        else:
            position_targets = torch.as_tensor(
                saved_targets, dtype=torch.float32, device=dev
            ).clone()
            if position_targets.shape != (N, act_dim):
                raise ValueError(
                    "checkpoint position_targets shape mismatch: "
                    f"{tuple(position_targets.shape)} != {(N, act_dim)}"
                )

    for it in range(start_it, args.iters):
        t0 = time.perf_counter()
        ep_rew = torch.zeros(N, device=dev)
        rollout_success_events = 0
        completed_episodes = 0
        component_sums = {}
        component_count = 0
        nonfinite_reward_worlds = 0
        unstable_worlds = 0

        for t in range(H):
            with torch.no_grad():
                action, logp, _, value = ac.get_action_and_value(obs)
            bounded_action = torch.clamp(action, -1, 1)
            if position_qpos_idx is not None:
                position_targets.add_(
                    bounded_action * half_t * args.position_delta_scale
                )
                position_targets.clamp_(lo_t, hi_t)
                ctrl_t = position_targets
            else:
                ctrl_t = bounded_action * half_t + mid_t
            ctrl = ctrl_t.detach().cpu().numpy()
            _, reward, done, _ = env.step(ctrl.astype(np.float32), return_obs=False)
            if args.reward_mode == "staged":
                components = rfn.last_components()
                for key in (
                    "reach_score", "grasp_score", "lift_score", "transport_score",
                    "place_score", "grasped", "lifted", "transported",
                    "potential", "potential_delta",
                ):
                    values = np.asarray(components[key])
                    finite = np.isfinite(values)
                    component_sums[key] = component_sums.get(key, 0.0) + (
                        float(np.mean(values[finite])) if finite.any() else 0.0
                    )
                component_count += 1
            # sanitize: an exploding world can emit reward ~-1e3 for a step before
            # the obs-guard resets it; unclipped, that poisons GAE/value targets
            # (the iter~25 value-NaN in note §27.5). Clip to a sane range.
            reward_finite = np.isfinite(reward)
            nonfinite_reward_worlds += int((~reward_finite).sum())
            reward = np.clip(np.nan_to_num(reward, nan=-10.0, posinf=10.0, neginf=-10.0), -10.0, 10.0)
            b_obs[t] = obs; b_act[t] = action; b_logp[t] = logp; b_val[t] = value
            b_rew[t] = torch.tensor(reward, device=dev)
            ep_rew += torch.tensor(reward, device=dev)
            episode_returns += reward
            episode_steps += 1

            success_done = np.asarray(done, dtype=bool)
            timeout = (
                episode_steps >= args.max_episode_steps
                if args.max_episode_steps > 0
                else np.zeros(N, dtype=bool)
            )
            terminal = success_done | timeout
            if terminal.any():
                env.reset_worlds(np.nonzero(terminal)[0])

            next_obs, unstable = get_obs()
            unstable_worlds += int(unstable.sum())
            if args.fail_on_unstable and ((~reward_finite).any() or unstable.any()):
                raise RuntimeError(
                    "unstable MJWarp rollout: "
                    f"nonfinite_reward_worlds={int((~reward_finite).sum())}, "
                    f"unstable_observation_worlds={int(unstable.sum())} at iter={it}, step={t}"
                )
            terminal |= unstable
            completed = np.nonzero(terminal)[0]
            if completed.size:
                if position_targets is not None:
                    target_rows = torch.as_tensor(
                        completed, dtype=torch.long, device=dev
                    )
                    position_targets[target_rows] = next_obs[
                        target_rows[:, None], position_qpos_idx[None, :]
                    ]
                recent_successes.extend(success_done[completed].tolist())
                recent_returns.extend(episode_returns[completed].tolist())
                rollout_success_events += int(success_done[completed].sum())
                completed_episodes += int(completed.size)
                episode_steps[completed] = 0
                episode_returns[completed] = 0.0

            b_done[t] = torch.tensor(terminal, dtype=torch.float32, device=dev)
            obs = next_obs

        total_successes += rollout_success_events
        total_completed_episodes += completed_episodes

        with torch.no_grad():
            next_val = ac.get_value(obs)
            adv = torch.zeros((H, N), device=dev)
            lastgae = torch.zeros(N, device=dev)
            for t in reversed(range(H)):
                nextval = next_val if t == H - 1 else b_val[t + 1]
                nonterminal = 1.0 - b_done[t]
                delta = b_rew[t] + args.gamma * nextval * nonterminal - b_val[t]
                adv[t] = lastgae = (
                    delta + args.gamma * args.gae_lambda * nonterminal * lastgae
                )
            ret = adv + b_val

        # flatten
        f_obs = b_obs.reshape(-1, obs_dim); f_act = b_act.reshape(-1, act_dim)
        f_logp = b_logp.reshape(-1); f_adv = adv.reshape(-1); f_ret = ret.reshape(-1)
        f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)

        idx = np.arange(H * N); mb = (H * N) // args.minibatches
        for _ in range(args.epochs):
            np.random.shuffle(idx)
            for s in range(0, H * N, mb):
                mbi = idx[s:s + mb]
                _, newlogp, ent, newval = ac.get_action_and_value(f_obs[mbi], f_act[mbi])
                ratio = torch.exp(newlogp - f_logp[mbi])
                a = f_adv[mbi]
                pg = torch.max(-a * ratio, -a * torch.clamp(ratio, 1 - args.clip, 1 + args.clip)).mean()
                # Huber instead of MSE: robust to residual outlier returns
                vloss = torch.nn.functional.smooth_l1_loss(newval, f_ret[mbi])
                loss = pg + args.vf_coef * vloss - args.ent_coef * ent.mean()
                if not torch.isfinite(loss):
                    print("  [guard] non-finite loss — skipping this minibatch update")
                    continue
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 0.5); opt.step()

        dt = time.perf_counter() - t0
        mean_return = ep_rew.mean().item()
        success = float(np.mean(recent_successes)) if recent_successes else 0.0
        cumulative_success = (
            total_successes / total_completed_episodes if total_completed_episodes else 0.0
        )
        mean_episode_return = float(np.mean(recent_returns)) if recent_returns else None
        steps_per_second = N * H / dt
        component_means = {
            key: value / component_count for key, value in component_sums.items()
        } if component_count else {}
        print(f"iter {it:4d} | return {mean_return:8.2f} | "
              f"success {success*100:5.1f}%/last{len(recent_successes)} "
              f"cum {cumulative_success*100:5.2f}% "
              f"(roll {rollout_success_events}/{completed_episodes}) | ploss {pg.item():+.3f} | "
              f"vloss {vloss.item():.3f} | {steps_per_second:,.0f} steps/s"
              f" | unstable={unstable_worlds} nonfinite_reward={nonfinite_reward_worlds}"
              + (
                  f" | stage r/g/l/t/p="
                  f"{component_means['reach_score']:.2f}/"
                  f"{component_means['grasp_score']:.2f}/"
                  f"{component_means['lift_score']:.2f}/"
                  f"{component_means['transport_score']:.2f}/"
                  f"{component_means['place_score']:.2f}"
                  f" milestone g/l/t="
                  f"{component_means['grasped']:.3f}/"
                  f"{component_means['lifted']:.3f}/"
                  f"{component_means['transported']:.3f}"
                  if component_means else ""
              ))

        if metrics_file is not None:
            metrics_row = {
                "iter": it,
                "env_steps": (it + 1) * N * H,
                "return": mean_return,
                "success": success,
                "cumulative_success": cumulative_success,
                "total_completed_episodes": total_completed_episodes,
                "total_successes": total_successes,
                "mean_episode_return": mean_episode_return,
                "completed_episodes": completed_episodes,
                "rollout_success_events": rollout_success_events,
                "success_window_episodes": len(recent_successes),
                "policy_loss": pg.item(),
                "value_loss": vloss.item(),
                "steps_per_second": steps_per_second,
                "wall_seconds": dt,
                "unstable_worlds": unstable_worlds,
                "nonfinite_reward_worlds": nonfinite_reward_worlds,
            }
            metrics_row.update({f"reward_{key}": value for key, value in component_means.items()})
            metrics_file.write(json.dumps(metrics_row, sort_keys=True) + "\n")

            selection_success = success if len(recent_successes) == recent_successes.maxlen else -1.0
            improved = selection_success > best_success or (
                selection_success == best_success and mean_return > best_return
            )
            if improved:
                best_success, best_return = selection_success, mean_return
                save_checkpoint("best.pt", it)
            if args.save_every > 0 and (it + 1) % args.save_every == 0:
                save_checkpoint("latest.pt", it)

    if args.save:
        final_it = max(start_it - 1, args.iters - 1)
        save_checkpoint("latest.pt", final_it)
        torch.save(ac.state_dict(), os.path.join(args.save, "ppo_actorcritic.pt"))
        metrics_file.close()
        print(f"saved -> {args.save}/latest.pt, best.pt, ppo_actorcritic.pt")
    env.close()
    print("done.")


if __name__ == "__main__":
    main()
