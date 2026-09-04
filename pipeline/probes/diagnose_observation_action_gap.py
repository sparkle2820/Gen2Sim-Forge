#!/usr/bin/env python3
"""Attribute the closed-loop success gap to observation vs physics, at fixed states.

The question
------------
Frozen Flow+MJWarp scores ~50% on libero_spatial/task0; the same checkpoint scores
86% under the official CPU LIBERO evaluation.  Expert-action replay through the same
MJWarp physics and torque OSC passes the official semantic gate at 40/40.

Expert replay is open loop and never reads an observation.  So the 40/40 gate proves
physics + control are adequate *for a fixed action sequence*; it says nothing about
what the policy sees.  This script measures what the policy sees.

Method
------
Drive one authoritative rollout, and at every control step compute the policy's action
chunk from several observation variants **at the identical simulator state**.  Because
the state is pinned, any difference in the predicted action is caused purely by the
observation pipeline.  That converts a hard end-to-end attribution into a direct
measurement.

Observation variants (``--variants``):

  ``official_stale``  robosuite's env.step() observation, i.e. derived quantities that
                      lag the reported state by one integration.  This is what the
                      LIBERO demonstrations were recorded with and what the official
                      86% evaluation feeds the policy.  Reference variant.
  ``cpu_fresh``       CPU MuJoCo re-rendered after a sim.forward() refresh.  This is
                      exactly what CpuMujocoFlowImages produces, so it is the variant
                      the earlier "swap to CPU rendering" experiment actually tested.
  ``mjwarp``          our MJWarp CUDA ray-traced images + MJWarp proprio, uploaded from
                      the same qpos/qvel.

``audit_observation_parity.py`` already established on CPU alone that
``official_stale`` and ``cpu_fresh`` differ while the state does not: a bare
``sim.forward()`` moves the agentview image by up to 35/255 levels and the wrist image
by up to 48/255, with ``max|qpos delta| = 0``.  The changed-pixel fraction is small
(agentview ~0.1%, wrist ~2%), so that alone is probably not a 36-point effect -- but it
does mean the earlier experiment compared FRESH against FRESH and never tested the
official distribution.  This script closes that hole.

Outputs, per control step and aggregated
----------------------------------------
* L2 and L-inf distance between each variant's predicted action chunk and the
  reference variant's, per action dimension and for the gripper dimension separately;
* the same for the policy's proprio input;
* image distance (mean abs, max abs, changed-pixel fraction) per camera;
* the fraction of steps where the *gripper decision* flips sign between variants,
  which is the failure mode most likely to convert into a dropped object.

Requires a GPU, the flow checkpoint, and MJWarp.  Run on the training host.
Local CPU-only preflight: ``--dry_run`` validates arguments and prints the plan.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from contracts import to_policy_frame_cpu

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from _modpath import setup as _modpath_setup; _modpath_setup()

VARIANTS = ("official_stale", "cpu_fresh", "mjwarp")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="flow checkpoint .pth")
    parser.add_argument("--flow_root", default=None,
                        help="flow_matching repo root (default: $FLOW_REPO)")
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--task_id", type=int, default=0)
    parser.add_argument("--num_episodes", type=int, default=10)
    parser.add_argument("--max_episode_steps", type=int, default=220)
    parser.add_argument("--action_horizon", type=int, default=8)
    parser.add_argument("--inference_steps", type=int, default=16)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--control_freq", type=int, default=20)
    parser.add_argument("--settle_steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model_seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--con", type=int, default=1024)
    parser.add_argument("--jac", type=int, default=1600)
    parser.add_argument(
        "--driver", default="official_stale", choices=VARIANTS,
        help="which variant actually closes the loop and advances the sim; the others "
             "are evaluated read-only at the same state")
    parser.add_argument(
        "--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS,
        help="variants to evaluate at each pinned state")
    parser.add_argument(
        "--reference", default="official_stale", choices=VARIANTS,
        help="variant all deltas are measured against")
    parser.add_argument("--sample_every", type=int, default=1,
                        help="evaluate variants every Nth control step")
    parser.add_argument("--output", required=True)
    parser.add_argument("--dry_run", action="store_true",
                        help="validate arguments and print the plan; no GPU needed")
    return parser.parse_args()


def sha256_file(path, chunk_size=8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def image_stats(candidate: np.ndarray, reference: np.ndarray) -> dict:
    lhs = np.asarray(candidate, dtype=np.int32)
    rhs = np.asarray(reference, dtype=np.int32)
    if lhs.shape != rhs.shape:
        return {"shape_mismatch": [list(lhs.shape), list(rhs.shape)]}
    delta = np.abs(lhs - rhs)
    return {
        "max_abs": int(delta.max()),
        "mean_abs": float(delta.mean()),
        "changed_pixel_fraction": float(np.mean(delta != 0)),
    }


def action_stats(candidate: np.ndarray, reference: np.ndarray) -> dict:
    lhs = np.asarray(candidate, dtype=np.float64)
    rhs = np.asarray(reference, dtype=np.float64)
    delta = lhs - rhs
    # Column 6 is the gripper command; its sign is the open/close decision.
    gripper_lhs, gripper_rhs = lhs[..., 6], rhs[..., 6]
    return {
        "l2": float(np.linalg.norm(delta)),
        "linf": float(np.max(np.abs(delta))),
        "per_dim_linf": [float(v) for v in np.max(np.abs(delta), axis=0)],
        "translation_linf": float(np.max(np.abs(delta[..., 0:3]))),
        "rotation_linf": float(np.max(np.abs(delta[..., 3:6]))),
        "gripper_linf": float(np.max(np.abs(delta[..., 6:7]))),
        "gripper_sign_flips": int(np.sum(np.sign(gripper_lhs) != np.sign(gripper_rhs))),
        "gripper_chunk_len": int(gripper_lhs.size),
    }


def aggregate(values):
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return {"max": None, "mean": None, "p95": None, "count": 0}
    return {
        "max": float(np.max(array)),
        "mean": float(np.mean(array)),
        "p95": float(np.percentile(array, 95)),
        "count": int(array.size),
    }


def build_plan(args) -> dict:
    return {
        "suite": args.suite,
        "task_id": args.task_id,
        "driver_variant": args.driver,
        "reference_variant": args.reference,
        "evaluated_variants": list(args.variants),
        "num_episodes": args.num_episodes,
        "max_episode_steps": args.max_episode_steps,
        "sample_every": args.sample_every,
        "action_horizon": args.action_horizon,
        "inference_steps": args.inference_steps,
        "resolution": args.resolution,
        "control_freq": args.control_freq,
        "seed": args.seed,
        "model_seed": args.model_seed,
        "budgets": {"con": args.con, "jac": args.jac},
        "expected_policy_calls": (args.num_episodes
                                  * (args.max_episode_steps // args.action_horizon)
                                  * len(args.variants)),
    }


def main() -> int:
    args = parse_args()
    if args.reference not in args.variants:
        raise SystemExit(
            f"--reference {args.reference!r} must be one of --variants {args.variants}")
    if args.driver not in args.variants:
        raise SystemExit(
            f"--driver {args.driver!r} must be one of --variants {args.variants}")
    if args.sample_every < 1:
        raise SystemExit("--sample_every must be >= 1")

    plan = build_plan(args)
    if args.dry_run:
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        print("\ndry run: arguments validated, nothing executed.")
        print(f"this run would issue ~{plan['expected_policy_calls']} policy forward "
              f"passes ({len(args.variants)} variants x "
              f"{plan['expected_policy_calls'] // max(1, len(args.variants))} states)")
        return 0

    os.environ.setdefault("MUJOCO_GL", "egl")
    flow_root = args.flow_root or os.environ.get("FLOW_REPO")
    if not flow_root:
        raise SystemExit("--flow_root or $FLOW_REPO is required to import the policy")
    flow_examples = Path(flow_root).expanduser().resolve() / "examples"
    if not (flow_examples / "mjwarp_flow_policy.py").is_file():
        raise SystemExit(f"invalid flow repo (missing examples/mjwarp_flow_policy.py): {flow_root}")
    sys.path.insert(0, str(flow_examples))

    import mujoco
    import torch
    import warp as wp

    from flow_mjwarp_frozen_eval import (
        CpuMujocoFlowImages,
        atomic_json_dump,
        cpu_observation_tensors,
        flow_proprio_from_observation,
        load_task_and_inits,
        make_cpu_checker,
        official_success,
        paired_policy_latent,
    )
    from warp_flow_observation import WarpFlowObservation
    from warp_torque_osc import WarpTorqueOSC
    from warp_vec_env import WarpVecEnv

    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    wp.init()

    task, inits = load_task_and_inits(args.suite, args.task_id)
    bddl = os.path.join(get_libero_path("bddl_files"),
                        task.problem_folder, task.bddl_file)

    # Authoritative CPU env: drives the loop and owns official success.
    driver_env = OffScreenRenderEnv(bddl_file_name=bddl,
                                    camera_heights=args.resolution,
                                    camera_widths=args.resolution)
    driver_env.seed(args.model_seed)
    driver_env.reset()
    sim = driver_env.env.sim
    mjm, mjd = sim.model._model, sim.data._data
    model_xml = driver_env.env.sim.model.get_xml()

    checker = make_cpu_checker(task, args.control_freq, args.model_seed)

    # MJWarp mirror: one world, uploaded from the driver's qpos/qvel each step.
    wp.set_device(args.device)
    warp_model = mujoco.MjModel.from_xml_string(model_xml)
    warp_env = WarpVecEnv(
        warp_model,
        1,
        nconmax_per_world=args.con,
        njmax_per_world=args.jac,
        use_cuda_graph=False,
        seed=args.seed,
        substeps=1,  # ⚠️ was the implicit default; NOT reviewed
    )
    warp_obs = WarpFlowObservation(warp_env, resolution=args.resolution)
    WarpTorqueOSC(warp_env)  # constructed for parity of model preparation only

    cpu_fresh_images = CpuMujocoFlowImages(task, args.resolution,
                                           torch.device(args.device), model_xml)

    from mjwarp_flow_policy import FlowQwenPolicy
    policy = FlowQwenPolicy(
        args.checkpoint,
        device=torch.device(args.device),
        inference_steps=args.inference_steps,
        flow_dtype=torch.bfloat16,
        # CPU variants are pre-rotated below. MJWarp's required hflip is applied
        # explicitly in policy_chunk() so one policy instance can compare both.
        image_transform="identity",
    )
    policy.eval()
    for parameter in policy.parameters():
        parameter.requires_grad_(False)
    if policy.action_horizon != args.action_horizon:
        raise RuntimeError(
            f"action horizon mismatch: checkpoint={policy.action_horizon}, "
            f"requested={args.action_horizon}"
        )

    report = {
        "plan": plan,
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "task_language": task.language,
        "model_xml_sha256": hashlib.sha256(model_xml.encode()).hexdigest(),
        "mujoco_version": mujoco.__version__,
        "episodes": [],
    }

    accum = {v: {"action_l2": [], "action_linf": [], "gripper_linf": [],
                 "gripper_sign_flips": [], "gripper_chunk_total": [],
                 "proprio_linf": [],
                 "main_max": [], "main_mean": [], "main_frac": [],
                 "wrist_max": [], "wrist_mean": [], "wrist_frac": []}
             for v in args.variants if v != args.reference}

    latest_driver_observation = None

    def observation_for(variant):
        """Return (main_uint8, wrist_uint8, proprio_np) at the current pinned state."""
        if variant == "official_stale":
            obs = latest_driver_observation
            main = to_policy_frame_cpu(obs["agentview_image"])
            wrist = to_policy_frame_cpu(obs["robot0_eye_in_hand_image"])
            return main, wrist, flow_proprio_from_observation(obs), None, None
        if variant == "cpu_fresh":
            obs = cpu_fresh_images.observations(warp_env, phase="fresh")[0]
            main = to_policy_frame_cpu(obs["agentview_image"])
            wrist = to_policy_frame_cpu(obs["robot0_eye_in_hand_image"])
            return main, wrist, flow_proprio_from_observation(obs), None, None
        if variant == "mjwarp":
            main_t, wrist_t = warp_obs.images()
            to_u8 = lambda t: (t[0].permute(1, 2, 0).cpu().numpy() * 255.0
                               ).round().astype(np.uint8)
            return (
                to_u8(main_t),
                to_u8(wrist_t),
                warp_obs.proprio()[0].cpu().numpy(),
                main_t,
                wrist_t,
            )
        raise ValueError(variant)

    def policy_chunk(variant, observation, latent):
        main, wrist, proprio, main_t, wrist_t = observation
        if main_t is None:
            main_t = torch.from_numpy(main.astype(np.float32) / 255.0).permute(2, 0, 1)[None]
            wrist_t = torch.from_numpy(wrist.astype(np.float32) / 255.0).permute(2, 0, 1)[None]
            main_t = main_t.contiguous().to(args.device)
            wrist_t = wrist_t.contiguous().to(args.device)
        proprio_t = torch.from_numpy(np.asarray(proprio, dtype=np.float32))[None].to(
            args.device
        )
        if variant == "mjwarp":
            main_t = torch.flip(main_t, dims=(-1,))
            wrist_t = torch.flip(wrist_t, dims=(-1,))
        with torch.inference_mode():
            condition = policy.encode_observation(
                main_t, wrist_t, proprio_t, task.language
            )
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                chunk = policy.action_chunk(condition, latent=latent)
        return chunk[0].float().cpu().numpy()

    num_episodes = int(min(args.num_episodes, inits.shape[0]))
    for episode in range(num_episodes):
        # Match the official loop: reset clears robosuite's elapsed-step / done
        # bookkeeping before pinning the requested LIBERO initial state. A hard
        # reset may replace MjData, so refresh the raw references as well.
        driver_env.reset()
        sim = driver_env.env.sim
        mjm, mjd = sim.model._model, sim.data._data
        latest_driver_observation = driver_env.set_init_state(inits[episode])
        zero = np.zeros(7, dtype=np.float64)
        zero[-1] = -1.0
        for _ in range(args.settle_steps):
            latest_driver_observation, _, _, _ = driver_env.step(zero)

        steps = []
        step_index = 0
        while step_index < args.max_episode_steps:
            # Pin MJWarp to the driver's exact state before any variant is read.
            warp_env.set_state(np.asarray(mjd.qpos)[None, :],
                               np.asarray(mjd.qvel)[None, :])

            sampled = (step_index // args.action_horizon) % args.sample_every == 0
            chunks, observations = {}, {}
            chunk_index = step_index // args.action_horizon
            latent = paired_policy_latent(
                policy,
                seed=args.seed,
                episode_indices=[episode],
                init_state_indices=[episode],
                chunk_index=chunk_index,
                torch_device=torch.device(args.device),
            )
            for variant in (args.variants if sampled else [args.driver]):
                observations[variant] = observation_for(variant)
                chunks[variant] = np.asarray(
                    policy_chunk(variant, observations[variant], latent),
                    dtype=np.float64,
                )

            if sampled and args.reference in chunks:
                ref_chunk = chunks[args.reference]
                ref_main, ref_wrist, ref_proprio, _, _ = observations[args.reference]
                entry = {"step": step_index, "variants": {}}
                for variant in args.variants:
                    if variant == args.reference or variant not in chunks:
                        continue
                    main, wrist, proprio, _, _ = observations[variant]
                    stats = {
                        "action": action_stats(chunks[variant], ref_chunk),
                        "proprio_linf": float(np.max(np.abs(proprio - ref_proprio))),
                        "image_main": image_stats(main, ref_main),
                        "image_wrist": image_stats(wrist, ref_wrist),
                    }
                    entry["variants"][variant] = stats
                    bucket = accum[variant]
                    bucket["action_l2"].append(stats["action"]["l2"])
                    bucket["action_linf"].append(stats["action"]["linf"])
                    bucket["gripper_linf"].append(stats["action"]["gripper_linf"])
                    bucket["gripper_sign_flips"].append(
                        stats["action"]["gripper_sign_flips"])
                    bucket["gripper_chunk_total"].append(
                        stats["action"]["gripper_chunk_len"])
                    bucket["proprio_linf"].append(stats["proprio_linf"])
                    for cam, key in (("image_main", "main"), ("image_wrist", "wrist")):
                        if "max_abs" in stats[cam]:
                            bucket[f"{key}_max"].append(stats[cam]["max_abs"])
                            bucket[f"{key}_mean"].append(stats[cam]["mean_abs"])
                            bucket[f"{key}_frac"].append(
                                stats[cam]["changed_pixel_fraction"])
                steps.append(entry)

            # Advance the authoritative loop with the driver variant's chunk.
            executed = chunks[args.driver][: args.action_horizon]
            for action in executed:
                latest_driver_observation, _, done, _ = driver_env.step(
                    np.asarray(action, dtype=np.float64)
                )
                step_index += 1
                if done or step_index >= args.max_episode_steps:
                    break
            if done:
                break

        success = bool(official_success(checker, np.asarray(mjd.qpos),
                                        np.asarray(mjd.qvel)))
        report["episodes"].append({
            "episode": episode,
            "init_state_index": episode,
            "driver_success": success,
            "steps": steps,
        })
        print(f"  episode {episode:>2}: driver({args.driver}) success={success} "
              f"sampled_steps={len(steps)}")

    summary = {}
    for variant, bucket in accum.items():
        flips = int(np.sum(bucket["gripper_sign_flips"])) if bucket["gripper_sign_flips"] else 0
        total = int(np.sum(bucket["gripper_chunk_total"])) if bucket["gripper_chunk_total"] else 0
        summary[variant] = {
            "action_l2": aggregate(bucket["action_l2"]),
            "action_linf": aggregate(bucket["action_linf"]),
            "gripper_linf": aggregate(bucket["gripper_linf"]),
            "proprio_linf": aggregate(bucket["proprio_linf"]),
            "image_main_max_abs": aggregate(bucket["main_max"]),
            "image_main_changed_fraction": aggregate(bucket["main_frac"]),
            "image_wrist_max_abs": aggregate(bucket["wrist_max"]),
            "image_wrist_changed_fraction": aggregate(bucket["wrist_frac"]),
            "gripper_sign_flip_count": flips,
            "gripper_decisions_compared": total,
            "gripper_sign_flip_rate": (flips / total) if total else None,
        }
    report["summary_vs_reference"] = summary
    report["reference_variant"] = args.reference
    report["driver_success_rate"] = (
        sum(e["driver_success"] for e in report["episodes"]) / max(1, num_episodes))

    atomic_json_dump(report, Path(args.output))

    print(f"\nreference variant: {args.reference}")
    for variant, stats in summary.items():
        print(f"\n{variant} vs {args.reference}:")
        print(f"  action  L2   mean={stats['action_l2']['mean']:.4e} "
              f"p95={stats['action_l2']['p95']:.4e} max={stats['action_l2']['max']:.4e}")
        print(f"  action  Linf mean={stats['action_linf']['mean']:.4e} "
              f"max={stats['action_linf']['max']:.4e}")
        print(f"  gripper sign flips: {stats['gripper_sign_flip_count']}"
              f"/{stats['gripper_decisions_compared']}"
              + (f" = {stats['gripper_sign_flip_rate']*100:.2f}%"
                 if stats["gripper_sign_flip_rate"] is not None else ""))
        print(f"  proprio Linf max={stats['proprio_linf']['max']:.4e}")
        print(f"  image main  max={stats['image_main_max_abs']['max']:.0f} "
              f"changed={stats['image_main_changed_fraction']['mean']*100:.2f}%")
        print(f"  image wrist max={stats['image_wrist_max_abs']['max']:.0f} "
              f"changed={stats['image_wrist_changed_fraction']['mean']*100:.2f}%")
    print(f"\nreport -> {args.output}")

    cpu_fresh_images.close()
    warp_obs.close()
    driver_env.close()
    checker.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
