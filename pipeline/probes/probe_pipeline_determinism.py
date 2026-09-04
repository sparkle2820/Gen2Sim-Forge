#!/usr/bin/env python3
"""Localize run-to-run nondeterminism in the frozen Flow+MJWarp closed loop.

Why
---
N1 (5 repeats of L4 at fixed seed, fixed checkpoint, paired-episode latent) produced
successes 42/43/43/47/41.  All 10 pairwise comparisons give 5..12 discordant episodes,
mean 7.60, i.e. a 15.2% per-episode flip rate, and **16/50 = 32% of init states never
settle** across the five runs.  Back-solving 2p(1-p)=0.152*50/16 puts those unstable
episodes at p ~ 0.5: a third of the init states are decided by numerical noise.

Meanwhile the CPU-only comparison L0->L1 produced **0** discordant pairs over 50
episodes, so the CPU path is deterministic and the nondeterminism lives in the GPU
path.  This probe splits the GPU path into its two candidate sources without running
a single 220-step rollout:

  A. POLICY  -- same observation, same latent, K forward passes. Any difference is
     torch/cuDNN/cuBLAS nondeterminism (autotuning, atomic reductions, TF32).
  B. PHYSICS -- same qpos/qvel, same controls, K MJWarp worlds stepped together, and
     K repeated single-world runs. Any difference is MJWarp/warp nondeterminism
     (contact ordering, solver reductions).
  C. RENDER  -- same state, K renders. Any difference is ray-tracing nondeterminism.

Each part runs in seconds to a minute, so this is cheap enough to run alongside other
GPU work, and it answers the question the 5x ladder repeats would take hours to.

``--fix_determinism`` re-runs every part with cuDNN autotuning off, TF32 off and
deterministic algorithms on, so the same invocation both diagnoses the problem and
tests the candidate fix.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from _modpath import setup as _modpath_setup; _modpath_setup()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--flow_root", default=None)
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--task_id", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--physics_steps", type=int, default=220)
    parser.add_argument("--physics_worlds", type=int, default=8)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--inference_steps", type=int, default=16)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--con", type=int, default=1024)
    parser.add_argument("--jac", type=int, default=1600)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--parts", nargs="+", default=["policy", "physics", "render"],
                        choices=["policy", "physics", "render"])
    parser.add_argument("--use_cuda_graph", dest="use_cuda_graph",
                        action="store_true", default=True,
                        help="production L4 captures a CUDA graph; keep this on to "
                             "reproduce the real path")
    parser.add_argument("--no_cuda_graph", dest="use_cuda_graph",
                        action="store_false",
                        help="step eagerly; if this restores determinism the graph "
                             "capture/replay is the source")
    parser.add_argument("--disable_contacts", action="store_true",
                        help="decisive test for contact-ordering nondeterminism: "
                             "GPU collision detection appends contacts with atomics, "
                             "so buffer order varies run to run and float addition in "
                             "the constraint solver is not associative")
    parser.add_argument("--solver_iterations", type=int, default=None)
    parser.add_argument("--ls_iterations", type=int, default=None)
    parser.add_argument("--fix_determinism", action="store_true",
                        help="disable cuDNN autotuning + TF32, enable deterministic "
                             "algorithms, then run the same probes")
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def apply_determinism_fix():
    """The standard PyTorch determinism switches, applied before any CUDA work."""
    import torch
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        torch.use_deterministic_algorithms(True)


def backend_state() -> dict:
    import torch
    return {
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG", "<unset>"),
        "torch_version": torch.__version__,
        "deterministic_algorithms": bool(
            getattr(torch, "are_deterministic_algorithms_enabled", lambda: False)()),
    }


def tensor_spread(samples) -> dict:
    """Max/mean deviation of K samples from the first one."""
    reference = samples[0].astype(np.float64)
    deltas = [np.abs(s.astype(np.float64) - reference) for s in samples[1:]]
    if not deltas:
        return {"repeats": len(samples), "max_abs": 0.0, "mean_abs": 0.0,
                "bitwise_identical": True}
    stacked = np.stack(deltas)
    identical = all(np.array_equal(s, samples[0]) for s in samples[1:])
    return {
        "repeats": len(samples),
        "max_abs": float(stacked.max()),
        "mean_abs": float(stacked.mean()),
        "bitwise_identical": bool(identical),
        "distinct_results": int(len({s.tobytes() for s in samples})),
    }


def probe_policy(args, task, warp_env, warp_obs, policy) -> dict:
    """Same observation and latent, K forward passes.

    Mirrors the real call path used by diagnose_observation_action_gap.py:
    encode_observation() outside autocast, action_chunk() inside bf16 autocast.
    Both stages are probed separately so a difference can be blamed on the vision
    encoder (cuDNN convs) or on the flow integration (matmul/bf16) specifically.
    """
    import torch

    main, wrist = warp_obs.images()
    proprio = warp_obs.proprio()
    main = main[:1].contiguous()
    wrist = wrist[:1].contiguous()
    proprio = proprio[:1].contiguous()
    # MJWarp images need the hflip the runner applies.
    main = torch.flip(main, dims=(-1,))
    wrist = torch.flip(wrist, dims=(-1,))

    generator = torch.Generator(device=args.device)
    generator.manual_seed(args.seed)
    latent_ref = None

    conditions, chunks = [], []
    for _ in range(args.repeats):
        with torch.inference_mode():
            condition = policy.encode_observation(main, wrist, proprio, task.language)
            cond_tensor = condition[0] if isinstance(condition, (tuple, list)) else condition
            if torch.is_tensor(cond_tensor):
                conditions.append(cond_tensor.detach().float().cpu().numpy().copy())
            # One fixed latent, drawn once, reused verbatim by every repeat.
            # Shape is (batch, pred_horizon, action_dim) -- the *predicted* horizon
            # (16), not the executed chunk length (8).
            if latent_ref is None:
                latent_ref = torch.randn(
                    (1, policy.pred_horizon, policy.action_dim),
                    device=args.device, dtype=policy.integration_dtype,
                    generator=generator)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                chunk = policy.action_chunk(condition, latent=latent_ref)
        chunks.append(chunk[0].detach().float().cpu().numpy().copy())

    result = {"action_chunk": tensor_spread(chunks)}
    if conditions:
        result["encode_observation"] = tensor_spread(conditions)
    result["chunk_shape"] = list(chunks[0].shape)
    scale = float(np.percentile(np.abs(chunks[0]), 95))
    result["action_scale_p95"] = scale
    result["bitwise_identical"] = result["action_chunk"]["bitwise_identical"]
    result["distinct_results"] = result["action_chunk"]["distinct_results"]
    result["max_abs"] = result["action_chunk"]["max_abs"]
    result["repeats"] = result["action_chunk"]["repeats"]
    if scale > 0:
        result["relative_to_action_scale"] = result["max_abs"] / scale
    return result


def probe_physics(args, warp_env, qpos0, qvel0) -> dict:
    """Same state and the same fixed action sequence; identical worlds and repeats.

    Uses the production ``WarpVecEnv.step(actions)`` path so CUDA-graph capture and
    replay are exercised exactly as they are during a real rollout.
    """
    import warp as wp

    n = warp_env.N
    rng = np.random.default_rng(args.seed)
    nu = int(warp_env.mjm.nu)
    # A fixed, non-trivial action sequence, identical for every world and every run.
    actions = rng.uniform(-0.2, 0.2, size=(args.physics_steps, nu)).astype(np.float32)
    batched = [np.repeat(a[None, :], n, axis=0) for a in actions]

    def rollout():
        warp_env.set_state(np.repeat(qpos0[None, :], n, axis=0),
                           np.repeat(qvel0[None, :], n, axis=0))
        for step in range(args.physics_steps):
            warp_env.step(batched[step], return_obs=False)
        return (wp.to_torch(warp_env._d.qpos).detach().cpu().numpy().copy(),
                wp.to_torch(warp_env._d.qvel).detach().cpu().numpy().copy())

    # (1) within-run: identical worlds must stay identical to each other.
    qpos, qvel = rollout()
    within = {
        "worlds": n,
        "qpos_max_world_spread": float(np.abs(qpos - qpos[0]).max()),
        "qvel_max_world_spread": float(np.abs(qvel - qvel[0]).max()),
        "all_worlds_identical": bool(all(np.array_equal(qpos[i], qpos[0])
                                         for i in range(n))),
    }

    # (2) across-run: the same rollout repeated in the same process.
    finals = [qpos[0]]
    for _ in range(max(0, args.repeats - 1)):
        again, _ = rollout()
        finals.append(again[0])
    across = tensor_spread(finals)

    return {"within_run": within, "across_runs": across,
            "physics_steps": args.physics_steps,
            "use_cuda_graph": bool(args.use_cuda_graph)}


def probe_render(args, warp_env, warp_obs) -> dict:
    """Same state, K renders."""
    mains, wrists = [], []
    for _ in range(args.repeats):
        main, wrist = warp_obs.images()
        mains.append(main.detach().cpu().numpy().copy())
        wrists.append(wrist.detach().cpu().numpy().copy())
    return {"agentview": tensor_spread(mains), "wrist": tensor_spread(wrists)}


def main() -> int:
    args = parse_args()
    # The container has no working EGL (see integration log s3); this probe
    # needs no CPU rendering at all, so use a renderer-free ControlEnv.
    os.environ.setdefault("MUJOCO_GL", "osmesa")
    if args.fix_determinism:
        # Must happen before torch initialises CUDA context / cuBLAS workspace.
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    flow_root = args.flow_root or os.environ.get("FLOW_REPO")
    if not flow_root:
        raise SystemExit("--flow_root or $FLOW_REPO is required")
    sys.path.insert(0, flow_root)
    sys.path.insert(0, os.path.join(flow_root, "examples"))

    import torch
    import warp as wp

    if args.fix_determinism:
        apply_determinism_fix()

    from flow_mjwarp_frozen_eval import atomic_json_dump, load_task_and_inits
    from warp_flow_observation import WarpFlowObservation
    from warp_vec_env import compiled_model_copy, WarpVecEnv

    wp.init()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    task, inits = load_task_and_inits(args.suite, args.task_id)

    from libero.libero import get_libero_path
    from libero.libero.envs.env_wrapper import ControlEnv
    bddl = os.path.join(get_libero_path("bddl_files"),
                        task.problem_folder, task.bddl_file)
    # has_offscreen_renderer=False: we only need the compiled model and an init
    # state here, and the container cannot create an EGL offscreen context.
    cpu_env = ControlEnv(bddl_file_name=bddl, controller="OSC_POSE",
                         control_freq=20, use_camera_obs=False,
                         has_offscreen_renderer=False, ignore_done=True)
    cpu_env.seed(args.seed)
    cpu_env.reset()
    cpu_env.set_init_state(inits[0])
    model_xml = cpu_env.env.sim.model.get_xml()
    qpos0 = np.asarray(cpu_env.env.sim.data._data.qpos).copy()
    qvel0 = np.asarray(cpu_env.env.sim.data._data.qvel).copy()
    cpu_env.close()

    report = {
        "checkpoint": str(args.checkpoint),
        "suite": args.suite,
        "task_id": args.task_id,
        "repeats": args.repeats,
        "fix_determinism": bool(args.fix_determinism),
        "use_cuda_graph": bool(args.use_cuda_graph),
        "disable_contacts": bool(args.disable_contacts),
        "solver_iterations": args.solver_iterations,
        "ls_iterations": args.ls_iterations,
        "backend_state": backend_state(),
        "parts": {},
    }
    print("backend state:")
    for key, value in report["backend_state"].items():
        print(f"  {key:<28s} {value}")
    print()

    import mujoco as _mujoco
    wp.set_device(args.device)
    # 同 build_mjwarp_demo_dataset：XML 往返会丢 `inertiagrouprange` 并灌水质量，
    # 而这个探针的整个用途就是判定两条路径是否一致——用一个物理上不同的模型去
    # 判定一致性，判据本身就是坏的。
    warp_model = compiled_model_copy(cpu_env.env.sim.model)
    warp_env = WarpVecEnv(
        warp_model,
        args.physics_worlds,
        nconmax_per_world=args.con,
        njmax_per_world=args.jac,
        use_cuda_graph=args.use_cuda_graph,
        disable_contacts=args.disable_contacts,
        solver_iterations=args.solver_iterations,
        ls_iterations=args.ls_iterations,
        seed=args.seed,
        substeps=1,  # ⚠️ was the implicit default; NOT reviewed
    )
    warp_env.set_state(np.repeat(qpos0[None, :], args.physics_worlds, axis=0),
                       np.repeat(qvel0[None, :], args.physics_worlds, axis=0))
    warp_obs = WarpFlowObservation(warp_env, resolution=args.resolution)

    if "render" in args.parts:
        print("probing RENDER ...")
        report["parts"]["render"] = probe_render(args, warp_env, warp_obs)
        r = report["parts"]["render"]
        for cam in ("agentview", "wrist"):
            s = r[cam]
            print(f"  {cam:<10s} identical={s['bitwise_identical']}  "
                  f"distinct={s['distinct_results']}/{s['repeats']}  "
                  f"max_abs={s['max_abs']:.3e}")

    if "policy" in args.parts:
        print("probing POLICY ...")
        import torch as _torch
        from mjwarp_flow_policy import FlowQwenPolicy
        policy = FlowQwenPolicy(
            args.checkpoint,
            device=_torch.device(args.device),
            inference_steps=args.inference_steps,
            flow_dtype=_torch.bfloat16,
            image_transform="identity",
        )
        report["parts"]["policy"] = probe_policy(args, task, warp_env, warp_obs, policy)
        # Backend flags can be flipped by importing the policy module; re-read them.
        report["backend_state_after_policy_import"] = backend_state()
        s = report["parts"]["policy"]
        for stage in ("encode_observation", "action_chunk"):
            if stage in s:
                st = s[stage]
                print(f"  {stage:<20s} identical={st['bitwise_identical']}  "
                      f"distinct={st['distinct_results']}/{st['repeats']}  "
                      f"max_abs={st['max_abs']:.3e}")
        print(f"  action scale p95 = {s['action_scale_p95']:.4f}"
              + (f"   -> noise is {s['relative_to_action_scale']:.2e} x action scale"
                 if "relative_to_action_scale" in s else ""))
        if report["backend_state_after_policy_import"] != report["backend_state"]:
            print("  !! importing the policy CHANGED torch backend flags:")
            for key, before in report["backend_state"].items():
                after = report["backend_state_after_policy_import"][key]
                if before != after:
                    print(f"     {key}: {before} -> {after}")

    if "physics" in args.parts:
        print("probing PHYSICS ...")
        report["parts"]["physics"] = probe_physics(args, warp_env, qpos0, qvel0)
        w = report["parts"]["physics"]["within_run"]
        a = report["parts"]["physics"]["across_runs"]
        print(f"  within-run  all_worlds_identical={w['all_worlds_identical']}  "
              f"qpos_spread={w['qpos_max_world_spread']:.3e}")
        print(f"  across-runs identical={a['bitwise_identical']}  "
              f"distinct={a['distinct_results']}/{a['repeats']}  "
              f"max_abs={a['max_abs']:.3e}")

    verdicts = []
    p = report["parts"]
    if "policy" in p and not p["policy"]["bitwise_identical"]:
        verdicts.append("POLICY is nondeterministic")
    if "render" in p and not (p["render"]["agentview"]["bitwise_identical"]
                              and p["render"]["wrist"]["bitwise_identical"]):
        verdicts.append("RENDER is nondeterministic")
    if "physics" in p:
        if not p["physics"]["within_run"]["all_worlds_identical"]:
            verdicts.append("PHYSICS diverges across identical worlds within one run")
        if not p["physics"]["across_runs"]["bitwise_identical"]:
            verdicts.append("PHYSICS is nondeterministic across runs")
    report["verdicts"] = verdicts or ["all probed parts are bitwise deterministic"]

    atomic_json_dump(report, Path(args.output))
    print("\nverdict:")
    for v in report["verdicts"]:
        print(f"  - {v}")
    print(f"\nreport -> {args.output}")

    warp_obs.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
