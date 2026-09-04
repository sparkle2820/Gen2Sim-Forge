#!/usr/bin/env python3
"""`warp/warp/cpu` evaluation -- the pipeline's DESIGN INTENT configuration.

MJWarp runs the physics and the rendering the policy sees; CPU MuJoCo is
handed the resulting state and asked LIBERO's own `_check_success`. That is
what CLAUDE.md means by "MJWarp trains, CPU judges", and it is the one
configuration this repo had never actually measured:

  cpu/cpu/cpu    physics+render+judge all on CPU (a.k.a. CPU-strict)
                 -- never runs this pipeline at all
  warp/warp/warp physics+render+judge all in MJWarp
                 -- judge is `warp_libero_reward.evaluate_goal_predicates`,
                    OUR reimplementation, measured 0.9832 agreement against
                    `_check_success` on static demo replay (and never
                    re-measured under closed loop)
  warp/warp/cpu  THIS FILE

Splitting those apart matters because the two existing numbers for
libero_10/t0 under the official long.pth are 64.0% (cpu/cpu/cpu) and 0%
(warp/warp/warp), and nothing so far says how much of that gap is execution
(the arm genuinely fails in MJWarp) versus judging (it succeeded and our
predicate did not credit it).

Judge sync mechanism, and why this one:
  every control step, MJWarp's (qpos, qvel) are copied to host and written
  into a CPU LIBERO env via `set_init_state(concat([time], qpos, qvel))` --
  the same flattening `warp_policy_cpu_eval.py` already uses -- then
  `env.env._check_success()` is asked. The CPU env is used ONLY as a judge:
  its own physics is never stepped, so it cannot drift away from MJWarp's
  trajectory. `sim.forward()` is called so derived quantities (site_xpos,
  contacts) that `_check_success` reads are recomputed for the written state.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("LIBERO_ROOT", "/root/openvla-oft/LIBERO")
os.environ.setdefault("MUJOCO_GL", "osmesa")
_p = os.path.abspath(__file__)
while os.path.basename(_p) != "pipeline" and _p != "/":
    _p = os.path.dirname(_p)
sys.path.insert(0, _p)
import _modpath; _modpath.setup_remote()

import numpy as np  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


def build_cpu_judge(suite: str, task_id: int, resolution: int = 256):
    """A CPU LIBERO env used only to answer `_check_success`."""
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    task = benchmark.get_benchmark_dict()[suite]().get_task(task_id)
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env = OffScreenRenderEnv(bddl_file_name=bddl,
                             camera_heights=resolution, camera_widths=resolution)
    env.reset()
    return env, task


def judge(cpu_env, qpos: np.ndarray, qvel: np.ndarray) -> bool:
    """Write MJWarp's state into the CPU env and ask LIBERO's own checker.

    `set_init_state` -> `sim.forward()` (NOT `sim.step()`): forward recomputes
    site_xpos / contacts for the written state without advancing CPU physics,
    so the verdict is about MJWarp's trajectory, not a CPU continuation of it.
    """
    flat = np.concatenate(([0.0], np.asarray(qpos, dtype=np.float64).reshape(-1),
                           np.asarray(qvel, dtype=np.float64).reshape(-1)))
    cpu_env.set_init_state(flat)
    cpu_env.env.sim.forward()
    return bool(cpu_env.env._check_success())


def run_task(policy, suite: str, task_id: int, episodes: int, steps: int,
             solver: str, resolution: int, early_stop: bool = False) -> dict:
    import mjwarp_libero_env as mjwarp_env

    cfg = OmegaConf.create({
        "task_specs": [{"suite": suite, "task_id": task_id, "training_task_slot": 0}],
        "total_num_envs": 1, "max_episode_steps": steps,
        "max_steps_per_rollout_epoch": steps, "auto_reset": False,
        "ignore_terminations": False, "seed": 20260824, "group_size": 1,
        "is_eval": True, "physics_solver": solver,
        "newton_pivot_floor": True, "freeze_worlds_on_success": True,
        "mjwarp_compatibility": "zero_box_mesh_margins",
        "use_fixed_reset_state_ids": True, "use_ordered_reset_state_ids": True,
        "use_rel_reward": True, "reward_mode": "predicate_progress",
        "reset_gripper_open": True, "nonfinite_guard": True,
        "nonfinite_detect_only": False, "nonfinite_summary_every": 100000,
        "init_params": {"camera_heights": resolution, "camera_widths": resolution},
    })
    env = mjwarp_env.MJWarpLiberoEnv(cfg, num_envs=1, seed_offset=0)
    sub = env.subs[0]
    cpu_env, task = build_cpu_judge(suite, task_id, resolution)

    rows = []
    for ep in range(episodes):
        obs = env.reset(randomize=False)
        obs = obs[0] if isinstance(obs, tuple) else obs
        cpu_ok = warp_ok = False
        done_steps = 0
        while done_steps < steps:
            with torch.no_grad():
                action, _ = policy.predict_action_batch(
                    env_obs=obs, do_sample=False,
                    calculate_logprobs=False, calculate_values=False)
            act = action.detach().cpu().float()
            if act.ndim == 2:
                act = act.unsqueeze(1)
            obs_list, _, _, _, _ = env.chunk_step(act)
            obs = obs_list[-1] if isinstance(obs_list, list) else obs_list
            done_steps += act.shape[1]

            st = sub.env.observe(to_host=True)
            if judge(cpu_env, st["qpos"][0], st["qvel"][0]):
                cpu_ok = True
            if bool(np.asarray(env._success_once.cpu()).reshape(-1)[0]):
                warp_ok = True
            # Early stop is OFF by default. Stopping the instant the CPU
            # judge fires would truncate the trajectory before the warp judge
            # had its chance, so the two columns would no longer be two
            # verdicts on the SAME trajectory -- which is the entire point of
            # recording them together. Full horizon also matches how the
            # existing warp/warp/warp numbers (t0: 0/10 official, 3/20
            # fine-tuned) were produced, so the columns stay comparable to
            # those.
            if early_stop and cpu_ok and warp_ok:
                break
        rows.append({"episode": ep, "cpu_judge": cpu_ok,
                     "warp_judge": warp_ok, "steps": done_steps})
        print(f"[wwc] {suite}/t{task_id} ep{ep} cpu={cpu_ok} warp={warp_ok} "
              f"steps={done_steps}", flush=True)

    env.close()
    cpu_env.close()
    n = len(rows)
    return {
        "suite": suite, "task_id": task_id, "language": task.language,
        "episodes": n,
        "cpu_judge_successes": sum(r["cpu_judge"] for r in rows),
        "warp_judge_successes": sum(r["warp_judge"] for r in rows),
        "cpu_judge_rate": sum(r["cpu_judge"] for r in rows) / n,
        "warp_judge_rate": sum(r["warp_judge"] for r in rows) / n,
        "rows": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--policy", required=True, choices=("turbovla", "openvla_oft"))
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--suites", nargs="*", default=list(SUITES))
    ap.add_argument("--task-ids", default="", help="comma list; empty = all 10")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--steps", type=int, default=528)
    ap.add_argument("--solver", default="newton", choices=("newton", "cg"))
    ap.add_argument("--resolution", type=int, default=256)
    ap.add_argument("--output", required=True)
    ap.add_argument("--gl-clamp-order", default="1", choices=("0", "1"),
                    help="MuJoCo-order shading (clamp light sum BEFORE "
                         "modulating the texture). Default 1. At 0 the table "
                         "blows out white on the four mjLIGHT_DIRECTIONAL "
                         "tasks; measured cost on libero_10/t2 with the "
                         "official OpenVLA-OFT checkpoint: 12/20 at 0 vs "
                         "20/20 at 1 (n=20). Recorded into the output JSON so "
                         "a result can never be read without knowing which "
                         "shader produced its frames.")
    ap.add_argument("--early-stop", action="store_true",
                    help="stop an episode once BOTH judges have fired "
                         "(default: always run the full horizon, so each "
                         "judge sees the identical trajectory)")
    args = ap.parse_args()

    # Set BEFORE the env (and thus WarpFlowObservation) is constructed.
    # run_suite_eval.sh already exports this; this script is standalone and
    # must not inherit whatever the shell happened to have.
    os.environ["MJWARP_GL_CLAMP_ORDER"] = args.gl_clamp_order

    torch.cuda.set_device(0)
    torch.cuda.init()

    if args.policy == "turbovla":
        import rlinf_turbovla_policy as tvp
        cfg = OmegaConf.create({
            "model_type": "turbovla", "precision": "fp32",
            "ckpt_path": args.checkpoint, "model_path": args.checkpoint,
            "dinov3_path": "/root/turbovla_assets/weights/dinov3-vitb16-pretrain-lvd1689m",
            "bert_path": "/root/turbovla_assets/weights/bert-base-uncased",
            "action_dim": 7, "num_action_chunks": 12, "chunk_size": 12, "state_dim": 8,
            "policy_kind": "residual", "residual_scale": 0.3, "init_log_std": -2.0,
            "residual_hidden": 256, "residual_init_checkpoint": None,
            "twin_critic": True, "add_value_head": True, "state_dependent_std": False,
            "is_lora": False, "lora_path": None, "load_to_device": True,
            "value_type": "action_level", "image_transform": "mjwarp_hflip",
        })
        policy = tvp.build_from_cfg(cfg, torch_dtype=torch.float32).cuda().eval()
    else:
        import openvla_oft_policy as ovp
        # MJWarp frames -> policy convention. Stated, never defaulted: the
        # TurboVLA path measured 0/16 from omitting exactly this, and this
        # bridge measured 0/20 on libero_10/t0 before the omission was found.
        policy = ovp.build_from_cfg(args.checkpoint, image_transform="mjwarp_hflip")

    task_ids = ([int(x) for x in args.task_ids.split(",") if x.strip()]
                if args.task_ids else list(range(10)))
    out = {"policy": args.policy, "checkpoint": args.checkpoint,
           "config": "warp/warp/cpu", "solver": args.solver,
           "gl_clamp_order": args.gl_clamp_order,
           "episodes_per_task": args.episodes, "steps": args.steps, "tasks": []}
    outp = Path(args.output)
    outp.parent.mkdir(parents=True, exist_ok=True)

    for suite in args.suites:
        for tid in task_ids:
            r = run_task(policy, suite, tid, args.episodes, args.steps,
                         args.solver, args.resolution,
                         early_stop=args.early_stop)
            out["tasks"].append(r)
            print(f"[wwc] DONE {suite}/t{tid} cpu={r['cpu_judge_rate']:.2f} "
                  f"warp={r['warp_judge_rate']:.2f}", flush=True)
            # Write incrementally: a 40-task run must not lose everything to a
            # crash at task 39, and the host has gone down mid-run before.
            outp.write_text(json.dumps(out, indent=1) + "\n")
    print("[wwc] ALL_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
