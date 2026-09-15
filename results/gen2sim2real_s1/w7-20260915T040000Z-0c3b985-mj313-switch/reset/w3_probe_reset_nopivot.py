#!/usr/bin/env python3
"""W3 open item 1: is the native/gsplat comparison actually paired?

`CLAUDE.md`'s "a config key that nothing reads is worse than a missing one"
trap is explicit that grepping for `use_fixed_reset_state_ids` and reading the
reset cursor back BOTH pass while the runtime still overlaps.  The admissible
check is the other one: fingerprint the qpos after each reset, count distinct
states, and assert the effective value equals the requested one.

This runs that check against the exact cfg `w3_closed_loop.py` builds, with the
7B policy left out, so the whole thing costs seconds and can be run twice as two
independent processes whose sequences are then compared.  Two processes is the
point -- the two arms of the W3 comparison ARE two processes, and what has to
hold is that process k's episode i starts from the same state as process j's
episode i.

Two reset modes are probed because they can disagree and only one of them is
what the closed loop executed:

  `--mode explicit` reproduces `w3_closed_loop.py:469`, `env.reset(randomize=False)`,
  where the argument wins outright and the config keys are never consulted;

  `--mode config` drops the argument so `resolve_reset_randomize` has to derive
  the answer from `use_fixed_reset_state_ids` / `use_ordered_reset_state_ids`.
  This is the mode that pins "the declared protocol is the executed one"; if it
  diverges from `explicit`, then the cfg the run JSON records is decorative.

The fingerprint is sha256 over the raw float64 qpos bytes, so it is exact rather
than tolerance-dependent, and the raw vector is kept alongside it so a mismatch
can be quantified instead of just reported.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline")
sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline/appearance")
import _modpath  # noqa: E402

_modpath.setup_remote()

import mjwarp_libero_env as mjwarp_env  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402


def fingerprint(arr) -> str:
    """sha256 over the exact float64 bytes.

    Rounding first would hide precisely the drift this probe exists to detect,
    so the bytes go in untouched.
    """
    a = np.ascontiguousarray(np.asarray(arr, np.float64).reshape(-1))
    return hashlib.sha256(a.tobytes()).hexdigest()


def build_cfg(suite: str, task_id: int, steps: int, resolution: int):
    """Copied field for field from `w3_closed_loop.py:430`.

    Copied rather than imported because importing that module would pull in the
    policy and the render service; the cfg is what matters and it is small
    enough to keep verifiably identical by eye.
    """
    return OmegaConf.create({
        "task_specs": [{"suite": suite, "task_id": task_id,
                        "training_task_slot": 0}],
        "total_num_envs": 1, "max_episode_steps": steps,
        "max_steps_per_rollout_epoch": steps, "auto_reset": False,
        "ignore_terminations": False, "seed": 20260824, "group_size": 1,
        "is_eval": True, "physics_solver": "newton",
        "newton_pivot_floor": False, "freeze_worlds_on_success": True,
        "mjwarp_compatibility": "zero_box_mesh_margins",
        "use_fixed_reset_state_ids": True, "use_ordered_reset_state_ids": True,
        "use_rel_reward": True, "reward_mode": "predicate_progress",
        "reset_gripper_open": True, "nonfinite_guard": True,
        "nonfinite_detect_only": False, "nonfinite_summary_every": 100000,
        "init_params": {"camera_heights": resolution,
                        "camera_widths": resolution},
    })


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="libero_10")
    ap.add_argument("--task-id", type=int, default=1)
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--steps", type=int, default=288)
    ap.add_argument("--resolution", type=int, default=256)
    ap.add_argument("--mode", choices=["explicit", "config", "presettle"],
                    default="explicit",
                    help="`presettle` writes the bank state and STOPS, skipping "
                         "controller.reset()+settle(), to separate a perturbed "
                         "bank draw from a non-reproducible settle")
    ap.add_argument("--cpu-judge", dest="cpu_judge", action="store_true",
                    default=True,
                    help="build the LIBERO judge env first, as the closed loop does")
    ap.add_argument("--no-cpu-judge", dest="cpu_judge", action="store_false")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    cfg = build_cfg(args.suite, args.task_id, args.steps, args.resolution)

    # The requested-vs-effective assertion the trap actually asks for.  Both
    # branches are recorded because `explicit` deliberately bypasses the config,
    # and a probe that only reported the branch it ran could not show that.
    requested = {"use_fixed_reset_state_ids": bool(cfg["use_fixed_reset_state_ids"]),
                 "use_ordered_reset_state_ids": bool(cfg["use_ordered_reset_state_ids"])}
    effective_from_cfg = mjwarp_env.resolve_reset_randomize(cfg, None)
    effective_explicit = mjwarp_env.resolve_reset_randomize(cfg, False)
    randomize_requested = not (requested["use_fixed_reset_state_ids"]
                               or requested["use_ordered_reset_state_ids"])

    env = mjwarp_env.MJWarpLiberoEnv(cfg, num_envs=1, seed_offset=0)
    sub = env.subs[0]

    # The closed loop builds this between env construction and the episode loop.
    # It touches a different simulator entirely, but replicating the ORDER costs
    # nothing and removes one way for this probe to differ from the real path.
    cpu_env = None
    if args.cpu_judge:
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import OffScreenRenderEnv
        task = benchmark.get_benchmark_dict()[args.suite]().get_task(args.task_id)
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder,
                            task.bddl_file)
        cpu_env = OffScreenRenderEnv(bddl_file_name=bddl,
                                     camera_heights=args.resolution,
                                     camera_widths=args.resolution)
        cpu_env.reset()

    rows = []
    for ep in range(args.episodes):
        t0 = time.perf_counter()
        if args.mode == "explicit":
            env.reset(randomize=False)
        elif args.mode == "config":
            env.reset()
        else:
            # The bank write alone. `MJWarpLiberoEnv.reset` runs
            # sub.env.reset -> controller.reset -> settle; calling only the first
            # leaves the nominal initial state in qpos with no physics on top of
            # it. If THIS is bit-identical across processes while the full reset
            # is not, settle is the sole noise source and the sweep is exact.
            sub.env.reset(randomize=False, advance=True)
        st = sub.env.observe(to_host=True)
        qpos = np.asarray(st["qpos"][0], np.float64).reshape(-1)
        qvel = np.asarray(st["qvel"][0], np.float64).reshape(-1)
        rows.append({
            "episode": ep,
            "reset_s": round(time.perf_counter() - t0, 3),
            "qpos_sha256": fingerprint(qpos),
            "qvel_sha256": fingerprint(qvel),
            "qpos_dim": int(qpos.size),
            "qpos": qpos.tolist(),
            "qvel_l2": float(np.linalg.norm(qvel)),
        })
        print("[reset] ep=%d qpos_sha=%s |qvel|=%.3e" % (
            ep, rows[-1]["qpos_sha256"][:12], rows[-1]["qvel_l2"]), flush=True)

    # Distinct-state count, which is the half of the trap that a stuck cursor
    # fails.  Hash equality is the right test here: two resets that landed on the
    # same bank entry produce byte-identical qpos.
    shas = [r["qpos_sha256"] for r in rows]
    distinct = len(set(shas))

    # Pairwise separation, so "distinct" is backed by a magnitude rather than by
    # a hash that would also differ at 1e-16.
    q = np.array([r["qpos"] for r in rows], np.float64)
    sep = []
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            sep.append(float(np.linalg.norm(q[i] - q[j])))

    out = {
        "probe": "w3_reset_pairing",
        "mode": args.mode,
        "suite": args.suite, "task_id": args.task_id,
        "episodes": args.episodes, "steps": args.steps,
        "cpu_judge_built": bool(args.cpu_judge),
        "pid": os.getpid(),
        "requested": requested,
        "randomize_requested": randomize_requested,
        "randomize_effective_from_cfg": bool(effective_from_cfg),
        "randomize_effective_explicit_false": bool(effective_explicit),
        "effective_equals_requested": bool(effective_from_cfg) == randomize_requested,
        "sweep_offset": int(getattr(sub.env, "_sweep_offset", -1)),
        "sweep_stride": int(getattr(sub.env, "_sweep_stride", -1)),
        "reset_cursor_after": int(getattr(sub.env, "_reset_cursor", -1)),
        "distinct_qpos": distinct,
        "qpos_sha256": shas,
        "pairwise_qpos_l2_min": min(sep) if sep else None,
        "pairwise_qpos_l2_max": max(sep) if sep else None,
        "rows": rows,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2))
    print("[w3] mode=%s distinct=%d/%d effective_equals_requested=%s cursor=%d -> %s"
          % (args.mode, distinct, args.episodes, out["effective_equals_requested"],
             out["reset_cursor_after"], args.output), flush=True)
    if cpu_env is not None:
        cpu_env.close()
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
