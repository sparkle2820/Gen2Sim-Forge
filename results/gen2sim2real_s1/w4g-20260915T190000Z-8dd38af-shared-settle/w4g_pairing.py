"""Does sharing one settled state make the two arms start from the same place?

W3 measured the gap: the bank draw is byte-identical across processes, the qpos
AFTER `settle()` is not, and the identification margin -- the smallest distance
between two different bank entries, over the largest distance between two runs
of the SAME entry -- was about 1.3x at 20 episodes and shrinking with N. The W4
exit condition asks for >2x at 32.

Rather than chase bit-reproducibility through contact physics, the arms stop
settling twice: one run settles and writes the resulting world state, the others
restore it. This probe runs both ways, in separate processes, at N=32:

  settle   the current path -- reset, settle, and whatever the process gives
  cached   reset, then restore the settled state written by an earlier process

and reports the margin for each. Cached should put the diagonal at exactly zero,
which is not "a better number" but a different claim: the arms are identical by
construction rather than within a tolerance.

The probe loads no policy, so it is cheap and two runs of it are two processes
in the same sense the two arms of the A/B are.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline")
sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline/appearance")
sys.path.insert(0, "/root/a07_testrepo/pipeline/env")   # settle_cache lives here


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=32)
    ap.add_argument("--suite", default="libero_10")
    ap.add_argument("--task-id", type=int, default=7)
    ap.add_argument("--mode", choices=["settle", "write", "cached"], required=True)
    ap.add_argument("--cache", default="/root/w4g_settle_cache.npz")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import _modpath  # noqa: F401
    _modpath.setup_remote()
    import mjwarp_libero_env as mjwarp_env
    import settle_cache as SC
    from omegaconf import OmegaConf

    # copied field for field from `w3_probe_reset.build_cfg`, which copied it
    # from the closed loop; the arms have to be configured the same way or the
    # margin would be measuring the config difference
    cfg = OmegaConf.create({
        "task_specs": [{"suite": args.suite, "task_id": args.task_id,
                        "training_task_slot": 0}],
        # t7's expert demos have p90 = 305 steps and `_check_episode_budget`
        # refuses anything below it; 312 is the next multiple of the 8-step
        # action chunk, which is what W4 used for this task
        "total_num_envs": 1, "max_episode_steps": 312,
        "max_steps_per_rollout_epoch": 312, "auto_reset": False,
        "ignore_terminations": False, "seed": 20260824, "group_size": 1,
        "is_eval": True, "physics_solver": "newton",
        "newton_pivot_floor": True, "freeze_worlds_on_success": True,
        "mjwarp_compatibility": "zero_box_mesh_margins",
        "use_fixed_reset_state_ids": True, "use_ordered_reset_state_ids": True,
        "use_rel_reward": True, "reward_mode": "predicate_progress",
        "reset_gripper_open": True, "nonfinite_guard": True,
        "nonfinite_detect_only": False, "nonfinite_summary_every": 100000,
        "init_params": {"camera_heights": 256, "camera_widths": 256},
    })
    env = mjwarp_env.MJWarpLiberoEnv(cfg, num_envs=1, seed_offset=0)
    sub = env.subs[0]

    cached = None
    if args.mode == "cached":
        with np.load(args.cache, allow_pickle=False) as z:
            cached = {"pre": [str(s) for s in z["__pre__"]],
                      "state": {k[len("state__"):]: z[k] for k in z.files
                                if k.startswith("state__")}}

    rows, snaps, pres = [], [], []
    for ep in range(args.episodes):
        t0 = time.perf_counter()
        # the three steps `MJWarpLiberoEnv.reset` runs, so the cached arm differs
        # from the settled arm in exactly one of them and nothing else
        sub.env.reset(randomize=False, advance=True)
        pre = np.asarray(sub.env.observe(to_host=True)["qpos"][0],
                         np.float64).reshape(-1)
        pres.append(pre)
        sub.controller.reset()
        if args.mode == "cached":
            want, got = cached["pre"][ep], SC.fingerprint(pre)
            if want != got:
                raise SystemExit(
                    "episode %d drew %s but the cache was written for %s -- the "
                    "sweep is not the one the cache describes" % (ep, got[:12],
                                                                  want[:12]))
            sub.env.restore_worlds(
                {k: v[ep:ep + 1] for k, v in cached["state"].items()},
                np.array([0], dtype=np.int64))
        else:
            sub.settle()
            if args.mode == "write":
                snaps.append(sub.env.snapshot_worlds(np.array([0], np.int64)))
        sub.controller.reset()

        st = sub.env.observe(to_host=True)
        qpos = np.asarray(st["qpos"][0], np.float64).reshape(-1)
        rows.append({"episode": ep, "reset_s": round(time.perf_counter() - t0, 3),
                     "pre_sha": SC.fingerprint(pre),
                     "post_sha": SC.fingerprint(qpos),
                     "qpos": qpos.tolist()})
        print("[%s] ep=%2d pre=%s post=%s %.2fs" % (
            args.mode, ep, rows[-1]["pre_sha"][:12], rows[-1]["post_sha"][:12],
            rows[-1]["reset_s"]), flush=True)

    if args.mode == "write":
        payload = {"__schema__": np.array(SC.SCHEMA),
                   "__idx__": np.arange(len(snaps)),
                   "__pre__": np.array([SC.fingerprint(p) for p in pres])}
        for k in snaps[0]:
            payload["state__" + k] = np.concatenate([s[k] for s in snaps], axis=0)
        np.savez(args.cache, **payload)
        print("wrote %s (%d worlds, fields %s)" % (
            args.cache, len(snaps), sorted(snaps[0].keys())), flush=True)

    with open(args.out, "w") as f:
        json.dump({"probe": "w4g_pairing", "mode": args.mode,
                   "suite": args.suite, "task_id": args.task_id,
                   "episodes": args.episodes, "pid": os.getpid(),
                   "rows": rows}, f)
    print("wrote %s" % args.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
