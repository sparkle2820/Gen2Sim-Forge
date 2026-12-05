#!/usr/bin/env python3
"""The conventional-MuJoCo side of the four-suite table.

Same checkpoint as the MJWarp arm (``turbovla_step_2200.pth``), same LIBERO
initial states, run through the upstream CPU MuJoCo evaluation loop
(``vla_adapter.rollout``): official ``OffScreenRenderEnv``, robosuite
``OSC_POSE``, official ``done``/``_check_success`` semantics.

Two things this wrapper adds, and why:

**Matched horizon, without giving up the official one.**  The MJWarp arm runs
528 control steps for every suite; upstream CPU runs a per-suite limit
(spatial 220, object 280, goal 300, libero_10 520).  Comparing them directly
would confound the engine with the step budget on three suites out of four.
Rather than assume the difference is negligible, this runs CPU at 528 and
records the control step at which each episode succeeded, so **one run yields
both numbers**: success under 528 (paired with MJWarp) and success under the
official limit (comparable to the published 92.0% spatial figure).  If the two
agree, the horizon was never a confound and the comparison is clean; if they
differ, the size of the difference is measured rather than argued about.

**Episode-level records.**  Upstream writes per-task totals only.  A paired
comparison against the MJWarp arm needs per-episode outcomes keyed by initial
state index, because both sides consume initial states in index order.

Only ``_run_episode`` is wrapped -- a leaf function.  ``eval_libero`` keeps its
own per-task ``set_seed_everywhere`` contract, which is what reproduces the
released numbers; re-implementing that loop here would silently break it.

Usage:
    run_cpu_mujoco_comparator.py --suite libero_goal --episodes 20 --output out.json
    run_cpu_mujoco_comparator.py --selfcheck
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

CKPT = "/root/mujoco_warp_artifacts/turbovla_mjwarp_ft_20260809/ckpt/turbovla_step_2200.pth"
MJWARP_HORIZON = 528
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


def wilson(successes: int, total: int, z: float = 1.959963984540054):
    if total <= 0:
        raise ValueError("Wilson interval requires a positive denominator")
    p = successes / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    margin = z * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total)) / denom
    return center - margin, center + margin


def summarize(records: list, official_limit: int) -> dict:
    """Fold per-episode records into both horizons.

    ``records`` are ``{"task_id", "episode", "success", "steps"}`` in the order
    episodes ran.  ``steps`` is the number of policy-controlled steps executed
    before ``done``; an episode counts under the official limit only if it
    succeeded at or before that many steps.
    """
    per_task: dict = {}
    for row in records:
        task = per_task.setdefault(
            int(row["task_id"]),
            {"episodes": 0, "successes_528": 0, "successes_official": 0,
             "success_steps": []},
        )
        task["episodes"] += 1
        if row["success"]:
            task["successes_528"] += 1
            task["success_steps"].append(int(row["steps"]))
            if int(row["steps"]) <= official_limit:
                task["successes_official"] += 1

    for task in per_task.values():
        n = task["episodes"]
        for key, field in (("successes_528", "528"), ("successes_official", "official")):
            low, high = wilson(task[key], n)
            task[f"success_rate_{field}"] = task[key] / n
            task[f"wilson95_{field}"] = [low, high]
        steps = task["success_steps"]
        task["max_success_step"] = max(steps) if steps else None

    total = sum(t["episodes"] for t in per_task.values())
    s528 = sum(t["successes_528"] for t in per_task.values())
    soff = sum(t["successes_official"] for t in per_task.values())
    beyond = s528 - soff
    return {
        "per_task": {str(k): v for k, v in sorted(per_task.items())},
        "episodes": total,
        "successes_528": s528,
        "successes_official": soff,
        "success_rate_528": s528 / total if total else None,
        "success_rate_official": soff / total if total else None,
        "wilson95_528": list(wilson(s528, total)) if total else None,
        "wilson95_official": list(wilson(soff, total)) if total else None,
        # The whole point of running at 528: if this is 0, the horizon
        # difference between the two engines never mattered.
        "successes_only_beyond_official_limit": beyond,
        "official_limit": official_limit,
    }


def selfcheck() -> int:
    """The summariser has to be able to go red before it is trusted."""
    print("=== 自检 ===")
    fails = 0

    # 一个任务，4 个 episode：2 个在限内成功，1 个超限成功，1 个失败
    records = [
        {"task_id": 0, "episode": 0, "success": True, "steps": 100},
        {"task_id": 0, "episode": 1, "success": True, "steps": 200},
        {"task_id": 0, "episode": 2, "success": True, "steps": 400},
        {"task_id": 0, "episode": 3, "success": False, "steps": 528},
    ]
    out = summarize(records, official_limit=220)
    print(f"  528 口径 {out['successes_528']}/4，官方口径 {out['successes_official']}/4，"
          f"仅超限成功 {out['successes_only_beyond_official_limit']}")
    if out["successes_528"] != 3:
        print("  FAIL: 528 口径应为 3"); fails += 1
    if out["successes_official"] != 2:
        print("  FAIL: 官方口径应为 2（400 步那次超了 220）"); fails += 1
    if out["successes_only_beyond_official_limit"] != 1:
        print("  FAIL: 超限成功数应为 1"); fails += 1

    # 全部在限内成功 → 两个口径必须一致，超限计数为 0
    same = [{"task_id": 1, "episode": i, "success": True, "steps": 50} for i in range(5)]
    out2 = summarize(same, official_limit=220)
    if out2["success_rate_528"] != out2["success_rate_official"]:
        print("  FAIL: 均在限内时两口径应相同"); fails += 1
    if out2["successes_only_beyond_official_limit"] != 0:
        print("  FAIL: 均在限内时超限计数应为 0"); fails += 1

    # 失败 episode 不得进入任何分子，但必须留在分母里
    allfail = [{"task_id": 2, "episode": i, "success": False, "steps": 528}
               for i in range(3)]
    out3 = summarize(allfail, official_limit=300)
    if out3["successes_528"] or out3["successes_official"]:
        print("  FAIL: 全失败不应产生成功"); fails += 1
    if out3["episodes"] != 3:
        print("  FAIL: 失败 episode 必须留在分母"); fails += 1

    try:
        wilson(0, 0)
        print("  FAIL: 零分母应当抛错"); fails += 1
    except ValueError:
        pass

    print("ALL PASS" if not fails else f"{fails} FAILURE(S)")
    return 1 if fails else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--suite", choices=SUITES)
    ap.add_argument("--episodes", type=int, default=20,
                    help="每任务 episode 数；与 MJWarp 臂一致时两侧用同一批初始状态")
    ap.add_argument("--checkpoint", default=CKPT)
    ap.add_argument("--horizon", type=int, default=MJWARP_HORIZON)
    ap.add_argument("--seed", type=int, default=7,
                    help="上游发布 500-episode 成绩所用的 seed")
    ap.add_argument("--precision", default="bf16", choices=("bf16", "fp32"))
    ap.add_argument("--solver", choices=("asset", "pgs", "cg", "newton"),
                    default="asset",
                    help="覆盖资产指定的约束求解器。LIBERO 的 MJCF 写的是 PGS，"
                         "而 MJWarp 不支持 PGS、只能跑 CG/Newton —— 用 cg 在 CPU "
                         "上重跑，就能把「求解器替换」与「MJWarp 碰撞实现」分开")
    ap.add_argument("--stats-path",
                    default="/root/TurboVLA/experiments/libero/configs/libero_all4_stats.json",
                    help="动作归一化统计；必须与训练所用的一致")
    ap.add_argument("--task-ids", default="",
                    help="逗号分隔的 task id 子集；留空跑该 suite 全部 10 个")
    ap.add_argument("--output", required=False)
    args = ap.parse_args()

    if args.selfcheck:
        return selfcheck()
    if not args.suite or not args.output:
        ap.error("--suite 和 --output 在非自检模式下必填")

    sys.path.insert(0, "/root/TurboVLA/third_party/vla_adapter")
    import vla_adapter.rollout as R

    official_limit = R.TASK_MAX_STEPS[args.suite]
    R.TASK_MAX_STEPS[args.suite] = args.horizon

    # 求解器覆盖：包装 env 工厂，在场景编译完成后改 mjModel。放在这里而不是改
    # XML，是为了让被改的东西只有 opt.solver 一个字段，可核对、可回退。
    solver_applied = {"count": 0}
    if args.solver != "asset":
        import mujoco as _mj
        _want = {"pgs": _mj.mjtSolver.mjSOL_PGS,
                 "cg": _mj.mjtSolver.mjSOL_CG,
                 "newton": _mj.mjtSolver.mjSOL_NEWTON}[args.solver]
        _make = R._make_libero_env

        def _make_with_solver(task, cfg_in):
            env, desc = _make(task, cfg_in)
            model = env.env.sim.model._model
            model.opt.solver = int(_want)
            solver_applied["count"] += 1
            return env, desc

        R._make_libero_env = _make_with_solver

    records: list = []
    original = R._run_episode

    def recording_run_episode(cfg, env, policy, task_description, initial_state,
                              *rest, **kwargs):
        success, images, actions = original(
            cfg, env, policy, task_description, initial_state, *rest, **kwargs
        )
        records.append({"success": bool(success), "steps": len(actions)})
        return success, images, actions

    R._run_episode = recording_run_episode

    cfg = R.GenerateConfig(
        ckpt_path=args.checkpoint,
        libero_root=os.environ.get("LIBERO_ROOT", "/root/openvla-oft/LIBERO"),
        dinov3_path="/root/turbovla_assets/weights/dinov3-vitb16-pretrain-lvd1689m",
        bert_path="/root/turbovla_assets/weights/bert-base-uncased",
        # Upstream defaults this to a path relative to the TurboVLA repo root;
        # resolve it absolutely so the run does not depend on the cwd.
        stats_path=args.stats_path,
        task_suite_name=args.suite,
        task_ids=args.task_ids,
        num_trials_per_task=args.episodes,
        seed=args.seed,
        precision=args.precision,
    )
    R.eval_libero(cfg)

    # eval_libero walks the requested task ids IN THE GIVEN ORDER, `episodes`
    # episodes each, so the recorded order reconstructs (task_id, episode).
    # The ids must come from the request, not from range(): with a subset like
    # "4,6,2" the rows would otherwise be relabelled 0,1,2 and silently
    # attributed to the wrong tasks.
    if args.task_ids:
        task_ids = [int(x.strip()) for x in args.task_ids.split(",") if x.strip()]
    else:
        task_ids = list(range(len(records) // args.episodes))
    expected = len(task_ids) * args.episodes
    if expected != len(records) or len(records) % args.episodes:
        raise RuntimeError(
            f"E_CPU_EVAL_INCOMPLETE: {len(records)} episodes recorded, not a whole "
            f"number of {args.episodes}-episode tasks"
        )
    for index, row in enumerate(records):
        row["task_id"] = task_ids[index // args.episodes]
        row["episode"] = index % args.episodes

    summary = summarize(records, official_limit)
    summary.update({
        "schema_version": 1,
        "engine": "cpu_mujoco_official_libero",
        "suite": args.suite,
        "checkpoint": args.checkpoint,
        "horizon_used": args.horizon,
        "seed": args.seed,
        "solver_override": args.solver,
        "solver_envs_patched": solver_applied["count"],
        "precision": args.precision,
        "episodes_per_task": args.episodes,
        "records": records,
    })
    Path(args.output).write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(f"CPU_EVAL_RESULT suite={args.suite} "
          f"528={summary['successes_528']}/{summary['episodes']} "
          f"official={summary['successes_official']}/{summary['episodes']} "
          f"only_beyond={summary['successes_only_beyond_official_limit']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
