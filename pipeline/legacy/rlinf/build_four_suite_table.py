#!/usr/bin/env python3
"""Assemble the four-suite MJWarp table, and pair it against CPU MuJoCo.

Inputs are the per-suite result JSONs written by ``rlinf_suite_frozen_eval.py``
(two repeats per suite) and, optionally, the CPU MuJoCo comparator JSONs from
``run_cpu_mujoco_comparator.py``.

Three rules this script enforces rather than trusts:

1. **A missing or failed run is reported as missing, never as zero.**  Folding
   an absent suite into the denominator, or scoring it 0%, is the exact shape
   this repo has retracted results over before.  Missing suites are listed and
   the overall line is marked INCOMPLETE.

2. **Repeats are checked for identical configuration before being compared.**
   Two runs that differ in checkpoint, solver, seed, sampling or clamp are not
   repeats, and the difference between them is not a noise floor.

3. **The MJWarp/CPU comparison is only drawn at a matched horizon.**  The CPU
   comparator records both its 528-step and official-limit numbers; only the
   528 column is paired here, because the MJWarp arm records episode-level
   success without the step at which it occurred and therefore has no
   official-limit number to compare.

Usage:
    build_four_suite_table.py --runtime /root/rlinf_run --arm base --solver newton
    build_four_suite_table.py --selfcheck
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
TAGS = ("r1", "r2")
# Fields that must match for two runs to be repeats rather than variants.
IDENTITY = ("suite", "arm", "plan_sha256", "trunk_checkpoint_sha256",
            "checkpoint_sha256", "physics_solver", "do_sample", "seed",
            "gl_clamp_order", "total_envs", "eval_epochs")


def wilson(successes: int, total: int, z: float = 1.959963984540054):
    if total <= 0:
        raise ValueError("Wilson interval requires a positive denominator")
    p = successes / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    margin = z * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total)) / denom
    return center - margin, center + margin


def identity_diffs(a: dict, b: dict) -> list:
    return [f"{k}: {a.get(k, '<缺失>')!r} vs {b.get(k, '<缺失>')!r}"
            for k in IDENTITY if a.get(k) != b.get(k)]


def load_runs(runtime: Path, arm: str, solver: str = "newton") -> tuple:
    """Return (present, missing).  A run that failed is missing, not zero."""
    present, missing = {}, []
    for suite in SUITES:
        for tag in TAGS:
            path = runtime / f"suite_eval_{suite}_{arm}_{solver}_{tag}.json"
            if not path.exists() or not path.stat().st_size:
                missing.append(f"{suite}/{tag} (无结果文件)")
                continue
            try:
                present[(suite, tag)] = json.loads(path.read_text())
            except json.JSONDecodeError as exc:
                missing.append(f"{suite}/{tag} (JSON 损坏: {exc})")
    return present, missing


def suite_rows(present: dict) -> dict:
    """Per suite: each repeat, their noise, and the pooled figure."""
    rows = {}
    for suite in SUITES:
        a, b = present.get((suite, "r1")), present.get((suite, "r2"))
        if a is None and b is None:
            continue
        row = {"repeats": {}, "noise": None, "pooled": None, "identity_ok": None}
        for tag, run in (("r1", a), ("r2", b)):
            if run is None:
                continue
            row["repeats"][tag] = {
                "successes": int(run["successes"]),
                "episodes": int(run["episodes"]),
                "success_rate": run["success_rate"],
                "wilson95": run["wilson95"],
            }
        if a is not None and b is not None:
            diffs = identity_diffs(a, b)
            row["identity_ok"] = not diffs
            row["identity_diffs"] = diffs
            if not diffs:
                deltas = []
                for key in sorted(set(a["per_task"]) | set(b["per_task"])):
                    pa, pb = a["per_task"].get(key), b["per_task"].get(key)
                    if pa and pb:
                        deltas.append(abs(int(pb["successes"]) - int(pa["successes"])))
                sa, sb = int(a["successes"]), int(b["successes"])
                ea = int(a["episodes"])
                row["noise"] = {
                    "max_task_delta": max(deltas) if deltas else None,
                    "mean_task_delta": (sum(deltas) / len(deltas)) if deltas else None,
                    "overall_pp": (sb - sa) / ea * 100 if ea else None,
                }
                pooled_s, pooled_e = sa + sb, ea + int(b["episodes"])
                low, high = wilson(pooled_s, pooled_e)
                row["pooled"] = {
                    "successes": pooled_s, "episodes": pooled_e,
                    "success_rate": pooled_s / pooled_e, "wilson95": [low, high],
                }
        rows[suite] = row
    return rows


def pass_total(present: dict, tag: str) -> dict | None:
    """The 800-episode figure for one full pass, or None if it is incomplete."""
    runs = [present.get((suite, tag)) for suite in SUITES]
    if any(run is None for run in runs):
        return None
    s = sum(int(r["successes"]) for r in runs)
    e = sum(int(r["episodes"]) for r in runs)
    low, high = wilson(s, e)
    return {"successes": s, "episodes": e, "success_rate": s / e,
            "wilson95": [low, high]}


def pair_against_cpu(present: dict, cpu: dict) -> dict:
    """Per-task MJWarp - CPU at the matched 528-step horizon."""
    out = {}
    for suite, cpu_run in cpu.items():
        mj = present.get((suite, "r1"))
        if mj is None:
            continue
        rows, wins, losses, ties = [], 0, 0, 0
        for key in mj["task_order"]:
            task_id = key.split("/")[-1]
            cpu_task = cpu_run["per_task"].get(task_id)
            if cpu_task is None:
                continue
            mj_task = mj["per_task"][key]
            # Rates, because the two sides may use different episode counts.
            d = mj_task["success_rate"] - cpu_task["success_rate_528"]
            rows.append({
                "task": key,
                "mjwarp": f"{mj_task['successes']}/{mj_task['episodes']}",
                "cpu_528": f"{cpu_task['successes_528']}/{cpu_task['episodes']}",
                "delta_pp": d * 100,
            })
            wins += d > 0
            losses += d < 0
            ties += d == 0
        out[suite] = {"per_task": rows, "mjwarp_better": wins,
                      "cpu_better": losses, "tied": ties}
    return out


def render(rows: dict, present: dict, missing: list, cpu: dict) -> str:
    lines = []
    lines.append("=" * 72)
    lines.append("四套 MJWarp 管线成绩表（frozen TurboVLA, 残差恒零, do_sample=0）")
    lines.append("=" * 72)

    lines.append("")
    lines.append(f"{'suite':<16}{'r1':>10}{'r2':>10}{'合并':>12}{'噪声(最大/整体)':>20}")
    lines.append("-" * 72)
    for suite in SUITES:
        row = rows.get(suite)
        if row is None:
            lines.append(f"{suite:<16}{'—— 未跑 ——':>40}")
            continue
        r1 = row["repeats"].get("r1")
        r2 = row["repeats"].get("r2")
        c1 = f"{r1['successes']}/{r1['episodes']}" if r1 else "—"
        c2 = f"{r2['successes']}/{r2['episodes']}" if r2 else "—"
        if row["pooled"]:
            p = row["pooled"]
            pooled = f"{p['success_rate']*100:.1f}%"
        else:
            pooled = "—"
        if row["noise"]:
            n = row["noise"]
            noise = f"{n['max_task_delta']} ep / {n['overall_pp']:+.2f} pp"
        elif row.get("identity_diffs"):
            noise = "配置不同，拒绝"
        else:
            noise = "—"
        lines.append(f"{suite:<16}{c1:>10}{c2:>10}{pooled:>12}{noise:>20}")

    lines.append("-" * 72)
    for tag in TAGS:
        total = pass_total(present, tag)
        if total is None:
            lines.append(f"{tag} 全套 800 episode : 不完整，不给合计")
        else:
            low, high = total["wilson95"]
            lines.append(
                f"{tag} 全套 : {total['successes']}/{total['episodes']} = "
                f"{total['success_rate']*100:.2f}%  "
                f"Wilson95 [{low*100:.2f}, {high*100:.2f}]"
            )

    if any(r.get("identity_diffs") for r in rows.values()):
        lines.append("")
        lines.append("⚠️ 以下 suite 的两跑配置不一致，其差值不是噪声底：")
        for suite, row in rows.items():
            for d in row.get("identity_diffs", []):
                lines.append(f"   {suite}: {d}")

    if cpu:
        lines.append("")
        lines.append("=" * 72)
        lines.append("对照常规 CPU MuJoCo（同 checkpoint，同初始状态，均 528 步）")
        lines.append("=" * 72)
        paired = pair_against_cpu(present, cpu)
        for suite, block in paired.items():
            lines.append("")
            lines.append(f"-- {suite}: MJWarp 优 {block['mjwarp_better']} / "
                         f"CPU 优 {block['cpu_better']} / 平 {block['tied']}")
            lines.append(f"   {'task':<24}{'MJWarp':>10}{'CPU':>10}{'差(pp)':>10}")
            for r in block["per_task"]:
                lines.append(f"   {r['task']:<24}{r['mjwarp']:>10}"
                             f"{r['cpu_528']:>10}{r['delta_pp']:>+10.1f}")
    else:
        lines.append("")
        lines.append("⚫ 未提供 CPU MuJoCo 对照结果，本表只有 MJWarp 一侧。")

    if missing:
        lines.append("")
        lines.append("⚠️ INCOMPLETE —— 下列跑没有结果，**未**按 0% 计入：")
        for m in missing:
            lines.append(f"   {m}")
        lines.append("   崩溃或未完成的跑不是 success=0 的跑。")
    return "\n".join(lines)


def selfcheck() -> int:
    print("=== 自检 ===")
    fails = 0

    def mk(suite, successes, tag_seed=0):
        n = len(successes)
        return {
            "suite": suite, "arm": "base", "plan_sha256": "p",
            "trunk_checkpoint_sha256": "t", "checkpoint_sha256": None,
            "physics_solver": "cg", "do_sample": False, "seed": 1,
            "gl_clamp_order": "1", "total_envs": 40, "eval_epochs": 5,
            "successes": sum(successes), "episodes": 20 * n,
            "success_rate": sum(successes) / (20 * n),
            "wilson95": [0.0, 1.0],
            "task_order": [f"{suite}/{i}" for i in range(n)],
            "per_task": {f"{suite}/{i}": {"successes": s, "episodes": 20,
                                          "success_rate": s / 20}
                         for i, s in enumerate(successes)},
        }

    print("\n[1] 缺套时不得给出合计，且必须列为 INCOMPLETE")
    present = {("libero_spatial", "r1"): mk("libero_spatial", [10] * 10)}
    if pass_total(present, "r1") is not None:
        print("  FAIL: 只有一套却给了 800 合计"); fails += 1
    text = render(suite_rows(present), present, ["libero_goal/r1 (无结果文件)"], {})
    if "INCOMPLETE" not in text or "未**按 0%" not in text:
        print("  FAIL: 缺失未被标为 INCOMPLETE"); fails += 1

    print("[2] 两跑配置不同 → 拒绝当作噪声底")
    a = mk("libero_goal", [10] * 10)
    b = mk("libero_goal", [11] * 10); b["seed"] = 999
    rows = suite_rows({("libero_goal", "r1"): a, ("libero_goal", "r2"): b})
    if rows["libero_goal"]["noise"] is not None:
        print("  FAIL: 配置不同却算了噪声"); fails += 1
    if not rows["libero_goal"]["identity_diffs"]:
        print("  FAIL: 未报告配置差异"); fails += 1

    print("[3] 同配置两跑 → 噪声与合并正确")
    a = mk("libero_10", [10] * 10)
    b = mk("libero_10", [10] * 9 + [15])
    rows = suite_rows({("libero_10", "r1"): a, ("libero_10", "r2"): b})
    noise = rows["libero_10"]["noise"]
    if noise["max_task_delta"] != 5:
        print(f"  FAIL: 最大逐任务差应为 5，得到 {noise['max_task_delta']}"); fails += 1
    pooled = rows["libero_10"]["pooled"]
    if pooled["successes"] != 205 or pooled["episodes"] != 400:
        print(f"  FAIL: 合并应为 205/400，得到 "
              f"{pooled['successes']}/{pooled['episodes']}"); fails += 1

    print("[4] 完整四套 → 给出 800 合计")
    full = {}
    for suite in SUITES:
        full[(suite, "r1")] = mk(suite, [10] * 10)
    total = pass_total(full, "r1")
    if total is None or total["episodes"] != 800 or total["successes"] != 400:
        print(f"  FAIL: 应为 400/800，得到 {total}"); fails += 1

    print("[5] CPU 配对用 528 口径，不用官方口径")
    cpu = {"libero_10": {"per_task": {
        str(i): {"successes_528": 15, "successes_official": 3, "episodes": 20,
                 "success_rate_528": 0.75, "success_rate_official": 0.15}
        for i in range(10)}}}
    paired = pair_against_cpu({("libero_10", "r1"): mk("libero_10", [10] * 10)}, cpu)
    d = paired["libero_10"]["per_task"][0]["delta_pp"]
    if abs(d - (50.0 - 75.0)) > 1e-9:
        print(f"  FAIL: 应按 528 口径得 -25.0 pp，得到 {d}"); fails += 1

    print("\n" + ("ALL PASS" if not fails else f"{fails} FAILURE(S)"))
    return 1 if fails else 0


def load_cpu_dir(cpu_dir: str) -> dict:
    """Load the canonical per-suite CPU-strict comparator outputs.

    Bug this closes (found 2026-08-29 while building the post-fix four-suite
    table): the old code globbed EVERY `cpu_eval_*.json` in the directory and
    did `cpu[run["suite"]] = run` for each match in sorted-filename order.
    `run_cpu_mujoco_comparator.py`'s ad hoc/diagnostic runs
    (`cpu_eval_libero_10_probe.json`, `..._solverCG.json`, `cpu_eval_t0_only.json`
    -- scoped to 3, 2, and 1 of libero_10's 10 tasks respectively) all carry
    `"suite": "libero_10"` same as the real 10-task baseline
    `cpu_eval_libero_10.json`. Sorted alphabetically, `cpu_eval_t0_only.json`
    loads LAST and silently overwrote the full baseline -- the paired table
    quietly dropped from 10 libero_10 rows to 1, with no error, no warning,
    and a plausible-looking (not empty) output. Exactly the "last-write-wins
    on a shared key" pattern CLAUDE.md's Known Traps already lists twice
    (per-task attribution, the config key nobody reads) -- worth naming as
    a third instance rather than silently patching around it.

    Fixed two ways: (1) only the canonical `cpu_eval_<suite>.json` filename
    is loaded for each of the four known suites -- diagnostic variants use a
    suffixed name precisely so they are NOT mistaken for the canonical run,
    so filtering to the exact name is correct, not a workaround; (2) even so,
    raise loudly on any remaining suite-key collision rather than silently
    keeping whichever loaded last -- a crash here is strictly better than a
    quietly-truncated comparison table.
    """
    cpu: dict[str, dict] = {}
    base = Path(cpu_dir)
    for suite in SUITES:
        path = base / f"cpu_eval_{suite}.json"
        if not path.is_file():
            continue
        run = json.loads(path.read_text())
        if run.get("suite") != suite:
            raise RuntimeError(
                f"E_CPU_SUITE_MISMATCH: {path} names itself suite="
                f"{run.get('suite')!r} but was loaded for {suite!r}"
            )
        if suite in cpu:
            raise RuntimeError(f"E_CPU_SUITE_COLLISION: {suite!r} loaded twice")
        cpu[suite] = run
    return cpu


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--runtime", default="/root/rlinf_run")
    ap.add_argument("--arm", default="base")
    ap.add_argument("--solver", choices=("cg", "newton"), default="newton")
    ap.add_argument("--cpu-dir", help="run_cpu_mujoco_comparator.py 的输出目录")
    ap.add_argument("--json-out")
    args = ap.parse_args()

    if args.selfcheck:
        return selfcheck()

    runtime = Path(args.runtime)
    present, missing = load_runs(runtime, args.arm, args.solver)
    cpu = load_cpu_dir(args.cpu_dir) if args.cpu_dir else {}

    rows = suite_rows(present)
    text = render(rows, present, missing, cpu)
    print(text)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(
            {"suites": rows, "missing": missing,
             "pass_totals": {tag: pass_total(present, tag) for tag in TAGS},
             "cpu_paired": pair_against_cpu(present, cpu) if cpu else None},
            indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
