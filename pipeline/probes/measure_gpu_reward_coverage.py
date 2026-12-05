#!/usr/bin/env python3
"""GPU-side reward predicate coverage over all 40 LIBERO tasks.

Why this number matters: online RL needs a reward at every env step. If reward
can only come from LIBERO's CPU `_check_success`, then CPU judging throttles the
384-world GPU rollout and MJWarp's throughput advantage is spent. So the
question is how many tasks `resolve_libero_goal` can evaluate entirely from
MJWarp's batched state.

Run it after touching `warp_libero_reward.resolve_libero_goal`: this is the
caller-level check that a green unit test does not provide (a predicate can be
implemented and tested and still never be reached by resolution).

    python measure_gpu_reward_coverage.py [--json out.json]

Needs LIBERO importable; no GPU, no renderer (the scene is compiled with
`has_offscreen_renderer=False`, so no GL context is required).
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _modpath import setup as _modpath_setup; _modpath_setup()
SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]


def _raw(spec):
    raw = spec.get("raw", spec.get("pred", "?"))
    return " ".join(map(str, raw)) if isinstance(raw, (list, tuple)) else str(raw)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None, help="write the full table here")
    args = ap.parse_args()

    from libero.libero import benchmark
    from warp_libero_reward import _libero_scene, resolve_libero_goal

    bm = benchmark.get_benchmark_dict()
    rows, pred_counter, unsup_counter = [], collections.Counter(), collections.Counter()

    for suite in SUITES:
        bm[suite]()                                  # populate the task registry
        for tid in range(10):
            env = None
            try:
                # one scene serves both model compilation and goal resolution, so
                # articulation lookups do not pay for a second compile
                env = _libero_scene(suite, tid)
                mjm = env.env.sim.model._model
                specs, _ = resolve_libero_goal(mjm, suite, tid, libero_env=env)
            except Exception as exc:                 # noqa: BLE001 - report, never abort
                rows.append([suite, tid, "ERROR", f"{type(exc).__name__}: {exc}"[:90], 0])
                continue
            finally:
                if env is not None:
                    env.close()

            sup = [s for s in specs if not s.get("unsupported")]
            uns = [s for s in specs if s.get("unsupported")]
            for s in specs:
                pred_counter[s["pred"]] += 1
                if s.get("unsupported"):
                    unsup_counter[s["pred"]] += 1
            coverage = "FULL" if not uns else ("PARTIAL" if sup else "NONE")
            detail = "; ".join(
                f"{_raw(s)} <- {s.get('reason', 'unimplemented')}" for s in uns
            )
            rows.append([suite, tid, coverage, detail[:90], len(specs)])

    print("%-16s %3s %-8s %-4s %s" % ("suite", "tid", "coverage", "n", "unsupported"))
    print("-" * 104)
    for r in rows:
        print("%-16s %3s %-8s %-4s %s" % (r[0], r[1], r[2], r[4], r[3]))
    counts = collections.Counter(r[2] for r in rows)
    full = counts.get("FULL", 0)
    print("-" * 104)
    print("覆盖:", dict(counts), f" FULL {full}/{len(rows)} = {100*full/len(rows):.1f}%")
    print("谓词出现次数:", dict(pred_counter))
    print("其中不支持:", dict(unsup_counter))
    for suite in SUITES:
        f = sum(1 for r in rows if r[0] == suite and r[2] == "FULL")
        print(f"  {suite:16s} {f}/10")

    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(
                {"rows": rows, "pred": dict(pred_counter),
                 "unsup": dict(unsup_counter), "full": full, "total": len(rows)},
                fh, indent=1, ensure_ascii=False,
            )
        print("written:", args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
