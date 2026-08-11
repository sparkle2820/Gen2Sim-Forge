#!/usr/bin/env python3
"""Paired statistics for success-rate attribution between pipeline variants.

Why paired
----------
The *headline* gap, ``27/50`` (frozen MJWarp) against ``43/50`` (official CPU LIBERO),
is already resolvable unpaired: the 95% Wilson intervals are [40.4, 67.0] and
[73.8, 93.0] and do not overlap.

The problem is attributing that gap to a *cause*.  Each rung of the ladder moves only
a few episodes, and at N=50 those per-rung intervals overlap badly -- 43/50 vs 38/50
gives [73.8, 93.0] against [62.6, 85.7].  Unpaired, no single rung is resolvable, so
the ladder would produce five inconclusive comparisons that happen to sum to a
significant total.

Every rung replays the **same initial states with the same seed**, which makes the
comparison naturally paired: for each init state we know whether each variant
succeeded.  Init-state difficulty dominates the variance and cancels under pairing,
which is what makes the per-rung deltas readable at this N.

McNemar's test on the discordant pairs (b = baseline-only successes, c =
candidate-only successes) is the right test.  It is dramatically more powerful here
because the init-state difficulty, which dominates the variance, cancels.

Everything in this module is pure Python + numpy, so it is unit-testable and runnable
without a GPU, MuJoCo, or a policy checkpoint.
"""
from __future__ import annotations

import argparse
import itertools
import json
import statistics
import math
import random
from pathlib import Path
from typing import Mapping, Sequence

Z95 = 1.959963984540054


def wilson_interval(successes: int, trials: int, z: float = Z95):
    """Wilson score interval; correct at small N where the normal approximation is not."""
    if trials <= 0:
        return (0.0, 0.0)
    p = successes / trials
    denominator = 1.0 + z * z / trials
    center = (p + z * z / (2 * trials)) / denominator
    margin = (z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials))
              / denominator)
    return (max(0.0, center - margin), min(1.0, center + margin))


def _log_binom(n: int, k: int) -> float:
    return (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1))


def exact_binomial_two_sided(b: int, c: int) -> float:
    """Exact two-sided binomial p-value for McNemar with p=0.5 under H0.

    Used unconditionally rather than the chi-square approximation, because the
    discordant count b+c is routinely below 25 in our ladder.
    """
    n = b + c
    if n == 0:
        return 1.0
    observed = min(b, c)
    tail = sum(math.exp(_log_binom(n, k) - n * math.log(2.0))
               for k in range(0, observed + 1))
    return min(1.0, 2.0 * tail)


def mcnemar(baseline: Sequence[bool], candidate: Sequence[bool],
            noise_floor_discordant: float | None = None) -> dict:
    """Paired comparison of two boolean success vectors over the same trials.

    ``noise_floor_discordant`` is the mean number of discordant pairs observed
    between two runs of the **same** configuration.  McNemar assumes every
    discordant pair is caused by the factor under test; when the pipeline is not
    run-to-run deterministic that assumption is false, and a comparison whose
    discordance is merely at the noise floor measures nothing at all.

    Measured on this project (N1, 5 repeats of L4 at fixed seed and checkpoint):
    successes 42/43/43/47/41, adjacent discordant pairs 5/10/6/8 -> mean 7.25,
    i.e. **14.5% of episodes flip between identical runs**.  Any comparison with
    fewer than roughly 3x that many discordant pairs is unresolvable at N=50.
    """
    if len(baseline) != len(candidate):
        raise ValueError(
            f"paired vectors must have equal length, got {len(baseline)} and "
            f"{len(candidate)}; the ladder rungs did not run the same init states"
        )
    if not baseline:
        raise ValueError("empty success vectors")

    both = only_baseline = only_candidate = neither = 0
    for lhs, rhs in zip(baseline, candidate):
        lhs, rhs = bool(lhs), bool(rhs)
        if lhs and rhs:
            both += 1
        elif lhs and not rhs:
            only_baseline += 1
        elif rhs and not lhs:
            only_candidate += 1
        else:
            neither += 1

    n = len(baseline)
    b_success, c_success = both + only_baseline, both + only_candidate
    p_value = exact_binomial_two_sided(only_baseline, only_candidate)
    discordant = only_baseline + only_candidate

    return {
        "n_trials": n,
        "baseline_successes": b_success,
        "candidate_successes": c_success,
        "baseline_rate": b_success / n,
        "candidate_rate": c_success / n,
        "baseline_wilson95": wilson_interval(b_success, n),
        "candidate_wilson95": wilson_interval(c_success, n),
        "contingency": {
            "both_success": both,
            "baseline_only": only_baseline,
            "candidate_only": only_candidate,
            "neither": neither,
        },
        "discordant_pairs": discordant,
        "delta_pp": (c_success - b_success) / n * 100.0,
        "mcnemar_exact_p": p_value,
        "significant_at_0.05": p_value < 0.05,
        # With few discordant pairs no conclusion is possible either way; say so
        # rather than reporting a non-significant p as evidence of no effect.
        "conclusive": discordant >= 6 and (
            noise_floor_discordant is None
            or discordant >= 3.0 * noise_floor_discordant),
        "noise_floor_discordant": noise_floor_discordant,
        "discordance_over_noise_floor": (
            None if not noise_floor_discordant else discordant / noise_floor_discordant),
        "verdict": _verdict(only_baseline, only_candidate, discordant, p_value,
                            noise_floor_discordant),
    }


def _verdict(only_baseline: int, only_candidate: int, discordant: int, p: float,
             noise_floor: float | None = None) -> str:
    # Noise floor dominates every other consideration: if two runs of the same
    # configuration already disagree this much, the comparison is not measuring
    # the factor under test, and its p-value is meaningless in either direction.
    if noise_floor:
        ratio = discordant / noise_floor
        if ratio < 1.5:
            return (f"UNRESOLVABLE: {discordant} discordant pairs is at the "
                    f"same-configuration noise floor ({noise_floor:.2f}); this "
                    f"comparison measures run-to-run nondeterminism, not the factor. "
                    f"Repeat both arms k times and compare distributions.")
        if ratio < 3.0:
            return (f"NEAR NOISE FLOOR: {discordant} discordant pairs is only "
                    f"{ratio:.1f}x the same-configuration floor ({noise_floor:.2f}); "
                    f"p={p:.4f} is not trustworthy. Repeat both arms before concluding.")
    if discordant < 6:
        return (f"INCONCLUSIVE: only {discordant} discordant pairs; this rung cannot "
                f"resolve an effect at any size. Increase trials before concluding.")
    if p >= 0.05:
        return (f"NO DETECTED EFFECT: p={p:.4f} over {discordant} discordant pairs. "
                f"Not proof of equivalence.")
    direction = "candidate WORSE" if only_baseline > only_candidate else "candidate BETTER"
    suffix = ""
    if noise_floor:
        suffix = f" ({discordant / noise_floor:.1f}x the noise floor)"
    return f"{direction}: p={p:.4f} over {discordant} discordant pairs{suffix}."


def repeat_run_noise(success_vectors: Sequence[Sequence[bool]]) -> dict:
    """Measure the noise floor from k repeats of the SAME configuration.

    Returns the mean discordance between run pairs, the per-episode flip rate, and
    the spread of success counts.  Feed ``mean_discordant`` back into ``mcnemar``
    as ``noise_floor_discordant`` so every downstream comparison is judged against
    it instead of against zero.
    """
    runs = [[bool(v) for v in vector] for vector in success_vectors]
    if len(runs) < 2:
        raise ValueError("need at least two repeats to measure run-to-run noise")
    lengths = {len(r) for r in runs}
    if len(lengths) != 1:
        raise ValueError(f"repeats must have equal length, got {sorted(lengths)}")
    n = lengths.pop()

    adjacent = [
        sum(1 for a, b in zip(runs[i], runs[i + 1]) if a != b)
        for i in range(len(runs) - 1)
    ]
    pairwise = []
    for i in range(len(runs)):
        for j in range(i + 1, len(runs)):
            pairwise.append(sum(1 for a, b in zip(runs[i], runs[j]) if a != b))
    counts = [sum(r) for r in runs]
    # An episode is "unstable" if it is not unanimous across all repeats.
    unstable = sum(1 for k in range(n)
                   if len({r[k] for r in runs}) > 1)
    # Runs are an ordered time series.  The section-53 protocol fixed its noise
    # floor before looking at downstream results as the mean of adjacent repeats
    # (N1: 5,10,6,8 -> 7.25), so keep that as the canonical value.  The all-pairs
    # statistic is retained separately for auditing long-range drift.
    mean_discordant = sum(adjacent) / len(adjacent)
    mean_pairwise_discordant = sum(pairwise) / len(pairwise)
    return {
        "num_repeats": len(runs),
        "n_trials": n,
        "success_counts": counts,
        "success_min": min(counts),
        "success_max": max(counts),
        "success_span": max(counts) - min(counts),
        "success_span_pp": (max(counts) - min(counts)) / n * 100.0,
        "adjacent_discordant": adjacent,
        "mean_adjacent_discordant": mean_discordant,
        "pairwise_discordant": pairwise,
        "mean_pairwise_discordant": mean_pairwise_discordant,
        "mean_discordant": mean_discordant,
        "max_discordant": max(pairwise),
        "per_episode_flip_rate": mean_discordant / n,
        "unstable_episodes": unstable,
        "unstable_episode_fraction": unstable / n,
        # Any factor whose effect is smaller than this cannot be measured at this N.
        "unresolvable_below_pp": 3.0 * mean_discordant / n * 100.0,
    }


def compare_repeat_distributions(baseline_counts: Sequence[int],
                                 candidate_counts: Sequence[int],
                                 trials: int,
                                 max_exact_permutations: int = 200_000,
                                 permutation_seed: int = 0) -> dict:
    """Exact permutation test on k repeats per arm.

    Why this exists
    ---------------
    Every single paired comparison in this pipeline comes back UNRESOLVABLE: the
    discordant count of one run pair sits at the same-configuration noise floor
    (measured 128-134 of 384 at N=384), so one pair cannot separate a factor from
    MJWarp's contact-ordering nondeterminism. ``mcnemar``'s own verdict says what
    to do instead -- "repeat both arms k times and compare distributions" -- and
    this is that step.

    Null: the two arms' repeat counts are exchangeable. The statistic is the
    difference of means; the p-value is the exact two-sided permutation p over all
    C(2k, k) splits, so no normality is assumed on five points.

    IMPORTANT power limit, stated here because it decides how the result may be
    read: with k repeats per arm the smallest attainable two-sided p is
    ``2 / C(2k, k)`` and it requires COMPLETE separation of the two arms. At k=5
    that is 2/252 = 0.008, and it needs every candidate repeat to beat every
    baseline repeat. Given a measured repeat span of 16-20 episodes (4-5 pp), an
    effect below roughly 5 pp cannot reach separation at k=5 no matter how real it
    is. A non-significant result here means "not resolved at this k", never "no
    effect" -- ``min_attainable_p`` and ``separated`` are returned so a report
    cannot quietly skip that distinction.
    """
    b = [int(v) for v in baseline_counts]
    c = [int(v) for v in candidate_counts]
    if len(b) < 2 or len(c) < 2:
        raise ValueError("need at least two repeats per arm")
    if trials <= 0:
        raise ValueError("trials must be positive")

    observed = sum(c) / len(c) - sum(b) / len(b)
    pool = b + c
    k = len(b)
    n = len(pool)
    # C(2k, k) explodes: 252 at k=5, 184,756 at k=10, 155 million at k=15. Enumerate
    # exactly while that is cheap, otherwise sample with a FIXED seed so the p-value
    # is reproducible, and say which mode was used -- a sampled p reported as exact
    # is the kind of quiet overstatement this module exists to prevent.
    exact = math.comb(n, k) <= max_exact_permutations
    hits = total = 0
    if exact:
        for combo in itertools.combinations(range(n), k):
            left_idx = set(combo)
            left = [pool[i] for i in combo]
            rest = [pool[i] for i in range(n) if i not in left_idx]
            stat = sum(rest) / len(rest) - sum(left) / len(left)
            total += 1
            if abs(stat) >= abs(observed) - 1e-12:
                hits += 1
    else:
        rng = random.Random(permutation_seed)
        order = list(range(n))
        for _ in range(max_exact_permutations):
            rng.shuffle(order)
            left = [pool[i] for i in order[:k]]
            rest = [pool[i] for i in order[k:]]
            stat = sum(rest) / len(rest) - sum(left) / len(left)
            total += 1
            if abs(stat) >= abs(observed) - 1e-12:
                hits += 1
    # Add-one correction: a sampled p of exactly 0 is not evidence of p == 0.
    p = hits / total if exact else (hits + 1) / (total + 1)
    separated = min(c) > max(b) or min(b) > max(c)
    return {
        "baseline_counts": sorted(b),
        "candidate_counts": sorted(c),
        "trials": int(trials),
        "baseline_mean": sum(b) / len(b),
        "candidate_mean": sum(c) / len(c),
        "baseline_median": statistics.median(b),
        "candidate_median": statistics.median(c),
        "mean_delta_episodes": observed,
        "mean_delta_pp": observed / trials * 100.0,
        "median_delta_pp": (statistics.median(c) - statistics.median(b)) / trials * 100.0,
        "permutations": total,
        "permutation_exact": exact,
        "permutation_seed": None if exact else permutation_seed,
        "permutation_p": p,
        "min_attainable_p": 2.0 / total if exact else 1.0 / (total + 1),
        "separated": separated,
        "verdict": (
            "SEPARATED: every candidate repeat is outside the baseline range"
            if separated else
            "OVERLAPPING: the arms' repeat ranges overlap, so no permutation test "
            "at this k can reach significance -- report the effect as unresolved "
            "at k repeats, NOT as absent"
        ),
    }


def load_success_vector(path: Path) -> tuple[list[bool], list[int]]:
    """Read a rung result JSON into (successes, init_state_indices).

    Accepts either an explicit ``per_episode`` list or the flat
    ``{"init_state_indices": [...], "episode_success": [...]}`` shape written by
    flow_mjwarp_frozen_eval.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if "per_episode" in payload:
        rows = sorted(payload["per_episode"], key=lambda r: r["init_state_index"])
        return ([bool(r["success"]) for r in rows],
                [int(r["init_state_index"]) for r in rows])
    for success_key in ("episode_success", "successes", "success"):
        if success_key in payload:
            successes = [bool(v) for v in payload[success_key]]
            indices = [int(v) for v in payload.get(
                "init_state_indices", range(len(successes)))]
            order = sorted(range(len(successes)), key=lambda i: indices[i])
            return ([successes[i] for i in order], [indices[i] for i in order])
    raise KeyError(
        f"{path} has no per-episode success field; paired attribution needs one. "
        f"Top-level keys: {sorted(payload)[:12]}"
    )


def compare_files(baseline_path: Path, candidate_path: Path,
                  labels: Mapping[str, str] | None = None,
                  noise_floor_discordant: float | None = None) -> dict:
    baseline, baseline_idx = load_success_vector(baseline_path)
    candidate, candidate_idx = load_success_vector(candidate_path)
    if baseline_idx != candidate_idx:
        raise ValueError(
            "paired comparison requires identical init_state_indices; "
            f"baseline has {len(baseline_idx)} and candidate {len(candidate_idx)}, "
            f"first mismatch at "
            f"{next((i for i, (a, b) in enumerate(zip(baseline_idx, candidate_idx)) if a != b), 'n/a')}"
        )
    result = mcnemar(baseline, candidate, noise_floor_discordant)
    result["baseline_file"] = str(baseline_path)
    result["candidate_file"] = str(candidate_path)
    result["init_state_indices"] = baseline_idx
    if labels:
        result.update(labels)
    return result


def ladder_report(rungs: Sequence[tuple[str, Path]],
                  noise_floor_discordant: float | None = None) -> dict:
    """Attribute a total gap across an ordered ladder, rung by adjacent rung.

    Each adjacent pair differs by exactly one factor, so its delta is that factor's
    contribution.  The residual line catches the case where the parts do not sum to
    the whole, which would mean the rungs were not truly one-factor-at-a-time.
    """
    loaded = [(name, *load_success_vector(path), path) for name, path in rungs]
    steps = []
    for (lhs_name, lhs, lhs_idx, lhs_path), (rhs_name, rhs, rhs_idx, rhs_path) in zip(
            loaded, loaded[1:]):
        if lhs_idx != rhs_idx:
            raise ValueError(
                f"rungs '{lhs_name}' and '{rhs_name}' did not run the same init states"
            )
        step = mcnemar(lhs, rhs, noise_floor_discordant)
        step["from"], step["to"] = lhs_name, rhs_name
        step["from_file"], step["to_file"] = str(lhs_path), str(rhs_path)
        steps.append(step)

    first_rate = sum(loaded[0][1]) / len(loaded[0][1])
    last_rate = sum(loaded[-1][1]) / len(loaded[-1][1])
    total_pp = (last_rate - first_rate) * 100.0
    attributed_pp = sum(s["delta_pp"] for s in steps)
    return {
        "rungs": [{"name": n, "successes": sum(s), "trials": len(s),
                   "rate": sum(s) / len(s), "wilson95": wilson_interval(sum(s), len(s))}
                  for n, s, _, _ in loaded],
        "steps": steps,
        "total_delta_pp": total_pp,
        "attributed_delta_pp": attributed_pp,
        "residual_pp": total_pp - attributed_pp,
        "noise_floor_discordant": noise_floor_discordant,
        "largest_single_factor": max(steps, key=lambda s: abs(s["delta_pp"]))["from"]
                                 + " -> " +
                                 max(steps, key=lambda s: abs(s["delta_pp"]))["to"]
                                 if steps else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline", help="baseline rung result JSON")
    parser.add_argument("--candidate", help="candidate rung result JSON")
    parser.add_argument("--ladder", nargs="+", metavar="NAME=PATH",
                        help="ordered ladder rungs, e.g. L0=l0.json L1=l1.json ...")
    parser.add_argument("--repeats", nargs="+", metavar="PATH",
                        help="k result JSONs from the SAME configuration; measures "
                             "the run-to-run noise floor and exits")
    parser.add_argument("--noise_floor_discordant", type=float, default=None,
                        help="mean discordant pairs between two runs of the same "
                             "configuration (from --repeats). Comparisons at or near "
                             "this floor are reported UNRESOLVABLE instead of being "
                             "given a meaningless p-value.")
    parser.add_argument("--output")
    args = parser.parse_args()

    if args.repeats:
        vectors = [load_success_vector(Path(p))[0] for p in args.repeats]
        report = repeat_run_noise(vectors)
        report["files"] = list(args.repeats)
        print(f"repeats            : {report['num_repeats']} x N={report['n_trials']}")
        print(f"success counts     : {report['success_counts']}")
        print(f"span               : {report['success_span']} episodes "
              f"({report['success_span_pp']:.0f} pp)")
        print(f"adjacent discordant: {report['adjacent_discordant']}")
        print(f"all-pair discordant: {report['pairwise_discordant']}")
        print(f"mean adjacent      : {report['mean_discordant']:.2f}  "
              f"(per-episode flip rate {report['per_episode_flip_rate']*100:.1f}%)")
        print(f"mean all-pair      : {report['mean_pairwise_discordant']:.2f}")
        print(f"unstable episodes  : {report['unstable_episodes']}"
              f"/{report['n_trials']} "
              f"({report['unstable_episode_fraction']*100:.1f}%)")
        print()
        # This threshold describes a SINGLE paired comparison, not the pipeline's
        # ultimate resolution. Phrasing it as "at this N" read as though nothing
        # below ~100 pp could ever be measured, which would also discard the
        # cp800->cp1400 improvement that repeat distributions do resolve.
        print(f"=> a SINGLE paired run cannot resolve a factor here: its discordant "
              f"count would sit at the {report['mean_discordant']:.0f} floor.")
        print(f"   (crude single-pair bound: ~{report['unresolvable_below_pp']:.0f} pp)")
        print(f"=> resolve factors by repeating BOTH arms k times and comparing the "
              f"distributions (compare_repeat_distributions).")
        print(f"=> pass --noise_floor_discordant {report['mean_discordant']:.2f} "
              f"to all later comparisons.")
        if args.output:
            path = Path(args.output); path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + ".tmp")
            tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False),
                           encoding="utf-8")
            import os as _os; _os.replace(tmp, path)
            print(f"\nreport -> {args.output}")
        return 0

    if args.ladder:
        rungs = []
        for item in args.ladder:
            if "=" not in item:
                parser.error(f"--ladder entries must be NAME=PATH, got {item!r}")
            name, _, path = item.partition("=")
            rungs.append((name, Path(path)))
        report = ladder_report(rungs, args.noise_floor_discordant)
        print("ladder:")
        for rung in report["rungs"]:
            low, high = rung["wilson95"]
            print(f"  {rung['name']:<28s} {rung['successes']:>3}/{rung['trials']:<3} "
                  f"= {rung['rate']*100:5.1f}%  [95% {low*100:4.1f}, {high*100:5.1f}]")
        print("\nper-factor attribution (adjacent rungs, paired):")
        for step in report["steps"]:
            print(f"  {step['from']:>12s} -> {step['to']:<12s} "
                  f"{step['delta_pp']:+6.1f} pp  p={step['mcnemar_exact_p']:.4f}  "
                  f"disc={step['discordant_pairs']:<3d} {step['verdict']}")
        print(f"\n  total {report['total_delta_pp']:+.1f} pp | "
              f"attributed {report['attributed_delta_pp']:+.1f} pp | "
              f"residual {report['residual_pp']:+.1f} pp")
    elif args.baseline and args.candidate:
        report = compare_files(Path(args.baseline), Path(args.candidate),
                               noise_floor_discordant=args.noise_floor_discordant)
        c = report["contingency"]
        print(f"baseline  {report['baseline_successes']}/{report['n_trials']} "
              f"= {report['baseline_rate']*100:.1f}%")
        print(f"candidate {report['candidate_successes']}/{report['n_trials']} "
              f"= {report['candidate_rate']*100:.1f}%")
        print(f"contingency  both={c['both_success']} baseline_only={c['baseline_only']} "
              f"candidate_only={c['candidate_only']} neither={c['neither']}")
        print(f"delta {report['delta_pp']:+.1f} pp | "
              f"McNemar exact p={report['mcnemar_exact_p']:.4f}")
        print(report["verdict"])
    else:
        parser.error("pass either --baseline/--candidate or --ladder")

    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        import os
        os.replace(tmp, path)
        print(f"\nreport -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
