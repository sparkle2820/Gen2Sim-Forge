#!/usr/bin/env python3
"""Unit tests for attribution_stats. Pure CPU; no MuJoCo, GPU, or checkpoint."""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from _modpath import setup as _modpath_setup; _modpath_setup()

from attribution_stats import (  # noqa: E402
    compare_repeat_distributions,
    compare_files,
    repeat_run_noise,
    exact_binomial_two_sided,
    ladder_report,
    mcnemar,
    wilson_interval,
)


def approx(lhs, rhs, tol=1e-9):
    assert abs(lhs - rhs) <= tol, f"{lhs} != {rhs}"


def test_wilson_known_values():
    # The two rates this project actually argues about, to 4 decimals.
    low, high = wilson_interval(27, 50)          # frozen MJWarp
    approx(low, 0.40398871399157477, tol=1e-9)
    approx(high, 0.6703034780777566, tol=1e-9)
    low, high = wilson_interval(43, 50)          # official CPU LIBERO
    approx(low, 0.7381380628941446, tol=1e-9)
    approx(high, 0.9304916657298371, tol=1e-9)
    # The headline gap is already resolvable unpaired: these do NOT overlap.
    assert wilson_interval(43, 50)[0] > wilson_interval(27, 50)[1]
    # But a single ladder rung moving 5 episodes is not; that is why we pair.
    assert wilson_interval(43, 50)[0] < wilson_interval(38, 50)[1]
    # ⚠ This line used to assert `== (0.0, 0.0)`, pinning a zero-WIDTH interval
    # derived from zero data -- which reads in a results table as "measured zero,
    # with certainty". The case was not missed by the test; the wrong answer was
    # written into it, which is worse: the value then looks verified.
    # No data constrains nothing, so the interval is the full range.
    assert wilson_interval(0, 0) == (0.0, 1.0)
    # At p=1 the Wilson upper bound is 1.0 only in exact arithmetic; in floating
    # point it lands one ulp below, so compare with a tolerance rather than ==.
    approx(wilson_interval(10, 10)[1], 1.0, tol=1e-12)
    assert wilson_interval(10, 10)[0] < 1.0
    approx(wilson_interval(0, 10)[0], 0.0, tol=1e-12)
    assert wilson_interval(0, 10)[1] > 0.0


def test_exact_binomial_symmetry_and_edges():
    approx(exact_binomial_two_sided(0, 0), 1.0)
    approx(exact_binomial_two_sided(5, 5), 1.0)
    # b=0, c=n reduces to 2 * 0.5^n
    approx(exact_binomial_two_sided(0, 6), 2.0 * 0.5 ** 6)
    assert exact_binomial_two_sided(2, 10) == exact_binomial_two_sided(10, 2)
    assert exact_binomial_two_sided(1, 12) < 0.05


def test_mcnemar_detects_paired_effect_that_unpaired_would_miss():
    # 50 trials. Baseline 43/50, candidate 27/50, and every candidate failure is a
    # baseline success -> 16 discordant pairs all in one direction.
    baseline = [True] * 43 + [False] * 7
    candidate = [True] * 27 + [False] * 16 + [False] * 7
    result = mcnemar(baseline, candidate)
    assert result["baseline_successes"] == 43
    assert result["candidate_successes"] == 27
    assert result["contingency"]["baseline_only"] == 16
    assert result["contingency"]["candidate_only"] == 0
    assert result["discordant_pairs"] == 16
    approx(result["delta_pp"], -32.0)
    assert result["mcnemar_exact_p"] < 1e-4
    assert result["significant_at_0.05"] and result["conclusive"]
    assert "candidate WORSE" in result["verdict"]


def test_mcnemar_flags_low_discordance_as_inconclusive():
    baseline = [True] * 25 + [False] * 25
    candidate = [True] * 24 + [False] + [True] + [False] * 24
    result = mcnemar(baseline, candidate)
    assert result["discordant_pairs"] < 6
    assert not result["conclusive"]
    assert "INCONCLUSIVE" in result["verdict"]


def test_mcnemar_identical_vectors_are_null():
    vector = [True, False, True, True, False] * 10
    result = mcnemar(vector, list(vector))
    assert result["discordant_pairs"] == 0
    approx(result["mcnemar_exact_p"], 1.0)
    approx(result["delta_pp"], 0.0)
    assert not result["conclusive"]


def test_mcnemar_rejects_mismatched_lengths():
    try:
        mcnemar([True, False], [True])
    except ValueError as exc:
        assert "equal length" in str(exc)
    else:
        raise AssertionError("expected ValueError on mismatched pair lengths")


def _write(path: Path, successes, indices=None):
    payload = {"episode_success": [bool(v) for v in successes]}
    if indices is not None:
        payload["init_state_indices"] = list(indices)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_load_and_pair_by_init_state_index():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        # Same states, written in different order; pairing must sort by index.
        _write(root / "a.json", [True, False, True], indices=[2, 0, 1])
        _write(root / "b.json", [False, False, True], indices=[0, 1, 2])
        result = compare_files(root / "a.json", root / "b.json")
        # a sorted by index -> [False(0), True(1), True(2)]
        # b sorted by index -> [False(0), False(1), True(2)]
        assert result["baseline_successes"] == 2
        assert result["candidate_successes"] == 1
        assert result["contingency"]["baseline_only"] == 1


def test_compare_rejects_different_init_states():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _write(root / "a.json", [True, False], indices=[0, 1])
        _write(root / "b.json", [True, False], indices=[0, 5])
        try:
            compare_files(root / "a.json", root / "b.json")
        except ValueError as exc:
            assert "identical init_state_indices" in str(exc)
        else:
            raise AssertionError("expected ValueError on unpaired init states")


def test_per_episode_shape_is_accepted():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "c.json"
        path.write_text(json.dumps({"per_episode": [
            {"init_state_index": 1, "success": True},
            {"init_state_index": 0, "success": False},
        ]}), encoding="utf-8")
        from attribution_stats import load_success_vector
        successes, indices = load_success_vector(path)
        assert indices == [0, 1] and successes == [False, True]


def test_ladder_attribution_sums_to_total():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        idx = list(range(20))
        _write(root / "l0.json", [True] * 18 + [False] * 2, idx)
        _write(root / "l1.json", [True] * 15 + [False] * 5, idx)
        _write(root / "l2.json", [True] * 15 + [False] * 5, idx)
        _write(root / "l3.json", [True] * 9 + [False] * 11, idx)
        report = ladder_report([("L0", root / "l0.json"), ("L1", root / "l1.json"),
                                ("L2", root / "l2.json"), ("L3", root / "l3.json")])
        approx(report["total_delta_pp"], (9 - 18) / 20 * 100)
        approx(report["residual_pp"], 0.0, tol=1e-9)
        assert len(report["steps"]) == 3
        # The L2->L3 rung moves 6 episodes; it must be named the largest factor.
        assert report["largest_single_factor"] == "L2 -> L3"




def test_repeat_run_noise_matches_measured_n1():
    # N1: 5 repeats of L4 at fixed seed/checkpoint -> 42,43,43,47,41 with adjacent
    # discordant 5,10,6,8.  Construct vectors reproducing those counts exactly.
    import random
    rng = random.Random(0)
    n = 50
    runs = []
    base = [True] * 42 + [False] * 8
    runs.append(list(base))
    for target in (43, 43, 47, 41):
        prev = runs[-1]
        cur = list(prev)
        need = target - sum(cur)
        idx_true = [i for i, v in enumerate(cur) if v]
        idx_false = [i for i, v in enumerate(cur) if not v]
        rng.shuffle(idx_true); rng.shuffle(idx_false)
        for i in idx_false[:max(0, need)]:
            cur[i] = True
        for i in idx_true[:max(0, -need)]:
            cur[i] = False
        runs.append(cur)
    report = repeat_run_noise(runs)
    assert report["num_repeats"] == 5 and report["n_trials"] == n
    assert report["success_counts"] == [42, 43, 43, 47, 41]
    assert report["success_span"] == 6
    approx(report["success_span_pp"], 12.0)
    assert report["mean_discordant"] > 0
    # The whole point: the floor must translate into an unresolvable threshold.
    assert report["unresolvable_below_pp"] > 0


def test_repeat_run_noise_zero_for_deterministic_pipeline():
    vector = [True] * 42 + [False] * 8
    report = repeat_run_noise([list(vector) for _ in range(5)])
    assert report["mean_discordant"] == 0.0
    assert report["unstable_episodes"] == 0
    assert report["success_span"] == 0
    approx(report["unresolvable_below_pp"], 0.0)


def test_repeat_run_noise_uses_ordered_adjacent_floor():
    runs = [
        [False, False, False, False],
        [True, False, False, False],
        [True, True, True, True],
    ]
    report = repeat_run_noise(runs)
    assert report["adjacent_discordant"] == [1, 3]
    approx(report["mean_discordant"], 2.0)
    approx(report["mean_adjacent_discordant"], 2.0)
    # All-pairs includes run1-vs-run3 (4 discordants), so it is intentionally
    # reported separately and is not the pre-registered section-53 floor.
    approx(report["mean_pairwise_discordant"], 8 / 3)


def test_repeat_run_noise_rejects_single_run_and_ragged():
    try:
        repeat_run_noise([[True, False]])
    except ValueError as exc:
        assert "at least two repeats" in str(exc)
    else:
        raise AssertionError("expected ValueError on a single repeat")
    try:
        repeat_run_noise([[True, False], [True]])
    except ValueError as exc:
        assert "equal length" in str(exc)
    else:
        raise AssertionError("expected ValueError on ragged repeats")


def test_noise_floor_downgrades_verdicts():
    # 29 discordant, one-sided (the renderer effect) survives a 7.25 floor.
    baseline = [True] * 47 + [False] * 3
    candidate = [True] * 20 + [False] * 27 + [True] * 2 + [False]
    strong = mcnemar(baseline, candidate, noise_floor_discordant=7.25)
    assert strong["discordance_over_noise_floor"] > 3.0
    assert strong["conclusive"] and "WORSE" in strong["verdict"]

    # 6 discordant at the same floor is unresolvable, even though the raw p is
    # identical to what it would be without the floor.
    weak_base = [True] * 47 + [False] * 3
    weak_cand = [True] * 43 + [False] * 4 + [True] * 2 + [False]
    weak = mcnemar(weak_base, weak_cand, noise_floor_discordant=7.25)
    assert weak["discordant_pairs"] <= 10
    assert not weak["conclusive"]
    assert "UNRESOLVABLE" in weak["verdict"] or "NEAR NOISE FLOOR" in weak["verdict"]
    # Without a floor the same data would have been reported as a plain result.
    naive = mcnemar(weak_base, weak_cand)
    assert "UNRESOLVABLE" not in naive["verdict"]


def test_repeat_distributions_null_on_same_checkpoint():
    """Real data: cp1400 measured 07-31 and again 08-03, same checkpoint sha.

    If this ever comes back significant, the comparison machinery is over-sensitive
    and every downstream verdict is suspect -- these two arms differ by nothing but
    run-to-run nondeterminism.
    """
    jul31 = [161, 177, 181, 162, 166]
    aug03 = [164, 168, 162, 178, 173]
    r = compare_repeat_distributions(jul31, aug03, trials=384)
    assert r["permutation_p"] > 0.2, r
    assert not r["separated"], r
    assert "OVERLAPPING" in r["verdict"]


def test_repeat_distributions_detects_complete_separation():
    r = compare_repeat_distributions(
        [100, 105, 110, 102, 108], [200, 205, 210, 202, 208], trials=384)
    assert r["separated"], r
    assert r["permutation_p"] <= 2.0 / 252 + 1e-9, r
    assert r["mean_delta_pp"] > 20


def test_repeat_distributions_reports_its_own_power_limit():
    """A small but perfectly consistent effect must NOT be reported as absent.

    Guards the caveat itself: at k=5 the minimum attainable p is 2/252, so an
    overlapping-but-real shift can only ever be "unresolved at this k". If someone
    drops min_attainable_p or the OVERLAPPING wording, this fails.
    """
    r = compare_repeat_distributions(
        [160, 165, 170, 175, 180], [163, 168, 173, 178, 183], trials=384)
    assert r["mean_delta_pp"] > 0                 # a real positive shift
    assert r["permutation_p"] > 0.05              # yet not resolvable
    assert not r["separated"]
    assert abs(r["min_attainable_p"] - 2.0 / 252) < 1e-9
    assert "NOT as absent" in r["verdict"]


def test_repeat_distributions_rejects_single_repeat():
    try:
        compare_repeat_distributions([1], [2], trials=10)
    except ValueError:
        return
    raise AssertionError("single repeat per arm must be rejected")


def main() -> int:
    tests = [value for name, value in sorted(globals().items())
             if name.startswith("test_") and callable(value)]
    failures = 0
    for test in tests:
        try:
            test()
            print(f"  PASS  {test.__name__}")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"  FAIL  {test.__name__}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
