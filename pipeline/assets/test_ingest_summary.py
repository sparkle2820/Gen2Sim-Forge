#!/usr/bin/env python3
"""Red proofs for the SUMMARISER itself.

A judgement script needs red proofs exactly as much as a gate does, and this one
is the proof of that claim: the first GSO tally reported "5 passed" where the
truth was 2, because it looked for `[FAIL]` lines and an asset that CRASHED or
was still RUNNING has none.

The recurring shape, now recorded four times in this repo:

    check_collision            a rejection that was really a TypeError
    audit_texture_uv_coverage  "0% of 0 visible textured geoms" over an empty set
    the first GSO tally        a pass computed over an absent result
    (coordinator, same week)   a probe in a file that never ran; a summary in a
                               hook never called; a summary gated behind
                               "something must go wrong first"

Every one is **silence read as a positive result**. So the tests below feed the
summariser silence in each of its forms and demand it refuse to call it PASS.
"""
from __future__ import annotations

import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _modpath import setup as _modpath_setup; _modpath_setup()
from ingest_summary import (CPU_GATES, ERROR, FAIL, INCOMPLETE, PASS, SKIPPED,
                            summarize, tally)


def log_all_pass(name="good_asset"):
    return [f"=== {name}"] + [f"  [PASS] {g}   fine" for g in CPU_GATES]


def log_one_fail(name="bad_asset"):
    out = [f"=== {name}"]
    for g in CPU_GATES:
        out.append(f"  [{'FAIL' if g == 'coacd' else 'PASS'}] {g}   whatever")
    return out


def log_crashed(name="crashed_asset"):
    """A real crash: the asset dies before ANY gate runs. No [FAIL] anywhere."""
    return [f"=== {name}",
            "  mesh: 8394 verts / 16384 faces",
            f"  !! {name}: BadZipFile: File is not a zip file"]


def log_unfinished(name="unfinished_asset"):
    """The log simply stops. Three gates ran, four never did. No [FAIL] anywhere."""
    return [f"=== {name}",
            "  [PASS] watertight  ok",
            "  [PASS] scale       ok",
            "  [PASS] frame       ok"]


def log_skipped(name="dup_asset"):
    return [f"=== {name}",
            "  dedup: exact_hash_hit=True",
            "  -> 已拥有该几何，按 P1 规则跳过（不重复接收）"]


# ---------------------------------------------------------------------------
# the four states
# ---------------------------------------------------------------------------

def test_a_crashed_asset_is_not_a_pass():
    """THE defect. No [FAIL] line exists, and it must still not be PASS."""
    s = summarize(log_crashed())
    st = s["crashed_asset"]["status"]
    assert st == ERROR, f"a crashed asset was reported {st}, not ERROR"
    assert st != PASS
    return s["crashed_asset"]["error"]


def test_an_unfinished_asset_is_not_a_pass():
    """The other half. Three gates green, four absent, no failures anywhere."""
    s = summarize(log_unfinished())
    rec = s["unfinished_asset"]
    assert rec["status"] == INCOMPLETE, f"got {rec['status']}"
    assert set(rec["missing_gates"]) == {"coacd", "collision", "mass", "friction"}, rec
    return rec["missing_gates"]


def test_a_real_pass_is_still_a_pass():
    """The fix must not be 'never say PASS'."""
    s = summarize(log_all_pass())
    assert s["good_asset"]["status"] == PASS, s["good_asset"]
    return s["good_asset"]["status"]


def test_a_real_failure_is_a_fail():
    s = summarize(log_one_fail())
    rec = s["bad_asset"]
    assert rec["status"] == FAIL and rec["failed_gates"] == ["coacd"], rec
    return rec["failed_gates"]


def test_a_skipped_duplicate_is_neither_pass_nor_fail():
    s = summarize(log_skipped())
    assert s["dup_asset"]["status"] == SKIPPED, s["dup_asset"]
    return SKIPPED


# ---------------------------------------------------------------------------
# the mixed log — the shape that produced the wrong number
# ---------------------------------------------------------------------------

def test_the_exact_shape_that_produced_the_wrong_number():
    """2 real passes, 1 fail, 1 crash, 1 unfinished.
    The naive 'no [FAIL] means pass' rule scores this 4; the truth is 2."""
    lines = (log_all_pass("ok_one") + log_all_pass("ok_two") + log_one_fail("nope")
             + log_crashed("boom") + log_unfinished("truncated"))
    s = summarize(lines)
    t = tally(s)
    assert t[PASS] == 2, f"expected 2 PASS, got {t}"
    assert t[FAIL] == 1 and t[ERROR] == 1 and t[INCOMPLETE] == 1, t
    # Faithful reproduction of the original bug: it looked at [FAIL] lines and
    # NOTHING else -- not errors, not completeness. An earlier draft of this
    # line also excluded errors, which made the naive rule look better than it
    # was (3 instead of 4). Reproducing a bug more charitably than it behaved
    # understates what it cost.
    naive = sum(1 for rec in s.values() if not rec["failed_gates"])
    assert naive == 4, naive
    return {"correct": t[PASS], "naive_would_report": naive, "tally": t}


def test_incomplete_and_error_are_not_folded_into_fail():
    """'we refused it' and 'we never found out' must stay distinguishable."""
    s = summarize(log_crashed("c") + log_unfinished("u") + log_one_fail("f"))
    t = tally(s)
    assert t[FAIL] == 1, f"ERROR/INCOMPLETE leaked into FAIL: {t}"
    return t


def test_a_global_summary_line_is_not_attributed_to_the_last_asset():
    """Real defect, found on the cap-42 GSO log 2026-08-21.

    The run prints its own tally at the end:
        接入 71；按 P1 规则跳过（已拥有）6；失败 3
    The unanchored skip pattern matched it, `current` still pointed at the last
    asset parsed, and a genuinely passing asset was recorded SKIPPED -- 44
    reported where 45 was true. A global line read as a per-asset verdict.
    """
    lines = (log_all_pass("last_asset")
             + ["", "=" * 70,
                "SAMPLE A（分层随机，可用于估计重叠率）",
                "  n=57  精确 hash 命中=0",
                "接入 71；按 P1 规则跳过（已拥有）6；失败 3",
                "过全部 7 项 CPU 门禁：45/71"])
    s = summarize(lines)
    assert s["last_asset"]["status"] == PASS, (
        f"the run's own summary was attributed to the last asset: {s['last_asset']}")
    assert len(s) == 1, f"summary lines invented assets: {list(s)}"
    return s["last_asset"]["status"]


def test_a_real_per_asset_skip_is_still_detected():
    """The fix must not stop detecting genuine skips."""
    s = summarize(log_skipped())
    assert s["dup_asset"]["status"] == SKIPPED, s["dup_asset"]
    return SKIPPED


def test_error_is_attributed_to_the_right_asset():
    """The `!!` line names its own asset; positional state must not override it."""
    lines = log_all_pass("first") + [f"=== second", "  !! second: RuntimeError: boom"]
    s = summarize(lines)
    assert s["first"]["status"] == PASS, s["first"]
    assert s["second"]["status"] == ERROR, s["second"]
    return {k: v["status"] for k, v in s.items()}


# ---------------------------------------------------------------------------
# mutation proofs
# ---------------------------------------------------------------------------

def mutate_completeness_check():
    """Remove the missing-gate branch: the unfinished asset must become PASS."""
    import ingest_summary as IS
    real = IS.summarize

    def no_completeness(lines, required=IS.CPU_GATES):
        out = real(lines, required=())          # require nothing -> no INCOMPLETE
        return out
    try:
        IS.summarize = no_completeness
        s = IS.summarize(log_unfinished())
        return s["unfinished_asset"]["status"] == PASS
    finally:
        IS.summarize = real


def mutate_error_check():
    """Ignore `!!` lines: the crashed asset must become INCOMPLETE or PASS."""
    import ingest_summary as IS
    real = IS.ERROR_LINE
    try:
        IS.ERROR_LINE = __import__("re").compile(r"^\s*__never_matches__$")
        s = IS.summarize(log_crashed())
        return s["crashed_asset"]["status"] != ERROR
    finally:
        IS.ERROR_LINE = real


def main():
    npass = nfail = 0
    print("=" * 76)
    print("RED / GREEN —— 判定脚本本身（缺席不得读作通过）")
    print("=" * 76)
    for name, fn in sorted(globals().items()):
        if not name.startswith("test_") or not callable(fn):
            continue
        try:
            out = fn()
            print(f"  PASS  {name}")
            if out is not None:
                print(f"          -> {out}")
            npass += 1
        except Exception as exc:
            print(f"  FAIL  {name}: {type(exc).__name__}: {exc}")
            traceback.print_exc()
            nfail += 1
    print(f"\n{npass} passed, {nfail} failed")
    print("\n" + "=" * 76)
    print("MUTATION PROOF")
    print("=" * 76)
    bad = 0
    for label, fn in (("completeness-check", mutate_completeness_check),
                      ("error-detection", mutate_error_check)):
        try:
            got = fn()
        except Exception as exc:
            got = f"ERROR {type(exc).__name__}: {exc}"
        if got is True:
            print(f"  OK    {label:<20} 缺席重新被读作通过（说明该判据在承重）")
        else:
            print(f"  ⚠ DECORATION? {label:<20} {got}")
            bad += 1
    print(f"\nmutation proof: {bad} mechanism(s) look decorative")
    return 1 if (nfail or bad) else 0


if __name__ == "__main__":
    sys.exit(main())
