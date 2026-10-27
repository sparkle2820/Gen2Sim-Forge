#!/usr/bin/env python3
"""Pin the declared CoACD parameter ladder and its pure loop contracts.

The ladder is a producer-side policy: when the coacd gate is measurable and
FAILs, the importer may retry with a smaller `--threshold`, never by changing
the gate itself.  These tests run no real CoACD; they use a fake attempt_fn so
the stop conditions and recorded attempts are cheaply and deterministically
verified.
"""
from __future__ import annotations

import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from _modpath import setup as _modpath_setup; _modpath_setup()

import ingest_ycb as IY


def _attempt(status: str, threshold: float):
    return {
        "threshold": threshold,
        "status": status,
        "gate": object(),
        "coacd_root": f"t{threshold:g}",
        "part_count": 1,
        "params_sha": "0" * 64,
    }


def test_ladder_is_declared_decreasing_and_starts_at_calibrated_threshold():
    """The declared sequence must start at the calibrated 0.05 threshold."""
    assert IY.COACD_THRESHOLD_LADDER[0] == 0.05
    assert IY.COACD_THRESHOLD_LADDER == tuple(sorted(IY.COACD_THRESHOLD_LADDER, reverse=True))
    assert len(IY.COACD_THRESHOLD_LADDER) == 3


def test_coacd_args_for_only_changes_threshold():
    """Only the value after `--threshold` may change."""
    changed = IY.coacd_args_for(0.03)
    assert IY.coacd_args_for(0.05) == IY.COACD_ARGS
    assert changed[0] == "--threshold"
    assert changed[1] == "0.03"
    assert changed[2:] == IY.COACD_ARGS[2:]


def test_first_pass_stops_the_ladder():
    calls = []
    def attempt(threshold):
        calls.append(threshold)
        return _attempt("PASS", threshold)
    chosen, attempts = IY.run_coacd_ladder(IY.COACD_THRESHOLD_LADDER, attempt)
    assert calls == [0.05]
    assert chosen is attempts[0]
    assert len(attempts) == 1


def test_fail_then_pass_records_both_attempts():
    calls = []
    def attempt(threshold):
        calls.append(threshold)
        return _attempt("FAIL" if threshold == 0.05 else "PASS", threshold)
    chosen, attempts = IY.run_coacd_ladder(IY.COACD_THRESHOLD_LADDER, attempt)
    assert calls == [0.05, 0.03]
    assert chosen["status"] == "PASS"
    assert len(attempts) == 2


def test_all_fail_returns_last_attempt_and_all_records():
    calls = []
    def attempt(threshold):
        calls.append(threshold)
        return _attempt("FAIL", threshold)
    chosen, attempts = IY.run_coacd_ladder(IY.COACD_THRESHOLD_LADDER, attempt)
    assert calls == list(IY.COACD_THRESHOLD_LADDER)
    assert chosen["status"] == "FAIL"
    assert chosen["threshold"] == IY.COACD_THRESHOLD_LADDER[-1]
    assert len(attempts) == 3


def test_not_adjudicable_stops_immediately():
    calls = []
    def attempt(threshold):
        calls.append(threshold)
        return _attempt("NOT_ADJUDICABLE", threshold)
    chosen, attempts = IY.run_coacd_ladder(IY.COACD_THRESHOLD_LADDER, attempt)
    assert calls == [0.05]
    assert chosen["status"] == "NOT_ADJUDICABLE"
    assert len(attempts) == 1


def test_attempt_exception_propagates():
    def attempt(threshold):
        raise RuntimeError("boom")
    with pytest.raises(RuntimeError, match="boom"):
        IY.run_coacd_ladder(IY.COACD_THRESHOLD_LADDER, attempt)


def test_repair_refused_then_pass_selects_the_pass():
    """A smaller threshold can get past a refused convexity repair."""
    calls = []
    def attempt(threshold):
        calls.append(threshold)
        return _attempt("REPAIR_REFUSED" if threshold == 0.05 else "PASS", threshold)
    chosen, attempts = IY.run_coacd_ladder(IY.COACD_THRESHOLD_LADDER, attempt)
    assert calls == [0.05, 0.03]
    assert chosen["status"] == "PASS"
    assert chosen["threshold"] == 0.03
    assert len(attempts) == 2


def test_a_real_fail_outranks_repair_refused():
    """With nothing passing, the measurable FAIL is the published verdict."""
    def attempt(threshold):
        return _attempt("FAIL" if threshold == 0.05 else "REPAIR_REFUSED", threshold)
    chosen, attempts = IY.run_coacd_ladder(IY.COACD_THRESHOLD_LADDER, attempt)
    assert len(attempts) == 3
    assert chosen["status"] == "FAIL"
    assert chosen["threshold"] == 0.05


def test_all_repair_refused_selects_the_last_attempt():
    def attempt(threshold):
        return _attempt("REPAIR_REFUSED", threshold)
    chosen, attempts = IY.run_coacd_ladder(IY.COACD_THRESHOLD_LADDER, attempt)
    assert len(attempts) == 3
    assert chosen["status"] == "REPAIR_REFUSED"
    assert chosen["threshold"] == IY.COACD_THRESHOLD_LADDER[-1]
