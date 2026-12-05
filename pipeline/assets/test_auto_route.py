#!/usr/bin/env python3
"""H1a-4 C1: routing is decided by the RESULT, and is off unless asked for."""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from _modpath import setup as _modpath_setup; _modpath_setup()

import ingest_ycb as IY


def _attempt(status, threshold, parts):
    return {"threshold": threshold, "status": status, "part_count": parts,
            "gate": None, "coacd_root": None, "parts": [], "rec": None,
            "solid": None, "haus": None, "nh": None, "nh_old": None,
            "normalized_hausdorff": None, "under": None, "over": None,
            "params_sha": "0" * 64, "detail": "", "profile": "standard"}


CAP_LADDER = [_attempt("FAIL", 0.05, 42), _attempt("FAIL", 0.03, 42),
              _attempt("FAIL", 0.02, 42)]
EXHAUSTED = [_attempt("FAIL", 0.05, 7), _attempt("FAIL", 0.03, 9),
             _attempt("FAIL", 0.02, 11)]
PASSING = [_attempt("PASS", 0.05, 3)]


def _drive(auto_route, profile, ladder, ratio):
    """Replicate ingest_one's ladder+routing step with a fake attempt_fn."""
    calls = []
    templates = {a["threshold"]: a for a in ladder}

    def attempt_fn(threshold, prof=None):
        calls.append((threshold, prof))
        rec = dict(templates.get(threshold, _attempt("FAIL", threshold, 42)))
        rec["threshold"] = threshold
        rec["profile"] = prof or profile
        return rec

    chosen, attempts = IY.run_coacd_ladder(
        IY.COACD_PROFILES[profile]["ladder"],
        lambda t: attempt_fn(t, profile))
    routing = IY.route_after_ladder(auto_route, profile, chosen, attempts, ratio)
    if routing["triggered"]:
        IY.run_coacd_ladder(IY.COACD_PROFILES[routing["routed_to"]]["ladder"],
                            lambda t: attempt_fn(t, routing["routed_to"]))
    return chosen, attempts, routing, calls


def test_auto_route_off_does_not_trigger_a_second_run():
    chosen, attempts, routing, calls = _drive(False, "standard", CAP_LADDER, 0.01)
    assert routing["triggered"] is False
    assert routing["routed_to"] is None
    assert len(calls) == 3, calls


def test_capped_and_thin_routes_to_thin_wall():
    chosen, attempts, routing, calls = _drive(True, "standard", CAP_LADDER, 0.01)
    assert routing["triggered"] is True
    assert routing["reason"] == "part_cap_hit"
    assert routing["routed_to"] == "thin_wall"
    assert routing["thickness_ratio"] == 0.01
    assert calls[3][1] == "thin_wall"
    args = IY.coacd_args_for(0.05, "thin_wall")
    assert args[args.index("--max-convex-hull") + 1] == "150"


def test_exhausted_and_thick_routes_to_complex_rigid():
    routing = IY.route_after_ladder(True, "standard", EXHAUSTED[-1], EXHAUSTED, 0.10)
    assert routing["triggered"] is True
    assert routing["reason"] == "ladder_exhausted"
    assert routing["routed_to"] == "complex_rigid"
    args = IY.coacd_args_for(0.02, "complex_rigid")
    assert args[args.index("--max-convex-hull") + 1] == "80"
    assert args[-1] == "--real-metric"


def test_a_passing_asset_never_routes():
    _, _, routing, calls = _drive(True, "standard", PASSING, 0.01)
    assert routing["triggered"] is False
    assert len(calls) == 1


def test_routing_section_has_every_field():
    routing = IY.route_after_ladder(True, "standard", CAP_LADDER[-1], CAP_LADDER, 0.01)
    for field in ("triggered", "reason", "thickness_ratio", "routed_to",
                  "standard_profile", "standard_part_count", "standard_status"):
        assert field in routing, field
    assert routing["standard_part_count"] == 42
    assert routing["standard_profile"] == "standard"


def test_non_standard_profiles_never_route():
    routing = IY.route_after_ladder(True, "thin_wall", CAP_LADDER[-1], CAP_LADDER, 0.01)
    assert routing["triggered"] is False


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
