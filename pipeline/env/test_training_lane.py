#!/usr/bin/env python3
"""Tests for the lane gate.

The requirement it enforces is one sentence: a reference-lane number must not be
reported as a scale-up result. What makes that hard is that both lanes emit
IDENTICAL metric keys, so a mixed table looks exactly like a clean one.

Mutation-verified:
  lane_from_log defaults instead of raising  -> unclassifiable_log_is_refused
  drop the CPU-fallback check                -> fallback_run_is_reference
  refuse_mixed_lanes returns instead of raising -> mixed_lanes_are_refused
  assert_scale_lane accepts any lane         -> reference_runs_are_not_scale_results
  RunRecord stops hashing the log            -> record_pins_the_log_it_derived_from
"""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _modpath import setup as _modpath_setup; _modpath_setup()
from training_lane import (  # noqa: E402
    REFERENCE, SCALE, RunRecord, assert_scale_lane, lane_from_log,
    refuse_mixed_lanes,
)


def _log(tmp, text, name="run.log"):
    p = os.path.join(str(tmp), name)
    open(p, "w").write(text)
    return p


def _rec(name, lane, **kw):
    base = dict(name=name, lane=lane, verdict="COMPLETED", steps=40, budget=40,
                log_sha256="0" * 64)
    base.update(kw)
    return RunRecord(**base)


# --- lane is read, not declared --------------------------------------------

def test_mjwarp_run_is_scale(tmp_path):
    assert lane_from_log(_log(tmp_path, "loading mujoco_warp 3.10\nstep 1\n")) == SCALE


def test_fallback_run_is_reference(tmp_path):
    """A run that imported mujoco_warp and THEN fell back is reference.

    This ordering is the whole reason both markers are checked: the fallback
    path still imports the module first, so presence of `mujoco_warp` alone
    proves nothing.
    """
    text = "importing mujoco_warp\nusing OffScreenRenderEnv\nstep 1\n"
    assert lane_from_log(_log(tmp_path, text)) == REFERENCE


def test_subproc_vector_env_also_counts_as_fallback(tmp_path):
    text = "mujoco_warp ok\nSubprocVectorEnv started\n"
    assert lane_from_log(_log(tmp_path, text)) == REFERENCE


def test_unclassifiable_log_is_refused(tmp_path):
    """A truncated log from a crashed scale run has no markers. Calling it
    `reference` would quietly downgrade a result instead of saying we do not know.
    """
    with pytest.raises(ValueError, match="cannot be determined"):
        lane_from_log(_log(tmp_path, "starting up\n"))


def test_missing_log_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError):
        lane_from_log(os.path.join(str(tmp_path), "nope.log"))


# --- the record ------------------------------------------------------------

def test_record_pins_the_log_it_derived_from(tmp_path):
    """The lane is derived from the log, so a record whose log has changed is a
    record whose lane claim is no longer checkable."""
    p = _log(tmp_path, "mujoco_warp\n")
    r = RunRecord.from_log("r0", p, verdict="COMPLETED", steps=40, budget=40)
    assert r.lane == SCALE and len(r.log_sha256) == 64
    before = r.log_sha256
    open(p, "a").write("more\n")
    again = RunRecord.from_log("r0", p, verdict="COMPLETED", steps=40, budget=40)
    assert again.log_sha256 != before


def test_unknown_lane_string_is_refused():
    with pytest.raises(ValueError, match="lane must be one of"):
        _rec("r", "gpu")


def test_more_steps_than_budget_is_refused():
    with pytest.raises(ValueError, match="budget"):
        _rec("r", SCALE, steps=41, budget=40)


def test_record_round_trips(tmp_path):
    p = os.path.join(str(tmp_path), "rec.json")
    _rec("r0", SCALE, metrics={"actor/approx_kl_norm": 0.9}).to_json(p)
    back = RunRecord.from_json(p)
    assert back.lane == SCALE and back.metrics["actor/approx_kl_norm"] == 0.9


# --- the gate --------------------------------------------------------------

def test_mixed_lanes_are_refused():
    with pytest.raises(ValueError, match="mixes lanes"):
        refuse_mixed_lanes([_rec("a", SCALE), _rec("b", REFERENCE)],
                           claim="throughput table")


def test_the_error_names_which_runs_are_which():
    """"Mixed lanes" alone sends the reader looking; the names say where."""
    with pytest.raises(ValueError, match="cpu_run"):
        refuse_mixed_lanes([_rec("gpu_run", SCALE), _rec("cpu_run", REFERENCE)],
                           claim="t")


def test_consistent_lanes_pass_and_return_the_lane():
    assert refuse_mixed_lanes([_rec("a", SCALE), _rec("b", SCALE)],
                              claim="t") == SCALE


def test_empty_report_is_refused():
    with pytest.raises(ValueError, match="not a result"):
        refuse_mixed_lanes([], claim="t")


def test_reference_runs_are_not_scale_results():
    """The requirement, directly: a consistent set of reference runs passes the
    mixing check and is still not a scale-up result."""
    recs = [_rec("a", REFERENCE), _rec("b", REFERENCE)]
    refuse_mixed_lanes(recs, claim="t")            # internally consistent
    with pytest.raises(ValueError, match="not for claims about GPU scale-up"):
        assert_scale_lane(recs, claim="scaling report")


def test_scale_runs_pass_the_scale_assertion():
    assert_scale_lane([_rec("a", SCALE)], claim="scaling report")


if __name__ == "__main__":
    import subprocess
    sys.exit(subprocess.call([sys.executable, "-m", "pytest", "-q", __file__]))


# --- ③ the string markers are a fragile dependency on upstream log text ------

UPSTREAM_MARKERS = {
    # what we match          : what it proves, and where it comes from
    "OffScreenRenderEnv": "RLinf's own CPU LIBERO env class name",
    "SubprocVectorEnv": "RLinf's CPU vector env class name",
    "mujoco_warp": "the MJWarp module name, printed on import",
}


def test_markers_are_documented_with_what_each_proves():
    """Lane detection matches strings in someone else's log output.

    Upstream renaming a class or changing an import banner breaks this, and no
    test can prevent that -- the fixtures here are logs I wrote. What this pins
    is the two things that ARE in our control:

      1. every marker the code matches on is listed here with its provenance,
         so the fragile dependency is visible rather than buried in a regex;
      2. the failure direction stays "unclassifiable -> raise", never a silent
         misclassification.
    """
    import training_lane as tl
    pattern_text = tl.CPU_FALLBACK.pattern + "|" + tl.MJWARP_LOADED.pattern
    for marker in UPSTREAM_MARKERS:
        assert marker in pattern_text, (
            f"{marker!r} is documented here but no longer matched -- either the "
            f"detection changed or this list went stale")
    for alt in pattern_text.split("|"):
        assert alt in UPSTREAM_MARKERS, (
            f"{alt!r} is matched but undocumented: every string we depend on "
            f"upstream printing must be listed with what it proves")


def test_an_upstream_rename_degrades_to_refusal_not_misclassification():
    """The scenario this must survive: upstream renames its CPU env class.

    A run that fell back would then match nothing. The requirement is that it
    becomes UNCLASSIFIABLE -- not that it silently reads as `scale`, which would
    put a reference-lane number into a scale-up table, the exact outcome the
    module exists to prevent.
    """
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        # a fallback run under a hypothetical future upstream naming
        p = os.path.join(d, "renamed.log")
        open(p, "w").write("using CpuVectorEnvV2\nstep 1\n")
        with pytest.raises(ValueError, match="cannot be determined"):
            lane_from_log(p)


def test_a_renamed_fallback_that_still_imports_warp_is_the_dangerous_case(tmp_path):
    """⚠️ Known limitation, pinned so it is not mistaken for safety.

    If upstream renames the fallback class AND the log still shows
    `mujoco_warp` (it is imported before the fallback), detection reads `scale`
    for a run that actually fell back. That is a silent misclassification and
    this module cannot catch it -- the marker is the only evidence available.

    Recorded as a test rather than a comment so the behaviour is visible, and so
    that anyone adding a stronger signal (an explicit banner from our own env
    wrapper, say) has a place that shows why it is worth doing.
    """
    p = _log(tmp_path, "importing mujoco_warp\nusing CpuVectorEnvV2\n")
    assert lane_from_log(p) == SCALE      # WRONG, and knowably so


def test_metrics_source_refuses_the_lossy_fallback():
    """Reading metrics must not silently degrade to parsing the text table.

    The table truncates values with an ellipsis -- 80 occurrences in one real
    run -- so a fallback would return numbers that are wrong without looking it.
    """
    import ast
    import training_lane as tl
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "training_lane.py")).read()
    node = next(n for n in ast.walk(ast.parse(src))
                if isinstance(n, ast.FunctionDef)
                and n.name == "metrics_from_tensorboard")
    assert "raise RuntimeError" in ast.get_source_segment(src, node)
    # The docstring legitimately SHOWS the truncated table, so check the code
    # only -- the first version of this test flagged the example.
    code = ast.Module(body=[n for n in node.body
                            if not (isinstance(n, ast.Expr)
                                    and isinstance(n.value, ast.Constant))],
                      type_ignores=[])
    body_src = ast.unparse(code)
    for lossy in ("│", "split('=')", 'split("=")'):
        assert lossy not in body_src, f"text-table parsing crept in: {lossy!r}"
