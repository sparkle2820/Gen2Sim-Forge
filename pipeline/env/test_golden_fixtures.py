#!/usr/bin/env python3
"""Tests for the golden fixtures.

The one that matters most is `render_gap_task_cannot_be_pinned_silently`: a
fixture built from a broken run makes the breakage the reference, and every
later check confirms it. That converts a bug into a specification, which is
worse than having no fixture at all.

Mutation-verified:
  drop the render-gap refusal       -> render_gap_task_cannot_be_pinned_silently
  allow a single-engine fixture     -> one_engine_is_not_a_cross_engine_reference
  hash bytes without shape          -> hash_distinguishes_shape
  compare_to_fixture returns bool   -> differences_say_where_not_just_that
  unknown engine returns []         -> comparing_against_nothing_is_refused
  drop the schema_version check     -> schema_version_mismatch_is_refused
"""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _modpath import setup as _modpath_setup; _modpath_setup()
from golden_fixtures import (  # noqa: E402
    FIXTURE_SCHEMA_VERSION, MAX_RENDER_MAE, EngineOutputs, FixtureCase,
    FixtureSet, compare_to_fixture, cross_engine_report, sha256_array,
)

H = "a" * 64
H2 = "b" * 64


def _out(**kw):
    base = dict(reward=0.0, proprio=[0.0] * 8,
                main_image_sha256=H, wrist_image_sha256=H)
    base.update(kw)
    return EngineOutputs(**base)


def _case(**kw):
    base = dict(suite="libero_spatial", task_id=0, init_index=0,
                qpos=[0.0] * 9, qvel=[0.0] * 9,
                engines={"cpu": _out(), "mjwarp": _out()})
    base.update(kw)
    return FixtureCase(**base)


# --- the refusal that keeps a bug from becoming a specification ------------

def test_render_gap_task_cannot_be_pinned_silently():
    """Four LIBERO tasks render at MAE 40-46. Pinning one without saying so
    would make the render gap the expected answer."""
    with pytest.raises(ValueError, match="would make the render gap"):
        _case(render_mae=44.5)


def test_render_gap_can_be_pinned_with_an_acknowledgement():
    c = _case(render_mae=44.5,
              render_gap_acknowledged="pinned to track the directional-light gap")
    assert c.render_mae == 44.5


def test_a_task_under_the_threshold_needs_no_acknowledgement():
    assert _case(render_mae=MAX_RENDER_MAE - 0.1).render_gap_acknowledged is None


def test_one_engine_is_not_a_cross_engine_reference():
    with pytest.raises(ValueError, match="just a recording"):
        _case(engines={"mjwarp": _out()})


def test_a_fixture_with_no_state_is_refused():
    with pytest.raises(ValueError, match="pins nothing"):
        _case(qpos=[])


# --- hashing ----------------------------------------------------------------

def test_hash_distinguishes_shape():
    """Same bytes, different shape, different observation."""
    a = np.arange(12, dtype=np.uint8).reshape(2, 6)
    b = np.arange(12, dtype=np.uint8).reshape(6, 2)
    assert sha256_array(a) != sha256_array(b)


def test_hash_distinguishes_dtype():
    a = np.zeros(4, dtype=np.uint8)
    b = np.zeros(4, dtype=np.float32)
    assert sha256_array(a) != sha256_array(b)


def test_hash_is_stable_across_non_contiguous_views():
    base = np.arange(24, dtype=np.uint8).reshape(4, 6)
    assert sha256_array(base[:, ::-1]) == sha256_array(
        np.ascontiguousarray(base[:, ::-1]))


def test_a_digest_shaped_wrong_is_refused():
    with pytest.raises(ValueError, match="not a sha256"):
        _out(main_image_sha256="deadbeef")


# --- comparison says WHERE --------------------------------------------------

def test_identical_output_reports_no_differences():
    assert compare_to_fixture(_case(), "cpu", _out()) == []


def test_differences_say_where_not_just_that():
    diffs = compare_to_fixture(
        _case(), "cpu", _out(reward=1.0, proprio=[9.0] * 8, main_image_sha256=H2))
    joined = " | ".join(diffs)
    assert "reward" in joined and "proprio" in joined and "main image" in joined
    assert len(diffs) == 3


def test_proprio_difference_is_reported_with_its_magnitude():
    obs = _out(proprio=[0.0] * 7 + [0.5])
    diffs = compare_to_fixture(_case(), "cpu", obs)
    assert len(diffs) == 1 and "0.5" in diffs[0]


def test_proprio_length_change_is_its_own_finding():
    """A dim added or dropped is a contract change, not a numeric drift."""
    diffs = compare_to_fixture(_case(), "cpu", _out(proprio=[0.0] * 7))
    assert any("length" in d for d in diffs)


def test_comparing_against_nothing_is_refused():
    """An unpinned engine must raise, not report zero differences."""
    with pytest.raises(KeyError, match="not pinned"):
        compare_to_fixture(_case(), "newton", _out())


# --- the cross-engine report ------------------------------------------------

def test_cross_engine_report_covers_every_pinned_channel():
    c = _case(engines={"cpu": _out(), "mjwarp": _out(main_image_sha256=H2)},
              success=True, render_mae=5.2)
    r = cross_engine_report(c, "cpu", "mjwarp")
    assert r["success"] is True
    assert r["main_image_identical"] is False
    assert r["wrist_image_identical"] is True
    assert r["render_mae"] == 5.2


def test_cross_engine_report_refuses_an_unpinned_engine():
    with pytest.raises(KeyError):
        cross_engine_report(_case(), "cpu", "genesis")


# --- persistence ------------------------------------------------------------

def test_round_trip(tmp_path):
    p = os.path.join(str(tmp_path), "f.json")
    FixtureSet(name="s", cases=[_case(render_mae=3.0)]).to_json(p)
    back = FixtureSet.from_json(p)
    assert back.cases[0].engines["mjwarp"].proprio == [0.0] * 8
    assert back.cases[0].render_mae == 3.0


def test_loading_revalidates(tmp_path):
    """A hand-edited fixture that would not have been accepted must not load."""
    p = os.path.join(str(tmp_path), "f.json")
    FixtureSet(name="s", cases=[_case(render_mae=3.0)]).to_json(p)
    doc = json.load(open(p))
    doc["cases"][0]["render_mae"] = 44.5
    json.dump(doc, open(p, "w"))
    with pytest.raises(ValueError, match="would make the render gap"):
        FixtureSet.from_json(p)


def test_schema_version_mismatch_is_refused(tmp_path):
    p = os.path.join(str(tmp_path), "f.json")
    FixtureSet(name="s", cases=[_case()]).to_json(p)
    doc = json.load(open(p))
    doc["schema_version"] = FIXTURE_SCHEMA_VERSION + 1
    json.dump(doc, open(p, "w"))
    with pytest.raises(ValueError, match="schema_version"):
        FixtureSet.from_json(p)


if __name__ == "__main__":
    import subprocess
    sys.exit(subprocess.call([sys.executable, "-m", "pytest", "-q", __file__]))


def test_success_is_a_property_of_the_state_not_the_engine():
    """`CONTEXT.md` makes CPU MuJoCo the judge, and MJWarp is evaluated by
    copying its state into MuJoCo and asking the same function. At a pinned
    state the two verdicts are identical BY CONSTRUCTION, so a per-engine
    `success` field yields a `success_agrees` that is always true -- a check
    that reads as meaningful and tests nothing. It lives on the case.
    """
    import inspect
    from golden_fixtures import EngineOutputs as EO
    assert "success" not in inspect.signature(EO).parameters
    assert "success" in inspect.signature(FixtureCase).parameters
