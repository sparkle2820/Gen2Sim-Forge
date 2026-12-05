#!/usr/bin/env python3
"""Contract tests for the per-suite frozen evaluation driver.

The defects these guard against are both silent-in-production:

* Keying per-task rows by the bare integer locator merges ``libero_spatial/3``
  with ``libero_10/3``.  Nothing raises; the table just reports one wrong
  number.  ``test_same_task_id_in_two_suites_stays_separate`` fails if keys stop
  carrying their suite.
* A base arm that skipped the zero-residual audit would report a residual
  policy as the frozen pipeline's own capability.
"""

from __future__ import annotations

import sys

import pytest
import torch

sys.path.insert(0, "/root/rlinf_run")

import rlinf_suite_frozen_eval as driver


def _rank(rows: list, slots: list) -> dict:
    """One rank result, in the shape `EnvWorker` actually delivers.

    Episode metrics arrive through a boolean mask and are concatenated in
    COMPLETION order, so `success_once[i]` belongs to whichever world finished
    i-th -- not to world i.  `training_task_slot` is masked alongside it and is
    the only thing that identifies the owner.
    """
    return {
        "success_once": torch.tensor(rows, dtype=torch.bool),
        "return": torch.zeros(len(rows), dtype=torch.float64),
        "training_task_slot": torch.tensor(slots, dtype=torch.long),
    }


def test_attribution_follows_the_slot_not_the_position():
    """The regression: a completion-ordered array must not be sliced by position.

    Here every success belongs to slot 1 and every failure to slot 0, but they
    arrive sorted -- successes first -- exactly as an early-terminating success
    and a step-limited failure would. Position-slicing would report slot 0 as
    perfect and slot 1 as dead; the truth is the reverse.
    """
    keys = ("libero_10/4", "libero_10/6")
    result = _rank([True] * 3 + [False] * 3, slots=[1, 1, 1, 0, 0, 0])
    out = driver.per_task_results([result], keys, eval_epochs=1, episodes_per_task=3)
    assert out["libero_10/6"]["successes"] == 3, "slot 1 owns every success"
    assert out["libero_10/4"]["successes"] == 0


def test_interleaved_completion_order_is_attributed_correctly():
    keys = ("libero_goal/0", "libero_goal/1")
    result = _rank([True, False, True, False],
                   slots=[0, 1, 1, 0])
    out = driver.per_task_results([result], keys, eval_epochs=1, episodes_per_task=2)
    assert out["libero_goal/0"]["successes"] == 1
    assert out["libero_goal/1"]["successes"] == 1


def test_results_from_several_ranks_are_pooled_by_slot():
    keys = ("libero_10/2", "libero_10/3")
    a = _rank([True, True], slots=[0, 1])
    b = _rank([False, True], slots=[0, 1])
    out = driver.per_task_results([a, b], keys, eval_epochs=1, episodes_per_task=2)
    assert out["libero_10/2"]["successes"] == 1
    assert out["libero_10/3"]["successes"] == 2


def test_missing_slot_is_refused_rather_than_guessed():
    """Falling back to position is the bug; it must fail loudly instead."""
    keys = ("libero_10/2", "libero_10/3")
    result = {
        "success_once": torch.tensor([True, False], dtype=torch.bool),
        "return": torch.zeros(2, dtype=torch.float64),
    }
    with pytest.raises(KeyError, match="training_task_slot"):
        driver.per_task_results([result], keys, eval_epochs=1, episodes_per_task=1)


def test_unknown_slot_is_refused():
    keys = ("libero_10/2",)
    result = _rank([True], slots=[7])
    with pytest.raises(ValueError, match="not among the"):
        driver.per_task_results([result], keys, eval_epochs=1, episodes_per_task=1)


def test_same_task_id_in_two_suites_stays_separate():
    """The four-suite failure mode: identical integer locators, different tasks."""
    keys = ("libero_spatial/3", "libero_10/3")
    result = _rank([True] * 5 + [False] * 5, slots=[0] * 5 + [1] * 5)
    out = driver.per_task_results([result], keys, eval_epochs=1, episodes_per_task=5)
    assert out["libero_spatial/3"]["successes"] == 5
    assert out["libero_10/3"]["successes"] == 0


def test_duplicate_task_keys_are_rejected():
    with pytest.raises(ValueError, match="unique"):
        driver.per_task_results([], ("libero_10/3", "libero_10/3"))


def test_short_denominator_refuses_instead_of_reporting():
    """An incomplete run must not be reported as a low success rate."""
    keys = ("libero_object/0",)
    result = _rank([True] * 3, slots=[0, 0, 0])
    with pytest.raises(ValueError, match="refusing incomplete evaluation"):
        driver.per_task_results([result], keys, eval_epochs=1, episodes_per_task=20)


def test_missing_raw_fields_raise():
    with pytest.raises(KeyError):
        driver.per_task_results([{"success_once": torch.tensor([True])}],
                         ("libero_10/0",))


def test_wilson_interval_brackets_the_point_estimate():
    low, high = driver._wilson(9, 20)
    assert low < 0.45 < high
    assert 0.0 <= low < high <= 1.0
    with pytest.raises(ValueError):
        driver._wilson(0, 0)


# --------------------------------------------------------------------------
# base-arm audit
# --------------------------------------------------------------------------
def _model_state(final_index: int = 4, nonzero: bool = False) -> dict:
    state = {
        "actor.residual_net.0.weight": torch.randn(8, 8),
        "actor.residual_net.0.bias": torch.randn(8),
        f"actor.residual_net.{final_index}.weight": torch.zeros(7, 8),
        f"actor.residual_net.{final_index}.bias": torch.zeros(7),
        "actor.log_std": torch.full((6,), -2.0),
    }
    if nonzero:
        state[f"actor.residual_net.{final_index}.weight"][0, 0] = 1e-7
    return state


def test_residual_output_keys_picks_the_final_linear():
    weight, bias = driver.residual_output_keys(_model_state())
    assert weight == "actor.residual_net.4.weight"
    assert bias == "actor.residual_net.4.bias"


def test_zero_residual_audit_passes_on_a_fresh_model():
    report = driver.assert_zero_residual(_model_state())
    assert all(row["nonzero"] == 0 for row in report.values())


def test_zero_residual_audit_catches_a_loaded_residual():
    """Even 1e-7 is a loaded weight, not an initialised one."""
    with pytest.raises(RuntimeError, match="E_BASE_AUDIT_NONZERO_RESIDUAL"):
        driver.assert_zero_residual(_model_state(nonzero=True))


def test_audit_refuses_a_model_without_a_residual_head():
    with pytest.raises(RuntimeError, match="E_BASE_AUDIT_NO_RESIDUAL"):
        driver.assert_zero_residual({"actor.log_std": torch.zeros(6)})


def test_fingerprint_audit_refuses_a_base_checkpoint(tmp_path):
    """The residual arm must not silently accept a trunk-only checkpoint."""
    path = tmp_path / "base.pth"
    torch.save({"trunk.weight": torch.zeros(4)}, path)
    with pytest.raises(ValueError, match="refusing possible"):
        driver._choose_audit_fingerprints(str(path))


# --------------------------------------------------------------------------
# spec construction
# --------------------------------------------------------------------------
def test_suite_spec_covers_all_four_suites():
    assert set(driver.SUITES) == {
        "libero_spatial", "libero_object", "libero_goal", "libero_10"
    }
    for suite in driver.SUITES:
        spec = driver.suite_spec(suite, world_size=2)
        assert spec["benchmarks"] == [suite]
        assert spec["physics_solver"] == "newton"
        assert spec["total_envs"] == driver.TOTAL_ENVS


def test_suite_spec_rejects_an_unknown_suite():
    with pytest.raises(ValueError, match="unknown suite"):
        driver.suite_spec("libero_90", world_size=2)


def test_episode_budget_is_internally_consistent():
    """40 envs / 10 tasks x 5 epochs must equal the claimed 20 episodes/task."""
    per_task_envs = driver.TOTAL_ENVS // driver.TASKS_PER_SUITE
    assert per_task_envs * driver.EVAL_EPOCHS == driver.EPISODES_PER_TASK
    assert driver.TASKS_PER_SUITE * driver.EPISODES_PER_TASK == 200
