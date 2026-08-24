from __future__ import annotations

import numpy as np
import pytest

from predicate_progress import (
    NormalizedPredicateProgress,
    infer_predicate_dependencies,
)


def test_initial_gap_normalization_makes_metres_and_radians_comparable():
    tracker = NormalizedPredicateProgress(2, gamma=1.0)
    done = np.zeros((1, 2), dtype=bool)
    tracker.reset(done, np.array([[0.2, 2.0]], dtype=np.float32))
    reward, potential = tracker.step(
        done, np.array([[0.1, 1.0]], dtype=np.float32)
    )
    assert reward[0] == pytest.approx(0.5)
    assert potential[0] == pytest.approx(0.5)


def test_container_articulation_cannot_be_banked_before_placement():
    specs = [
        {"pred": "close", "A": "wooden_cabinet_1", "B": None},
        {
            "pred": "in", "A": "akita_black_bowl_1",
            "B": "wooden_cabinet_1_inner_region",
        },
    ]
    dependencies = infer_predicate_dependencies(specs)
    assert dependencies == {0: (1,)}
    tracker = NormalizedPredicateProgress(2, dependencies=dependencies, gamma=1.0)
    # Drawer already closed, but bowl is still at its initial distance.
    tracker.reset(
        np.array([[True, False]]), np.array([[0.0, 0.4]], dtype=np.float32)
    )
    reward, potential = tracker.step(
        np.array([[True, False]]), np.array([[0.0, 0.4]], dtype=np.float32)
    )
    assert reward[0] == 0.0 and potential[0] == 0.0
    # Moving the bowl halfway in now creates signal; no task-id special case.
    reward, potential = tracker.step(
        np.array([[True, False]]), np.array([[0.0, 0.2]], dtype=np.float32)
    )
    assert reward[0] > 0.0 and potential[0] > 0.0


def test_multiple_on_predicates_each_contribute_and_gate_the_fixture_goal():
    specs = [
        {"pred": "on", "A": "moka_1", "B": "flat_stove_1_cook_region"},
        {"pred": "on", "A": "moka_2", "B": "flat_stove_1_cook_region"},
        {"pred": "turnon", "A": "flat_stove_1", "B": None},
    ]
    dependencies = infer_predicate_dependencies(specs)
    assert dependencies == {2: (0, 1)}
    tracker = NormalizedPredicateProgress(3, dependencies=dependencies, gamma=1.0)
    tracker.reset(np.zeros((1, 3), dtype=bool), np.array([[1.0, 1.0, 1.0]]))
    reward, _ = tracker.step(
        np.array([[True, False, True]]), np.array([[0.0, 1.0, 0.0]])
    )
    # First pot contributes 1/3; turn-on is gated by mean placement progress
    # and contributes another (1 * 0.5)/3.
    assert reward[0] == pytest.approx(0.5)


def test_partial_reset_recalibrates_only_selected_worlds():
    tracker = NormalizedPredicateProgress(1, gamma=1.0)
    done = np.zeros((2, 1), dtype=bool)
    tracker.reset(done, np.array([[1.0], [2.0]]))
    tracker.step(done, np.array([[0.5], [1.0]]))
    before = tracker.previous_potential.copy()
    tracker.reset(done, np.array([[4.0], [1.0]]), indices=[0])
    assert tracker.previous_potential[0] == 0.0
    assert tracker.previous_potential[1] == before[1]


def test_nonfinite_predicate_gap_is_rejected():
    tracker = NormalizedPredicateProgress(1)
    with pytest.raises(ValueError, match="non-finite"):
        tracker.reset(np.zeros((1, 1), dtype=bool), np.array([[np.nan]]))
