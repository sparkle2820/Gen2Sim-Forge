"""Pin the per-task oversampling math used by the t0/t1 corpus-imbalance sweep.

`turbovla_task_oversample.py` exists because FIX_REPORT.md §8.2 measured
libero_10/t0 at 33 training episodes against t1's 49 in the exact corpus
that trained `turbovla_step_2200.pth` -- t0 and t1 share LIVING_ROOM_SCENE2,
so this is the cleanest pair in the corpus to compare. These tests pin the
weighting arithmetic (not the live TFDS iteration, which needs a real
corpus directory and the vendored `turbovla` package -- unavailable outside
the training machine, hence the module-level skip below, matching every
other GPU/dependency-gated test in this directory).

The property that matters most and gets the most direct test coverage:
weight=1.0 (every task this sweep does not explicitly name) must reduce to
"always exactly 1 repeat, never touches the RNG" -- that is what makes this
patch a strict superset of stock `LiberoMixedRLDSDataset` behaviour rather
than a different sampling scheme applied uniformly to a corpus that mostly
should not change at all.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("tensorflow_datasets")
pytest.importorskip("turbovla")

# 走到名为 `pipeline` 的那一层再插入，不数 dirname 层数——这些文件在 2026-09-04
# 的拆分里从 pipeline/ 下一层挪到了两层，写死的两层 dirname 就落在了
# pipeline/legacy/ 上，_modpath 从此找不到。
_p = os.path.abspath(__file__)
while os.path.basename(_p) != "pipeline" and _p != "/":
    _p = os.path.dirname(_p)
sys.path.insert(0, _p)

from _modpath import setup as _modpath_setup; _modpath_setup()
import turbovla_task_oversample as oversample  # noqa: E402


def test_weight_one_always_yields_exactly_one_repeat_and_never_touches_rng():
    """The no-op case: an untouched RNG stream (weight=1.0 must not consume
    a draw) proves this can't perturb which episodes any *other* task's
    fractional oversampling lands on, since RNG draws are consumed in
    iteration order across the whole corpus.
    """
    rng = np.random.default_rng(0)
    state_before = rng.bit_generator.state
    for _ in range(50):
        assert oversample.weighted_repeat_count(1.0, rng) == 1
    assert rng.bit_generator.state == state_before, (
        "weight=1.0 must never draw from the RNG -- stock episodes must be "
        "bit-for-bit unaffected by this patch being installed"
    )


def test_weight_zero_drops_the_episode():
    rng = np.random.default_rng(0)
    for _ in range(50):
        assert oversample.weighted_repeat_count(0.0, rng) == 0


def test_integer_weight_is_exact_no_randomness():
    rng = np.random.default_rng(0)
    for _ in range(50):
        assert oversample.weighted_repeat_count(3.0, rng) == 3


def test_negative_weight_rejected():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        oversample.weighted_repeat_count(-0.5, rng)


@pytest.mark.parametrize("weight", [0.3, 49.0 / 33.0, 1.9, 2.6])
def test_fractional_weight_converges_to_its_own_value_in_expectation(weight):
    """This is the actual oversampling lever: t0's default weight (49/33,
    FIX_REPORT.md §8.2) is fractional, so a single training pass sees SOME
    t0 episodes once and others twice -- not a uniform "everyone gets
    1.48 copies" (impossible for integer repeat counts). Over many draws
    the *mean* repeat count must converge to the requested weight; a large
    n and a loose tolerance keep this from being a flaky statistical test.
    """
    rng = np.random.default_rng(12345)
    draws = [oversample.weighted_repeat_count(weight, rng) for _ in range(200_000)]
    assert abs(np.mean(draws) - weight) < 0.01


def test_decode_language_handles_bytes():
    assert oversample._decode_language(b"put both the alphabet soup and the tomato sauce in the basket") == (
        "put both the alphabet soup and the tomato sauce in the basket"
    )


def test_decode_language_handles_ndarray_wrapped_bytes():
    wrapped = np.array([b"put the bowl on the plate"])
    assert oversample._decode_language(wrapped) == "put the bowl on the plate"


def test_decode_language_handles_0d_ndarray():
    wrapped = np.array(b"turn on the stove")
    assert oversample._decode_language(wrapped) == "turn on the stove"


def test_default_weights_target_t0_to_match_t1s_episode_count():
    """Pin the actual number FIX_REPORT.md §8.2 measured, so a future corpus
    re-tally that changes t0's count doesn't silently leave this sweep
    targeting a stale ratio -- this test breaks loudly instead.
    """
    t0_language = "put both the alphabet soup and the tomato sauce in the basket"
    assert t0_language in oversample.LiberoMixedRLDSDatasetOversampled.DEFAULT_WEIGHTS
    weight = oversample.LiberoMixedRLDSDatasetOversampled.DEFAULT_WEIGHTS[t0_language]
    assert abs(weight - 49.0 / 33.0) < 1e-9


def test_episode_weight_looks_up_by_first_step_language_only():
    """`_episode_weight` must key off the FIRST step's language (matching
    `tally_corpus_tasks2.py`'s own grouping key, FIX_REPORT.md §8.2) --
    not `episode_metadata.file_path`, which that report's first (failed)
    tally attempt used and which is unique per episode, not per task.
    """
    instance = object.__new__(oversample.LiberoMixedRLDSDatasetOversampled)
    instance.oversample_weights = {"put the bowl on the plate": 2.0}

    matching_episode = {
        "steps": [
            {"language_instruction": b"put the bowl on the plate"},
            {"language_instruction": b"put the bowl on the plate"},
        ]
    }
    assert instance._episode_weight(matching_episode) == 2.0

    other_episode = {
        "steps": [{"language_instruction": b"turn on the stove"}],
    }
    assert instance._episode_weight(other_episode) == 1.0

    empty_episode = {"steps": []}
    assert instance._episode_weight(empty_episode) == 1.0
