#!/usr/bin/env python3
"""The metric correction must be exact, must not touch the loss, and must not
quietly do nothing.

The shape arithmetic is tested without RLinf so it runs anywhere; the wrapping
itself needs RLinf and is skipped where it is not installed.
"""
from __future__ import annotations

import os
import sys

import pytest
import torch

# 走到名为 `pipeline` 的那一层再插入，不数 dirname 层数——这些文件在 2026-09-04
# 的拆分里从 pipeline/ 下一层挪到了两层，写死的两层 dirname 就落在了
# pipeline/legacy/ 上，_modpath 从此找不到。
_p = os.path.abspath(__file__)
while os.path.basename(_p) != "pipeline" and _p != "/":
    _p = os.path.dirname(_p)
sys.path.insert(0, _p)

from _modpath import setup as _modpath_setup; _modpath_setup()
from rlinf_metric_fix import (  # noqa: E402
    INFLATED_METRICS,
    corrected_metrics,
    inflation_factor,
)


# --- the factor ------------------------------------------------------------

def test_measured_case_gives_84():
    """The exact shapes measured on our LIBERO run: logprobs (1,12,7),
    loss_mask (1,1,1). 12 action chunks x 7 action dims."""
    ratio = torch.zeros(1, 12, 7)
    mask = torch.ones(1, 1, 1, dtype=torch.bool)
    assert inflation_factor(ratio, mask) == pytest.approx(84.0)


def test_chunk_collapsed_mask_gives_action_dim():
    """`reward_type: chunk_level` with a per-chunk mask: the factor is action_dim."""
    ratio = torch.zeros(4, 12, 7)
    mask = torch.ones(4, 12, 1, dtype=torch.bool)
    assert inflation_factor(ratio, mask) == pytest.approx(7.0)


def test_aligned_shapes_give_one():
    ratio = torch.zeros(4, 12, 7)
    assert inflation_factor(ratio, torch.ones(4, 12, 7, dtype=torch.bool)) == 1.0


def test_partial_mask_counts_only_live_entries():
    """The factor is a ratio of COUNTS, not of shapes: a half-masked batch must
    still come out at action_dim, or the correction would over-divide exactly
    when episodes end early."""
    ratio = torch.zeros(4, 12, 7)
    mask = torch.zeros(4, 12, 1, dtype=torch.bool)
    mask[:2] = True
    assert inflation_factor(ratio, mask) == pytest.approx(7.0)


def test_empty_mask_does_not_divide_by_zero():
    ratio = torch.zeros(2, 3, 7)
    assert inflation_factor(ratio, torch.zeros(2, 3, 1, dtype=torch.bool)) == 1.0


def test_incompatible_shapes_leave_the_numbers_alone():
    """Guessing a factor for a mismatch we do not understand would be worse than
    reporting the raw value."""
    ratio = torch.zeros(4, 12, 7)
    assert inflation_factor(ratio, torch.ones(5, 9, 1, dtype=torch.bool)) == 1.0


def test_none_inputs_are_tolerated():
    assert inflation_factor(None, torch.ones(1, 1, 1)) == 1.0
    assert inflation_factor(torch.zeros(1, 12, 7), None) == 1.0


# --- the rescale -----------------------------------------------------------

def test_corrected_reproduces_the_measured_run():
    """Reported 0.137518 at 84x is a true per-element mean of 0.001637 -- the
    number the probe measured directly on rank 0."""
    out = corrected_metrics({"actor/approx_kl": 0.137518}, 84.0)
    assert out["actor/approx_kl_norm"] == pytest.approx(0.001637, abs=1e-6)


def test_upstream_keys_are_left_untouched():
    """Overwriting them would make our logs incomparable with upstream's."""
    src = {"actor/approx_kl": 1.293, "actor/clip_fraction": 8.4, "actor/ratio": 0.993}
    out = corrected_metrics(src, 84.0)
    assert out["actor/approx_kl"] == 1.293
    assert out["actor/clip_fraction"] == 8.4
    assert out["actor/ratio"] == 0.993, "unrelated metrics must not be rescaled"


def test_clip_fraction_comes_back_into_range():
    """The strongest sign the divisor is wrong: a quantity named `fraction`
    exceeding 1. After correction it must be in [0, 1]."""
    out = corrected_metrics({"actor/clip_fraction": 42.0}, 84.0)
    assert 0.0 <= out["actor/clip_fraction_norm"] <= 1.0


def test_elem_keys_exist_even_when_the_factor_is_one():
    """Otherwise a gate reading `_elem` would fall back to the inflated key on
    exactly the runs where the two differ."""
    out = corrected_metrics({"actor/approx_kl": 0.5, "actor/clip_fraction": 0.1}, 1.0)
    for dst in INFLATED_METRICS.values():
        assert dst in out
    assert out["actor/metric_inflation"] == 1.0


def test_missing_source_key_is_not_invented():
    out = corrected_metrics({"actor/clip_fraction": 1.0}, 7.0)
    assert "actor/approx_kl_norm" not in out


# --- the wrapper -----------------------------------------------------------

@pytest.fixture()
def losses_mod():
    mod = pytest.importorskip("rlinf.algorithms.losses")
    original = mod.compute_ppo_actor_loss
    import rlinf_metric_fix as fix
    fix._installed = False
    yield mod
    mod.compute_ppo_actor_loss = original
    fix._installed = False


def test_wrapper_adds_the_keys_and_preserves_the_loss(losses_mod):
    """The loss object must come through identical -- this patch is metrics-only,
    and a rescaled loss would be far worse than a mislabelled metric."""
    import rlinf_metric_fix as fix

    sentinel = torch.tensor(3.14159)
    calls = {}

    def fake(**kwargs):
        calls.update(kwargs)
        return sentinel, {"actor/approx_kl": 0.137518, "actor/clip_fraction": 42.0}

    losses_mod.compute_ppo_actor_loss = fake
    assert fix.install(verbose=False)

    loss, metrics = losses_mod.compute_ppo_actor_loss(
        logprobs=torch.zeros(1, 12, 7),
        old_logprobs=torch.zeros(1, 12, 7),
        loss_mask=torch.ones(1, 1, 1, dtype=torch.bool),
    )
    assert loss is sentinel, "the loss must be passed through unchanged"
    assert metrics["actor/metric_inflation"] == pytest.approx(84.0)
    assert metrics["actor/approx_kl_norm"] == pytest.approx(0.001637, abs=1e-6)
    assert metrics["actor/approx_kl"] == 0.137518, "raw value must survive"
    assert calls, "the original must actually have been called"


def test_install_does_not_stack_wrappers(losses_mod):
    """`sitecustomize` runs in every process and can be imported more than once.

    This asserts the guard directly -- the symbol must be the same object after
    a second install. Asserting the NUMBERS instead would not test the guard:
    see the next test for why double-wrapping happens to be harmless anyway,
    which is exactly what would make a numeric assertion here decorative.
    """
    import rlinf_metric_fix as fix

    losses_mod.compute_ppo_actor_loss = lambda **kw: (torch.tensor(0.0), {})
    assert fix.install(verbose=False)
    first = losses_mod.compute_ppo_actor_loss

    fix._installed = False          # simulate a fresh import of this module
    assert fix.install(verbose=False)
    assert losses_mod.compute_ppo_actor_loss is first, (
        "wrapped a second time; the chain grows once per import"
    )


def test_double_wrapping_would_not_double_divide(losses_mod):
    """A property of the design, recorded so nobody 'simplifies' it away.

    Because the upstream key is left untouched, a second correction recomputes
    from the same raw value rather than from the already-corrected one. That is
    the reason the guard above has to be tested by identity and not by numbers.
    """
    import rlinf_metric_fix as fix

    inner = corrected_metrics({"actor/approx_kl": 84.0}, 84.0)
    assert inner["actor/approx_kl_norm"] == pytest.approx(1.0)
    outer = corrected_metrics(inner, 84.0)
    assert outer["actor/approx_kl_norm"] == pytest.approx(1.0)
    del fix


def test_metric_width_is_reported_when_the_logprob_is_pre_aggregated(losses_mod):
    """`chunk_level` hands us one scalar per sequence, already summed over
    num_chunks*action_dim. Without the width, a reader compares that sum to a
    per-token rule of thumb -- which is how a run at ~0.1 per element got called
    'violently unstable' at a reported 8.4."""
    import rlinf_metric_fix as fix

    losses_mod.compute_ppo_actor_loss = lambda **kw: (
        torch.tensor(0.0), {"actor/approx_kl": 8.4}
    )
    assert fix.install(verbose=False)
    _, m = losses_mod.compute_ppo_actor_loss(
        logprobs=torch.zeros(1), loss_mask=torch.ones(1, dtype=torch.bool))
    assert m["actor/metric_width"] == 84.0
    assert m["actor/approx_kl_norm"] / m["actor/metric_width"] == pytest.approx(0.1)


def test_refuses_to_wrap_an_already_fixed_upstream(losses_mod):
    """With RLinf#1475 applied, the metric is already per-element. Wrapping
    would divide by 84 a SECOND time, and the result -- a reassuringly small KL
    -- would look exactly like success. The factor comes from shapes, which are
    identical either way, so there is no behavioural way to notice."""
    import rlinf_metric_fix as fix

    def already_fixed(**kw):
        metrics_mask_count = 1          # noqa: F841  (the marker this detects)
        return torch.tensor(0.0), {"actor/approx_kl": 0.1}

    losses_mod.compute_ppo_actor_loss = already_fixed
    assert fix.install(verbose=False)
    assert losses_mod.compute_ppo_actor_loss is already_fixed, (
        "wrapped an upstream that already normalizes -- this double-divides"
    )


def test_still_wraps_an_unfixed_upstream(losses_mod):
    """The guard above must not be so eager that it disables the fix."""
    import rlinf_metric_fix as fix

    def not_fixed(**kw):
        return torch.tensor(0.0), {"actor/approx_kl": 8.4}

    losses_mod.compute_ppo_actor_loss = not_fixed
    assert fix.install(verbose=False)
    assert losses_mod.compute_ppo_actor_loss is not not_fixed
