#!/usr/bin/env python3
"""The stochastic head must not move the SFT policy, and its log-prob must be real.

Two properties carry the whole thing:

  * **Determinism is bitwise, not approximate.** The 94.0% in-domain checkpoint
    is the RL starting point only if `deterministic=True` reproduces the SFT
    head exactly. `_trunk` re-implements `TurboVLAActionHead.forward` (it needs
    the hidden state, which the original throws away), so that copy is the thing
    most likely to drift -- and the bitwise assertion is what catches drift.

  * **The log-prob is checked against an independent construction**, not against
    itself: `torch.distributions.TransformedDistribution` with a `TanhTransform`
    computes the same quantity through completely different code. A formula can
    be self-consistent and still wrong; only an outside reference finds that.

Tests use the REAL `TurboVLAActionHead` rather than a stand-in. A stub that does
not behave like the thing it replaces makes the test decorative -- and here the
detail that matters (the trailing `tanh`) is exactly what a stub would gloss.
"""
from __future__ import annotations

import math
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
from turbovla_stochastic_head import (        # noqa: E402
    TurboVLAStochasticHead,
    tanh_normal_log_prob,
)

_ah = pytest.importorskip(
    "turbovla.models.action_head",
    reason="needs the TurboVLA package; a stub would not exercise the tanh",
)
_cfg = pytest.importorskip("turbovla.models.configuration")

HIDDEN, NHEADS, FF = 64, 4, 128
ACTION_DIM, HORIZON, STATE_DIM = 7, 12, 8


def _make(state_dependent_std=False, value_head=True, init_log_std=-1.6):
    torch.manual_seed(0)
    cfg = _cfg.ActionHeadConfig(
        action_dim=ACTION_DIM, state_dim=STATE_DIM, horizon=HORIZON,
        num_state_tokens=2, num_layers=2, mlp_hidden_dim=64,
        state_hidden_dim=64, dropout=0.0,
    )
    det = _ah.TurboVLAActionHead(cfg, HIDDEN, NHEADS, FF).eval()
    head = TurboVLAStochasticHead(
        det, hidden_dim=HIDDEN, action_dim=ACTION_DIM, horizon=HORIZON,
        init_log_std=init_log_std, state_dependent_std=state_dependent_std,
        value_head=value_head,
    ).eval()
    return det, head


def _inputs(batch=3, tokens=5):
    torch.manual_seed(1)
    return torch.randn(batch, tokens, HIDDEN), torch.randn(batch, STATE_DIM)


# ---------------------------------------------------------------------------
# the SFT checkpoint must stay exactly on the policy mean
# ---------------------------------------------------------------------------

def test_deterministic_matches_sft_head_bitwise():
    det, head = _make()
    vl, st = _inputs()
    with torch.no_grad():
        reference = det(vl, st)
        action, pre_tanh, _, _ = head.act(vl, st, deterministic=True)
    assert torch.equal(action, reference), (
        f"deterministic action drifted from the SFT head: "
        f"max |diff| = {(action - reference).abs().max().item():.3e}"
    )
    assert torch.equal(torch.tanh(pre_tanh), reference)


def test_sampling_actually_differs_from_the_mean():
    """Otherwise the bitwise test above would pass for a head that never samples."""
    _, head = _make()
    vl, st = _inputs()
    a1, _, _, _ = head.act(vl, st, deterministic=False)
    a2, _, _, _ = head.act(vl, st, deterministic=False)
    mean_a, _, _, _ = head.act(vl, st, deterministic=True)
    assert not torch.equal(a1, a2), "two samples are identical -- sampling is dead"
    assert not torch.equal(a1, mean_a)


def test_actions_stay_in_the_squashed_range():
    _, head = _make(init_log_std=1.0)              # deliberately wide
    vl, st = _inputs()
    action, _, _, _ = head.act(vl, st)
    assert action.abs().max() <= 1.0


# ---------------------------------------------------------------------------
# the log-prob, against an independent construction
# ---------------------------------------------------------------------------

def test_log_prob_matches_torch_distributions():
    """Compared in float64 on purpose.

    In float32 the two agree only to ~2e-5, which is too loose to distinguish a
    correct formula from a subtly wrong one. Raising the precision instead of
    the tolerance settles which it is: at float64 the gap is **1.4e-13**, i.e.
    the formulas are identical and float32 was showing rounding. Loosening the
    tolerance would have hidden a real error just as happily.
    """
    from torch.distributions import Normal, TanhTransform, TransformedDistribution

    torch.manual_seed(2)
    mean = torch.randn(4, HORIZON, ACTION_DIM, dtype=torch.float64)
    log_std = torch.randn(4, HORIZON, ACTION_DIM, dtype=torch.float64).clamp(-2, 0)
    pre = mean + log_std.exp() * torch.randn_like(mean)

    ours = tanh_normal_log_prob(pre, mean, log_std)
    ref_dist = TransformedDistribution(
        Normal(mean, log_std.exp()), [TanhTransform(cache_size=1)]
    )
    reference = ref_dist.log_prob(torch.tanh(pre))
    assert torch.allclose(ours, reference, atol=1e-10), (
        f"max |diff| = {(ours - reference).abs().max().item():.3e}"
    )


def test_log_prob_survives_saturation():
    """A trained policy lives at |a| -> 1. `log(1 - tanh(u)^2)` underflows there;
    the stable form must not."""
    mean = torch.zeros(1, 2, 2)
    log_std = torch.zeros(1, 2, 2)
    pre = torch.tensor([[[0.0, 8.0], [-12.0, 20.0]]])
    out = tanh_normal_log_prob(pre, mean, log_std)
    assert torch.isfinite(out).all(), out

    naive = (
        -0.5 * pre ** 2 - 0.5 * math.log(2 * math.pi)
        - torch.log(1 - torch.tanh(pre) ** 2)
    )
    assert not torch.isfinite(naive).all(), (
        "the naive form did not blow up on these inputs, so this test proves nothing"
    )


# ---------------------------------------------------------------------------
# PPO plumbing
# ---------------------------------------------------------------------------

def test_evaluate_actions_reproduces_the_sampling_log_prob():
    """The PPO ratio is exp(new - old); at the same parameters it must be 1."""
    _, head = _make()
    vl, st = _inputs()
    action, pre_tanh, log_prob, _ = head.act(vl, st)
    with torch.no_grad():
        again, entropy, value = head.evaluate_actions(vl, st, pre_tanh=pre_tanh)
    assert torch.allclose(again, log_prob, atol=1e-5)
    assert torch.allclose(entropy, -log_prob, atol=1e-5)
    assert value.shape == (vl.shape[0],)


def test_evaluate_actions_refuses_lossy_atanh_by_default():
    _, head = _make()
    vl, st = _inputs()
    action, _, _, _ = head.act(vl, st)
    with pytest.raises(ValueError, match="atanh"):
        head.evaluate_actions(vl, st, action=action)
    with pytest.raises(ValueError, match="pre_tanh"):
        head.evaluate_actions(vl, st)
    lp, _, _ = head.evaluate_actions(vl, st, action=action, allow_atanh=True)
    assert torch.isfinite(lp).all()


def test_log_prob_is_summed_over_the_whole_chunk():
    """One policy call emits the whole chunk, so it is one joint action. Scoring
    per timestep would claim decisions the policy never made separately."""
    _, head = _make()
    vl, st = _inputs(batch=3)
    _, _, log_prob, _ = head.act(vl, st)
    assert log_prob.shape == (3,)


def test_narrower_std_means_lower_entropy():
    _, wide = _make(init_log_std=0.0)
    _, narrow = _make(init_log_std=-2.0)
    vl, st = _inputs()
    ew = wide.base_entropy(wide._log_std(torch.zeros(3, HORIZON, HIDDEN)))
    en = narrow.base_entropy(narrow._log_std(torch.zeros(3, HORIZON, HIDDEN)))
    assert (en < ew).all()


def test_gradients_reach_log_std_and_the_value_head():
    _, head = _make()
    head.train()
    vl, st = _inputs()
    mean, log_std, value = head(vl, st)
    pre = mean + log_std.exp() * torch.randn_like(mean)
    loss = tanh_normal_log_prob(pre, mean, log_std).sum() + value.sum()
    loss.backward()
    assert head.log_std.grad is not None and head.log_std.grad.abs().sum() > 0
    assert all(p.grad is not None for p in head.value_head.parameters())


# --------------------------------------------------------------------------
# saturated pre-tanh means (measured: |mu| reaches ~12 on real LIBERO frames)
# --------------------------------------------------------------------------

def test_clamp_does_not_touch_the_greedy_action():
    """The clamp is for the DISTRIBUTION. `deterministic=True` must stay
    bit-identical to the SFT head even where the mean saturates -- that identity
    is why the in-domain checkpoint is a valid RL starting point."""
    det, head = _make()
    with torch.no_grad():                       # force saturation
        det.decoder.action_projection.layers[-1].bias.fill_(12.0)
    vl, st = _inputs()
    with torch.no_grad():
        reference = det(vl, st)
        action, _, _, _ = head.act(vl, st, deterministic=True)
    assert torch.equal(action, reference)


def test_clamp_bounds_the_sampled_pre_tanh():
    det, head = _make()
    with torch.no_grad():
        det.decoder.action_projection.layers[-1].bias.fill_(12.0)
    vl, st = _inputs()
    _, pre_tanh, _, _ = head.act(vl, st, deterministic=False)
    assert pre_tanh.abs().max() < head.mean_clamp + 6 * math.exp(-1.6), \
        f"sampled pre_tanh {pre_tanh.abs().max():.2f} escaped the clamp"

    _, unclamped_head = _make()
    unclamped_head.mean_clamp = None
    with torch.no_grad():
        unclamped_head.det_head.decoder.action_projection.layers[-1].bias.fill_(12.0)
    _, pre_unclamped, _, _ = unclamped_head.act(vl, st, deterministic=False)
    assert pre_unclamped.abs().max() > 10, "control arm did not saturate"


def test_action_space_std_exposes_the_degenerate_case():
    """The pre-tanh sigma is misleading wherever the mean saturates: it is the
    number people read, and at |mu|=12 it overstates exploration by 8 orders."""
    _, head = _make(init_log_std=-1.6)
    log_std = torch.full((1, HORIZON, ACTION_DIM), -1.6)
    near_zero = head.action_space_std(torch.zeros(1, HORIZON, ACTION_DIM), log_std)
    saturated = head.action_space_std(
        torch.full((1, HORIZON, ACTION_DIM), 12.0), log_std
    )
    assert near_zero.min() > 0.19                     # ~ the pre-tanh sigma
    assert saturated.max() < 1e-3                     # clamp still leaves it tiny
    assert saturated.max() < near_zero.min() / 100


def test_ratio_sensitivity_is_governed_by_sigma_not_by_the_mean():
    """The reason the clamp alone does not fix approx_kl. A mean shift Δ moves
    the log-prob by Δ²/(2σ²) − εΔ/σ, which contains no mu term."""
    torch.manual_seed(0)
    delta = 0.8
    shifts = {}
    for log_std in (-1.6, 0.0):
        for mu_val in (0.0, 4.0):
            mu = torch.full((1, HORIZON, ACTION_DIM), mu_val)
            ls = torch.full_like(mu, log_std)
            pre = mu + ls.exp() * torch.randn_like(mu)
            d = (tanh_normal_log_prob(pre, mu, ls)
                 - tanh_normal_log_prob(pre, mu + delta, ls)).abs().mean()
            shifts[(log_std, mu_val)] = float(d)
    # same sigma, different mu -> same sensitivity
    assert abs(shifts[(-1.6, 0.0)] - shifts[(-1.6, 4.0)]) < 0.2 * shifts[(-1.6, 0.0)]
    # bigger sigma -> far less sensitive
    assert shifts[(0.0, 0.0)] < shifts[(-1.6, 0.0)] / 10


def test_policy_parameters_excludes_the_pretrained_trunk():
    """RL that moves the SFT modules at a from-scratch learning rate is how the
    flow-matching line destroyed its action head (docs/12 §4)."""
    det, head = _make()
    new = {id(p) for p in head.policy_parameters()}
    trunk = {id(p) for p in det.parameters()}
    assert new and not (new & trunk)
    assert id(head.log_std) in new


def test_state_dependent_std_starts_at_the_requested_value():
    _, head = _make(state_dependent_std=True, init_log_std=-1.6)
    vl, st = _inputs()
    _, log_std, _ = head(vl, st)
    assert torch.allclose(log_std, torch.full_like(log_std, -1.6), atol=1e-6)


def test_rejects_a_head_that_is_not_a_turbovla_head():
    with pytest.raises(AttributeError, match="state_projection"):
        TurboVLAStochasticHead(torch.nn.Linear(2, 2), HIDDEN, ACTION_DIM, HORIZON)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
