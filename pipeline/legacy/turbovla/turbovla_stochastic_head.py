#!/usr/bin/env python3
"""Turn TurboVLA's deterministic action head into a policy with a log-prob.

Why this exists: TurboVLA regresses actions with an L1 objective and returns one
point per query -- no distribution, so no `log pi(a|s)`, so no policy gradient.
This is the single hard blocker between the SFT checkpoint and online RL. RLinf
solves the same problem for OpenVLA-OFT (also an L1 regression head) by bolting
on a stochastic head plus a value head; this is the TurboVLA equivalent.

The wrap is chosen so that the SFT weights stay exactly on the policy's mean.
`TurboVLAActionHead` ends in

    action = tanh(action_projection(hidden))

so the pre-squash quantity is already the natural mean of a **squashed
(tanh) Gaussian**: sample `u ~ N(mu_pre, sigma)`, act with `tanh(u)`. Setting
sigma -> 0 recovers the SFT head *exactly*, not approximately -- which is the
property that lets the 94.0% in-domain checkpoint be the RL starting point
rather than something merely close to it. `test_turbovla_stochastic_head.py`
asserts that identity bitwise.

Two things that are easy to get wrong and are handled explicitly:

* **The tanh Jacobian term.** `log(1 - tanh(u)^2)` loses all precision once |u|
  grows -- and a trained policy lives in saturation, which is exactly where the
  naive form breaks. The stable identity `2*(log2 - u - softplus(-2u))` is used
  instead.
* **Recovering `u` from a stored action.** `atanh` diverges at +/-1, so
  reconstructing the pre-squash sample from a stored action is lossy precisely
  where the policy spends its time. `evaluate_actions` therefore *requires*
  `pre_tanh` by default: the rollout buffer must carry it. Passing an action
  instead is possible but must be asked for.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
from torch import nn

LOG2 = math.log(2.0)


def tanh_normal_log_prob(pre_tanh: torch.Tensor, mean: torch.Tensor,
                         log_std: torch.Tensor) -> torch.Tensor:
    """log N(u; mean, exp(log_std)) minus the tanh Jacobian, elementwise.

    Uses `log(1 - tanh(u)^2) = 2*(log 2 - u - softplus(-2u))`, which stays exact
    in saturation where the direct form underflows to -inf.
    """
    std = log_std.exp()
    normal = -0.5 * (((pre_tanh - mean) / std) ** 2) - log_std - 0.5 * math.log(2 * math.pi)
    jacobian = 2.0 * (LOG2 - pre_tanh - nn.functional.softplus(-2.0 * pre_tanh))
    return normal - jacobian


def trunk_forward(det_head, vision_language_tokens: torch.Tensor,
                  state: torch.Tensor):
    """Reproduce `TurboVLAActionHead.forward` but keep the hidden state.

    Deliberately mirrors the wrapped module step for step instead of calling it:
    the value head, a state-dependent sigma and the residual actor all need
    `hidden`, which the original discards.
    `test_deterministic_matches_sft_head_bitwise` guards the copy against
    drifting from the original.

    Returns `(mean, hidden)` where `mean` is the PRE-TANH action -- the SFT
    action is `tanh(mean)`. That makes `mean` exactly the `u_ref` the route's
    action contract wants, with no atanh round trip.

    Module-level so the residual-actor adapter shares this one implementation:
    a second hand-written copy is how two versions of the same forward pass end
    up quietly disagreeing.
    """
    state = state.to(device=vision_language_tokens.device,
                     dtype=vision_language_tokens.dtype)
    state_tokens = det_head.state_projection(state)
    memory = torch.cat([vision_language_tokens, state_tokens], dim=1)
    queries = det_head.decoder.action_queries.weight.unsqueeze(0).expand(
        memory.shape[0], -1, -1
    )
    hidden = det_head.decoder.decoder(tgt=queries, memory=memory)
    mean = det_head.decoder.action_projection(hidden)
    return mean, hidden


class TurboVLAStochasticHead(nn.Module):
    """Squashed-Gaussian policy + value head around a `TurboVLAActionHead`.

    The wrapped head's submodules are reused as-is (not copied), so loading an
    SFT checkpoint into the deterministic head is all that is needed to place
    those weights on the policy mean.

    Args:
        det_head: a `TurboVLAActionHead` (or anything exposing the same
            `state_projection` / `decoder.{action_queries, decoder,
            action_projection}` structure).
        hidden_dim: transformer width, needed for the value head and for a
            state-dependent std.
        init_log_std: initial log sigma, in PRE-SQUASH units.

            ❌ The old default -1.6 was justified as "~0.2 in action units,
            because tanh has slope ~1 near the mean". That reasoning only holds
            near mu = 0. Measured on real LIBERO frames this head's means reach
            |mu| ~ 12 (the gripper dimension wants a saturated +-1), where the
            tanh slope is 8e-9 -- so 0.2 pre-squash was 1.6e-9 in action units,
            and the PPO ratio was dominated by numerical differences between the
            rollout and update forward passes rather than by policy updates.

            Measured on the real RLinf trainer, at unchanged parameters
            (`actor/approx_kl` should be ~0):

                clamp off, sigma 0.20    approx_kl  25 ~ 32
                clamp 5.0, sigma 0.20    approx_kl  5.45
                clamp 5.0, sigma 0.37    approx_kl  0.86     <- this default
                clamp 5.0, sigma 0.50    approx_kl  2.27
                clamp 5.0, sigma 0.70    approx_kl  1.18
                clamp 5.0, sigma 1.00    approx_kl  0.10

            -1.0 is the smallest measured sigma that brings it to O(1).
            ⚠️ Each row is n=1 on different random rollouts, so the ordering
            among sigma >= 0.37 is inside the noise -- do not read a curve into
            it. And the cost side is unmeasured: a wider sigma should degrade
            rollout quality, but this smoke configuration has zero advantage so
            there was nothing to measure it with.
        state_dependent_std: if True, sigma is predicted per (timestep, dim)
            from the decoder hidden state; otherwise it is a free parameter
            shared across the batch. A free parameter is the usual choice for
            continuous-control PPO and is far harder to collapse early.
        value_head: build a scalar critic on the pooled decoder memory.
    """

    def __init__(
        self,
        det_head: nn.Module,
        hidden_dim: int,
        action_dim: int,
        horizon: int,
        init_log_std: float = -1.0,
        state_dependent_std: bool = False,
        value_head: bool = True,
        log_std_bounds: Tuple[float, float] = (-5.0, 2.0),
        mean_clamp: Optional[float] = 5.0,
    ) -> None:
        super().__init__()
        for attr in ("state_projection", "decoder"):
            if not hasattr(det_head, attr):
                raise AttributeError(
                    f"det_head is missing '{attr}'; expected a TurboVLAActionHead"
                )
        for attr in ("action_queries", "decoder", "action_projection"):
            if not hasattr(det_head.decoder, attr):
                raise AttributeError(
                    f"det_head.decoder is missing '{attr}'; expected an ACTDecoder"
                )
        self.det_head = det_head
        self.action_dim = int(action_dim)
        self.horizon = int(horizon)
        self.log_std_bounds = log_std_bounds
        self.state_dependent_std = bool(state_dependent_std)
        self.mean_clamp = mean_clamp

        if state_dependent_std:
            self.log_std_net = nn.Linear(hidden_dim, action_dim)
            nn.init.zeros_(self.log_std_net.weight)
            nn.init.constant_(self.log_std_net.bias, init_log_std)
            self.log_std = None
        else:
            self.log_std_net = None
            self.log_std = nn.Parameter(
                torch.full((horizon, action_dim), float(init_log_std))
            )

        self.value_head = (
            nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, 1),
            )
            if value_head else None
        )

    # ---- shared trunk -----------------------------------------------------

    def _trunk(self, vision_language_tokens: torch.Tensor, state: torch.Tensor):
        """See `trunk_forward`. Kept as a method so existing callers and the
        bitwise guard test are unchanged."""
        return trunk_forward(self.det_head, vision_language_tokens, state)

    def _dist_mean(self, mean: torch.Tensor) -> torch.Tensor:
        """The mean the DISTRIBUTION uses -- clamped; the greedy action is not.

        Measured on real LIBERO observations, this head's pre-tanh means reach
        |mu| ~ 12 (the gripper dimension wants a saturated +-1). There
        `1 - tanh^2 = 8e-9`, so a pre-tanh sigma of 0.2 is 1.6e-9 in action
        units: a density so peaked that it is meaningless as a policy.

        ⚠️ Clamping does NOT fix the PPO-ratio sensitivity. A mean shift of Δ
        moves the log-prob by `Δ²/(2σ²) - εΔ/σ`, which does not contain mu at
        all -- only sigma does. What the clamp fixes is the degenerate
        action-space density; what fixes ratio sensitivity is a larger sigma (or
        removing the rollout-vs-update mean difference at its source).

        Applied to the distribution only, so `deterministic=True` stays
        bit-identical to the SFT head -- that identity is the reason the 94.0%
        checkpoint is a valid starting point, and it is worth more than making
        the greedy action agree with the distribution's mode on saturated dims
        (they differ by |tanh(12) - tanh(5)| ~ 1e-4 there).
        """
        if self.mean_clamp is None:
            return mean
        return mean.clamp(-self.mean_clamp, self.mean_clamp)

    def action_space_std(self, mean: torch.Tensor,
                         log_std: torch.Tensor) -> torch.Tensor:
        """sigma translated through the tanh: `sigma_pre * (1 - tanh^2(mu))`.

        Diagnostic. This is the number that says whether the policy explores at
        all; the pre-tanh sigma on its own is misleading wherever mu saturates.
        """
        m = self._dist_mean(mean.float())
        return log_std.exp() * (1.0 - torch.tanh(m) ** 2)

    def _log_std(self, hidden: torch.Tensor) -> torch.Tensor:
        """Always float32. The trunk may run in bf16, but a log-prob is summed
        over horizon x action_dim (84 terms here) and bf16 has ~3 decimal digits
        -- accumulating there would quantise the PPO ratio into steps far larger
        than the policy updates it is supposed to measure."""
        lo, hi = self.log_std_bounds
        if self.state_dependent_std:
            raw = self.log_std_net(hidden.to(self.log_std_net.weight.dtype))
        else:
            raw = self.log_std.unsqueeze(0).expand(hidden.shape[0], -1, -1)
        return raw.float().clamp(lo, hi)

    def _value(self, hidden: torch.Tensor) -> Optional[torch.Tensor]:
        if self.value_head is None:
            return None
        # the critic keeps its own dtype (fp32 by default); feeding it bf16
        # trunk activations raises inside LayerNorm rather than silently casting
        dtype = next(self.value_head.parameters()).dtype
        return self.value_head(hidden.mean(dim=1).to(dtype)).squeeze(-1)

    def value(self, vision_language_tokens: torch.Tensor,
              state: torch.Tensor) -> torch.Tensor:
        if self.value_head is None:
            raise RuntimeError("this head was built with value_head=False")
        _, hidden = self._trunk(vision_language_tokens, state)
        return self._value(hidden)

    # ---- policy interface -------------------------------------------------

    def forward(self, vision_language_tokens: torch.Tensor, state: torch.Tensor):
        """(mean_pre_tanh, log_std, value) -- value is None if no critic."""
        mean, hidden = self._trunk(vision_language_tokens, state)
        return mean, self._log_std(hidden), self._value(hidden)

    @torch.no_grad()
    def act(self, vision_language_tokens: torch.Tensor, state: torch.Tensor,
            deterministic: bool = False, reduce: bool = True):
        """Sample an action chunk.

        Returns `(action, pre_tanh, log_prob, value)`. **Store `pre_tanh` in the
        rollout buffer** -- `evaluate_actions` needs it, and recovering it from
        `action` via atanh is lossy exactly in saturation.

        `reduce=True` sums over chunk and action dims, i.e. the whole chunk is one
        joint action -- the right default standalone, since one policy call emits
        the whole chunk.

        `reduce=False` returns the elementwise `[B, horizon, action_dim]`.
        **RLinf requires this**: all three of its `logprob_type` modes
        (`token_level` / `action_level` / `chunk_level`) reshape to
        `[bsz, num_action_chunks, action_dim]` and aggregate themselves, so
        handing over a pre-summed vector makes it reshape a size-B tensor into
        `[-1, action_dim]` and fail. **Aggregation is the framework's to own.**
        """
        mean, log_std, value = self.forward(vision_language_tokens, state)
        dist_mean = self._dist_mean(mean.float())
        if deterministic:
            # UNCLAMPED and computed in the TRUNK dtype, so this is bit-identical
            # to the SFT head; going through float32 would round differently and
            # clamping would move the saturated dims
            action = torch.tanh(mean)
            pre_tanh = dist_mean
        else:
            pre_tanh = dist_mean + log_std.exp() * torch.randn_like(dist_mean)
            action = torch.tanh(pre_tanh).to(mean.dtype)
        log_prob = tanh_normal_log_prob(pre_tanh, dist_mean, log_std)
        if reduce:
            log_prob = log_prob.sum(dim=(-2, -1))
        return action, pre_tanh, log_prob, value

    def evaluate_actions(
        self,
        vision_language_tokens: torch.Tensor,
        state: torch.Tensor,
        pre_tanh: Optional[torch.Tensor] = None,
        action: Optional[torch.Tensor] = None,
        allow_atanh: bool = False,
        atanh_clamp: float = 1 - 1e-6,
        reduce: bool = True,
    ):
        """Re-score stored actions under the current parameters (the PPO ratio).

        Returns `(log_prob, entropy, value)`, both summed over chunk and dims.

        `entropy` is a single-sample estimate `-log_prob` of the *stored* sample,
        not an analytic entropy: a tanh-squashed Gaussian has no closed form. It
        is therefore noisy, and an entropy bonus tuned on an analytic entropy
        will not transfer. The analytic entropy of the *base* Normal is available
        via `base_entropy` for diagnostics, but it ignores the squash and so
        overstates the true entropy near saturation.
        """
        if pre_tanh is None:
            if action is None:
                raise ValueError("pass pre_tanh (preferred) or action")
            if not allow_atanh:
                raise ValueError(
                    "recovering pre_tanh from action needs atanh, which is lossy "
                    "exactly where a trained policy lives (|a| -> 1). Store "
                    "pre_tanh in the rollout buffer, or pass allow_atanh=True "
                    "and accept the bias."
                )
            pre_tanh = torch.atanh(action.clamp(-atanh_clamp, atanh_clamp))

        mean, log_std, value = self.forward(vision_language_tokens, state)
        elementwise = tanh_normal_log_prob(
            pre_tanh.float(), self._dist_mean(mean.float()), log_std
        )
        if not reduce:
            return elementwise, (-elementwise), value
        log_prob = elementwise.sum(dim=(-2, -1))
        return log_prob, (-log_prob), value

    def base_entropy(self, log_std: torch.Tensor) -> torch.Tensor:
        """Analytic entropy of the pre-squash Normal, summed over chunk and dims.

        Diagnostic only -- it ignores the tanh Jacobian and therefore OVERSTATES
        the policy's entropy as actions saturate. Do not use it as the entropy
        bonus without saying so.
        """
        return (log_std + 0.5 * math.log(2 * math.pi * math.e)).sum(dim=(-2, -1))

    def policy_parameters(self):
        """Only the newly added tensors -- for a separate (usually larger) lr.

        The wrapped SFT modules are intentionally excluded: they arrive already
        trained, and RL that moves them at the same rate as a from-scratch head
        is how the flow-matching line destroyed its action head (`docs/12 §4`).
        """
        params = []
        if self.log_std is not None:
            params.append(self.log_std)
        if self.log_std_net is not None:
            params += list(self.log_std_net.parameters())
        if self.value_head is not None:
            params += list(self.value_head.parameters())
        return params
