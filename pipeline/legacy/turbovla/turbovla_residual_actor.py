#!/usr/bin/env python3
"""Frozen VLA + compact residual actor + twin critic -- the route's step one.

`tasks.pdf` §4 sequences the RL work:

    模型解锁: 先冻结大 VLA, 训练 compact residual actor + twin critic;
              LoRA、token-RL、蒸馏和更深解锁放在基线通过之后。
    动作合同: a_ref -> u_ref = atanh(clamp(a_ref)); 在 pre-squash 空间学习
              有界 residual, 再由 tanh 输出动作。

`TurboVLAStochasticHead` is NOT this: it puts a Gaussian directly on the trunk
output and trains the whole model. That is the "更深解锁" step, which the route
places after a passing baseline. Both are kept -- this module is the baseline.

## The gripper cannot use the same contract, measured not assumed

Over 101,469 frames of the libero_10 corpus:

    dims 0-5 (motion)   |a| max 0.9375 / 0.3750, saturated 0.00%
    dim 6   (gripper)   |a| == 1.0 exactly, saturated 100.00%

So `atanh(a_ref)` is well conditioned on the motion dims and needs no clamp,
while on the gripper it is `atanh(1) = inf`. Clamping to 1-1e-6 gives u = 7.25,
where `d tanh/du ~ 1e-6`: a residual there receives no gradient. Applying the
route's contract uniformly would produce a policy whose gripper silently never
learns -- it would train, log clean losses, and never change its grasp timing.

The gripper is a binary command, so it gets a Bernoulli head. RLinf does the
same thing at the other end of the pipe: `prepare_actions_for_libero` maps its
last dim through `np.sign(...)`.

⚠️ That mapping is applied only for OPENVLA / OPENVLA_OFT / GR00T model types.
`turbovla` is not in the list, so nothing rescales our gripper -- one more
reason to emit it already discrete rather than as a squashed Gaussian.

## Zero residual is an exact identity here

With the residual disabled the motion action is `tanh(atanh(a_ref)) == a_ref` to
floating point, because no clamp is applied on those dims. That is asserted in
`test_zero_residual_reproduces_the_reference_action` -- a contract test, not a
gradient check. The curb-factor bug (`CLAUDE.md` §2b) passed both a numerical
Jacobian test and its source's unit tests while having a flipped sign, because
neither test fed it data whose correct answer was exactly zero.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
from torch import nn

# Above this the pre-squash value is in tanh's flat region and a residual there
# cannot be trained. Used to REFUSE such a reference action, not to clip it.
MAX_TRAINABLE_PRE_TANH = 4.0


# One implementation, imported rather than copied. The same diff extracted
# `trunk_forward` for exactly this reason ("a second hand-written copy is how
# two versions of the same forward pass end up quietly disagreeing") and then
# copied this one verbatim anyway.
from turbovla_stochastic_head import tanh_normal_log_prob  # noqa: E402


def reference_to_pre_squash(a_ref: torch.Tensor,
                            n_motion: int = 6,
                            strict: bool = True) -> torch.Tensor:
    """`u_ref = atanh(a_ref)` on the motion dims only.

    Raises rather than clamps when a motion action is close enough to +/-1 that
    the residual would be untrainable there. Clamping would keep the run alive
    and make those dimensions quietly inert, which is the failure this module
    exists to avoid. The measured corpus never triggers it (max |a| = 0.9375).
    """
    motion = a_ref[..., :n_motion]
    worst = motion.abs().max()
    limit = math.tanh(MAX_TRAINABLE_PRE_TANH)
    if strict and float(worst) >= limit:
        raise ValueError(
            f"motion reference action reaches |a| = {float(worst):.6f} >= "
            f"tanh({MAX_TRAINABLE_PRE_TANH}) = {limit:.6f}; atanh puts it in "
            f"tanh's flat region where a residual gets ~no gradient. Refusing "
            f"rather than clamping: a clamped dimension trains to nothing while "
            f"logging a clean loss."
        )
    out = torch.atanh(motion.float().clamp(-limit, limit))
    if a_ref.shape[-1] > n_motion:
        # Gripper passed through un-squashed: it is a Bernoulli base logit, and
        # `atanh(+/-1)` is infinite anyway.
        out = torch.cat([out, a_ref[..., n_motion:].float()], dim=-1)
    return out


class ResidualActorCritic(nn.Module):
    """Bounded residual on a frozen policy's action, plus twin critics.

    Args:
        feature_dim: width of the frozen trunk's pooled feature.
        action_dim / n_motion: 7 and 6 for LIBERO (6 pose deltas + gripper).
        residual_scale: `|Δu| <= residual_scale`. Bounded by construction via
            `scale * tanh(raw)`, which is what "有界 residual" asks for; a soft
            penalty would let it drift out of the reference's neighbourhood
            early in training, which is when the frozen policy is the only thing
            keeping the rollouts on-distribution.
        twin_critic: two independently initialised critics. `value()` returns
            their MEAN -- an ensemble. See `value()` for why not the minimum.

    ⚠️ The critic scores a STATE, the actor scores each action-query slot. They
    therefore take different features: `act(..., value_features=...)` lets the
    caller hand the critic a pooled representation. Sharing the per-slot feature
    gives one value per chunk position, and RLinf then fails with
    `shape '[T, B]' is invalid for input of size T*B*horizon` -- deep inside
    advantage preprocessing, far from the cause.
    """

    def __init__(self, feature_dim: int, action_dim: int = 7, n_motion: int = 6,
                 residual_scale: float = 0.3, init_log_std: float = -1.0,
                 hidden: int = 256, twin_critic: bool = True,
                 grip_base_clip: float = 3.0, grip_residual_scale: float = 6.0,
                 squash: bool = True) -> None:
        super().__init__()
        # `squash=False` for reference policies whose action is genuinely
        # unbounded. TurboVLA is NOT one: `ACTDecoder.forward` ends with
        # `torch.tanh(self.action_projection(hidden))`, so its action is in
        # (-1, 1) and `squash=True` is correct.
        #
        # ⚠️ I briefly concluded the opposite by reading only
        # `TurboVLAActionHead.forward` (`return self.decoder(cat(...))`), which
        # shows no tanh -- it is one level down. The mode is kept because a
        # different frozen policy may well be unbounded, but do not reach for it
        # without checking the decoder.
        self.squash = bool(squash)
        if not 0 < n_motion < action_dim:
            raise ValueError(f"n_motion={n_motion} must be in (0, {action_dim})")
        self.action_dim = action_dim
        self.n_motion = n_motion
        self.residual_scale = float(residual_scale)
        # The gripper needs its own numbers. Its reference logit is the frozen
        # policy's pre-tanh value, which for TurboVLA reaches +/-9.375; a +/-0.3
        # residual could never flip it, so grasp timing -- the thing RL most
        # wants to tune -- would be frozen at the reference forever.
        #
        # So: clip the base to +/-3 (sigmoid(3)=0.95, the reference decision is
        # preserved at 95% confidence) and give the residual enough range to
        # overcome it. The logit is `base + scale*tanh(raw)` with base in
        # [-clip, +clip], so it spans [base-scale, base+scale]: both signs are
        # reachable from ANY base iff `scale > clip`.
        self.grip_base_clip = float(grip_base_clip)
        self.grip_residual_scale = float(grip_residual_scale)
        if grip_residual_scale <= grip_base_clip:
            raise ValueError(
                f"grip_residual_scale={grip_residual_scale} <= grip_base_clip="
                f"{grip_base_clip}: at a saturated base the gripper could not be "
                f"flipped away from the reference, and RL would silently never "
                f"learn grasp timing"
            )

        # Sees u_ref as well as the features: the useful correction depends on
        # where the reference already is, and a net that cannot see it has to
        # rediscover that from the features every step.
        in_dim = feature_dim + n_motion
        self.residual_net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, n_motion + 1),      # motion residual + gripper logit
        )
        # Start AT the reference: zeroed output layer means Δu = 0 and gripper
        # logit = 0 on step one, so the first rollouts are the frozen policy's
        # (up to gripper coin-flips) instead of a random walk around it.
        nn.init.zeros_(self.residual_net[-1].weight)
        nn.init.zeros_(self.residual_net[-1].bias)

        self.log_std = nn.Parameter(torch.full((n_motion,), float(init_log_std)))

        def _critic():
            return nn.Sequential(
                nn.Linear(feature_dim, hidden), nn.Tanh(),
                nn.Linear(hidden, hidden), nn.Tanh(),
                nn.Linear(hidden, 1),
            )

        # REGISTERED name must contain `value_head`; the ATTRIBUTE name stays
        # `.critic_*`.
        #
        # Upstream `FSDPModelManager.build_optimizer` decides which parameters
        # go into the critic group -- and therefore take `optim.value_lr` --
        # by asking whether the PARAMETER NAME contains `value_head`.
        # Registered as `critic_1/critic_2`, not one parameter matched: the
        # critic group came out empty, every critic parameter fell into the
        # actor group and took `optim.lr`.
        #
        # Measured: the optimizer had exactly 1 parameter group with
        # lr=[1e-06], and `critic/lr` appears 0 times in 40 training steps
        # because that key is only emitted when there is more than one group.
        # The evidence was in the log the whole time, as an ABSENCE -- which is
        # the third time in this investigation that a silent instrument read as
        # a clean result.
        #
        # Only the `_modules` key moves. `object.__setattr__` keeps
        # `.critic_1/.critic_2` working, so `values_both()` and every other
        # call site are untouched.
        _c1 = _critic()
        _c2 = _critic() if twin_critic else None
        self.value_head_1 = _c1
        object.__setattr__(self, "critic_1", _c1)
        if _c2 is not None:
            self.value_head_2 = _c2
        object.__setattr__(self, "critic_2", _c2)

    # -- pieces ------------------------------------------------------------

    def _net_dtype(self) -> torch.dtype:
        return self.residual_net[0].weight.dtype

    def _heads(self, features: torch.Tensor, u_ref: torch.Tensor,
               motion_identity_mask: Optional[torch.Tensor] = None):
        """`u_ref` may carry the gripper's reference pre-tanh in its last slot."""
        """Run the net in ITS dtype, return float32.

        FSDP requires a uniform parameter dtype, so it casts these tensors to
        the trunk's (bf16). Feeding fp32 features in gives
        `mat1 and mat2 must have the same dtype`; leaving the outputs in bf16
        instead pushes the log-prob and the tanh Jacobian into bf16, where the
        PPO ratio is a difference of two nearly-equal numbers. The split is
        deliberate: compute in the trunk's dtype, do distribution maths in fp32.
        """
        d = self._net_dtype()
        motion_ref = u_ref[..., :self.n_motion]
        raw = self.residual_net(
            torch.cat([features.to(d), motion_ref.to(d)], dim=-1)).float()
        delta = self.residual_scale * torch.tanh(raw[..., :self.n_motion])
        if motion_identity_mask is not None:
            # The gate owns whole environments, while `delta` is normally
            # [batch, horizon, motion].  A learned near-zero correction is not
            # an identity after hundreds of closed-loop steps, so selected rows
            # are zeroed exactly in pre-squash space.
            identity = torch.as_tensor(
                motion_identity_mask, device=delta.device, dtype=torch.bool
            )
            if identity.ndim != 1 or identity.shape[0] != delta.shape[0]:
                raise ValueError(
                    "motion_identity_mask must be [batch], got "
                    f"{tuple(identity.shape)} for delta {tuple(delta.shape)}"
                )
            while identity.ndim < delta.ndim:
                identity = identity.unsqueeze(-1)
            delta = delta.masked_fill(identity, 0.0)
        # ★ The gripper is a residual too. Its base is the REFERENCE's pre-tanh
        # value, so a zeroed output layer reproduces the frozen policy's gripper
        # decision instead of a constant +1.
        #
        # The first version used the raw head output alone: zero-initialised ->
        # logit 0 -> `where(logit >= 0, +1, -1)` -> +1 on every step, discarding
        # the reference entirely. The arm matched the validated path to 1e-3
        # while the gripper was inverted, and the run scored 0/16 -- a policy
        # that never releases anything looks exactly like a policy that cannot
        # do the task.
        grip_base = (
            u_ref[..., self.n_motion].clamp(-self.grip_base_clip, self.grip_base_clip)
            if u_ref.shape[-1] > self.n_motion
            else torch.zeros_like(raw[..., self.n_motion])
        )
        grip_logit = grip_base + self.grip_residual_scale * torch.tanh(
            raw[..., self.n_motion])
        return delta, grip_logit

    def value(self, features: torch.Tensor) -> torch.Tensor:
        """Mean of the twin critics -- an ENSEMBLE, not TD3-style pessimism.

        ⚠️ This returned `torch.minimum(v1, v2)` first, and that was a twin
        critic in name only: `minimum` routes gradient to whichever head is
        currently smaller, so at any given state the other head is never
        trained, and there is no shared-target value loss making them agree.
        `test_gradients_reach_residual_and_critics` still passed, because
        across a random batch each head is the minimum somewhere -- it tested
        that gradient arrives, not that both heads are trained on the same
        target. Implementation tested, contract not.

        TD3-style pessimism (train both on one target, use `min` only for the
        bootstrap) is not reachable through RLinf's interface: it takes ONE
        `values` tensor and owns the value loss, so we cannot add a second
        head's term. The mean is what a twin can honestly be here -- both heads
        receive gradient every step and the average damps single-head error.

        `values_both()` stays public so a caller with its own loss can do the
        pessimistic thing without editing this class.
        """
        v1, v2 = self.values_both(features)
        return v1 if v2 is None else 0.5 * (v1 + v2)

    def values_both(self, features: torch.Tensor):
        f = features.to(self._net_dtype())
        v1 = self.critic_1(f).squeeze(-1).float()
        v2 = self.critic_2(f).squeeze(-1).float() if self.critic_2 is not None else None
        return v1, v2

    # -- policy ------------------------------------------------------------

    def _u_ref(self, a_ref: Optional[torch.Tensor],
               u_ref: Optional[torch.Tensor]) -> torch.Tensor:
        """Prefer the reference's own pre-squash value over recovering it.

        ★ TurboVLA exposes it: `TurboVLAActionHead` computes a pre-tanh `mean`
        and the SFT action is `tanh(mean)`, so `u_ref == mean` EXACTLY and the
        atanh round trip is not needed at all. The route writes
        `u_ref = atanh(clamp(a_ref))` for the black-box case, where the only
        thing a frozen policy hands over is the action.

        Passing `mean` directly removes the saturation question from the motion
        dims entirely -- there is nothing to clamp and nothing to lose.
        """
        if (u_ref is None) == (a_ref is None):
            raise ValueError("pass exactly one of a_ref / u_ref")
        if u_ref is not None:
            return u_ref.float()          # full width: gripper base logit too
        if not self.squash:
            return a_ref.float()
        return reference_to_pre_squash(a_ref, self.n_motion)

    def act(self, features: torch.Tensor, a_ref: Optional[torch.Tensor] = None,
            deterministic: bool = False, reduce: bool = True,
            u_ref: Optional[torch.Tensor] = None,
            value_features: Optional[torch.Tensor] = None,
            motion_identity_mask: Optional[torch.Tensor] = None):
        """Returns `(action, pre_tanh, log_prob, value)`.

        `pre_tanh` is returned rather than left to be recovered: `atanh(action)`
        is lossy exactly where a trained policy lives, and the caller storing it
        in the rollout buffer is the only way the update pass can re-score the
        same draw.

        `reduce=False` keeps the per-dimension log-prob: RLinf's `logprob_type`
        decides how to aggregate, and summing here would make `token_level` and
        `chunk_level` produce the same number while claiming otherwise.
        """
        # Validate BEFORE touching either tensor: reading `.dtype` first turns
        # "you passed neither" into an AttributeError from inside the method,
        # which says nothing about the contract that was broken.
        if not self.squash and a_ref is not None and u_ref is None:
            u_ref, a_ref = a_ref, None      # unsquashed: the action IS the mean
        u_ref = self._u_ref(a_ref, u_ref)
        dtype = u_ref.dtype
        motion_ref = u_ref[..., :self.n_motion]
        delta, grip_logit = self._heads(
            features, u_ref, motion_identity_mask=motion_identity_mask
        )
        mean = motion_ref + delta

        if deterministic:
            pre_tanh = mean
            grip = torch.where(grip_logit >= 0, 1.0, -1.0).to(dtype)
        else:
            pre_tanh = mean + self.log_std.exp() * torch.randn_like(mean)
            probs = torch.sigmoid(grip_logit)
            grip = torch.where(torch.rand_like(probs) < probs, 1.0, -1.0).to(dtype)

        motion = torch.tanh(pre_tanh) if self.squash else pre_tanh
        action = torch.cat([motion.to(dtype), grip.unsqueeze(-1)], dim=-1)
        lp = self._log_prob(pre_tanh, mean, grip_logit, grip)
        v = self.value(features if value_features is None else value_features)
        return action, pre_tanh, (lp.sum(-1) if reduce else lp), v

    def evaluate_actions(self, features: torch.Tensor,
                         a_ref: Optional[torch.Tensor], action: torch.Tensor,
                         pre_tanh: torch.Tensor, reduce: bool = True,
                         u_ref: Optional[torch.Tensor] = None,
                         value_features: Optional[torch.Tensor] = None,
                         motion_identity_mask: Optional[torch.Tensor] = None):
        """Re-score a stored action. `pre_tanh` must come from the rollout buffer.

        Recovering it with `atanh(action)` is lossy exactly where the policy
        saturates, which is where the ratio matters most -- the same trap the
        stochastic head documents.
        """
        u_ref = self._u_ref(a_ref, u_ref)
        delta, grip_logit = self._heads(
            features, u_ref, motion_identity_mask=motion_identity_mask
        )
        mean = u_ref[..., :self.n_motion] + delta
        grip = action[..., self.n_motion]
        lp = self._log_prob(pre_tanh, mean, grip_logit, grip)
        v = self.value(features if value_features is None else value_features)
        return (lp.sum(-1) if reduce else lp), v

    def _log_prob(self, pre_tanh, mean, grip_logit, grip):
        if self.squash:
            motion_lp = tanh_normal_log_prob(pre_tanh, mean, self.log_std)
        else:
            # Plain Gaussian: no tanh, so no Jacobian term. Including one anyway
            # would bias every ratio by a constant that does not cancel, because
            # `mean` moves between rollout and update.
            std = self.log_std.exp()
            motion_lp = (-0.5 * (((pre_tanh - mean) / std) ** 2) - self.log_std
                         - 0.5 * math.log(2 * math.pi))
        # Bernoulli over {-1, +1}: +1 has logit `grip_logit`.
        target = (grip > 0).to(grip_logit.dtype)
        grip_lp = -nn.functional.binary_cross_entropy_with_logits(
            grip_logit, target, reduction="none"
        )
        return torch.cat([motion_lp, grip_lp.unsqueeze(-1)], dim=-1)

    def policy_parameters(self):
        """Everything trainable. The frozen VLA is not owned by this module --
        `freeze_module` is applied to it by the caller, so there is no way for a
        trunk parameter to reach an optimizer through here."""
        return list(self.parameters())

    def optimizer_parameter_roles(self) -> dict[str, tuple[str, ...]]:
        """Return a complete, explicit actor/critic optimizer partition.

        RLinf used to infer the critic group from ``"value_head"`` appearing in
        a parameter name. A module rename therefore silently changed its
        learning rate. Ownership decides the role here; names only identify the
        parameters to the runtime installer.
        """
        critic_ids = {
            id(param)
            for head in (self.critic_1, self.critic_2)
            if head is not None
            for param in head.parameters()
        }
        actor_names, critic_names = [], []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            (critic_names if id(param) in critic_ids else actor_names).append(name)
        actor_set, critic_set = set(actor_names), set(critic_names)
        trainable = {
            name for name, param in self.named_parameters() if param.requires_grad
        }
        if actor_set & critic_set or actor_set | critic_set != trainable:
            raise RuntimeError(
                "optimizer parameter roles are not a disjoint complete partition"
            )
        if not actor_names or not critic_names:
            raise RuntimeError("both actor and critic optimizer roles must be non-empty")
        return {"actor": tuple(actor_names), "critic": tuple(critic_names)}


def freeze_module(module: nn.Module) -> int:
    """`requires_grad_(False)` + `eval()`. Returns the TOTAL number of frozen
    tensors, not the number this call changed.

    ⚠️ The distinction is the whole point and the first version got it wrong.
    Counting only what this call flipped makes "already frozen" and "the module
    path is wrong so there is nothing here" both report 0 -- and they are
    opposite situations. `TurboVLAPolicy` hands over a model whose parameters
    are already `requires_grad=False` (it is an evaluation policy), so the
    original guard rejected the correct case and would have passed a typo that
    resolved to an empty module.

    0 now means exactly one thing: this module has no parameters.
    """
    total = 0
    for p in module.parameters():
        p.requires_grad_(False)
        total += 1
    module.eval()
    return total
