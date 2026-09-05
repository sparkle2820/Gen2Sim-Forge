#!/usr/bin/env python3
"""Contract tests for the frozen-VLA + residual-actor baseline.

The load-bearing one is `test_zero_residual_reproduces_the_reference_action`:
a residual policy whose zero point is not the reference is perturbing every
action while looking perfectly healthy. Numerical-Jacobian and shape tests
cannot see it -- an internally consistent wrong convention passes both.
"""
from __future__ import annotations

import math
import os
import sys

import pytest
import torch
from torch import nn

# 走到名为 `pipeline` 的那一层再插入，不数 dirname 层数——这些文件在 2026-09-04
# 的拆分里从 pipeline/ 下一层挪到了两层，写死的两层 dirname 就落在了
# pipeline/legacy/ 上，_modpath 从此找不到。
_p = os.path.abspath(__file__)
while os.path.basename(_p) != "pipeline" and _p != "/":
    _p = os.path.dirname(_p)
sys.path.insert(0, _p)

from _modpath import setup as _modpath_setup; _modpath_setup()
from turbovla_residual_actor import (  # noqa: E402
    MAX_TRAINABLE_PRE_TANH,
    ResidualActorCritic,
    freeze_module,
    reference_to_pre_squash,
)

FEAT, B, ADIM, NMOT = 32, 5, 7, 6


@pytest.fixture()
def actor():
    torch.manual_seed(0)
    return ResidualActorCritic(feature_dim=FEAT, action_dim=ADIM, n_motion=NMOT)


def _ref(b=B):
    """Reference actions in the measured corpus range: motion |a| <= 0.9375,
    gripper exactly +/-1."""
    torch.manual_seed(1)
    motion = torch.empty(b, NMOT).uniform_(-0.9375, 0.9375)
    grip = torch.where(torch.rand(b, 1) > 0.5, 1.0, -1.0)
    return torch.cat([motion, grip], dim=-1)


# --- the action contract ---------------------------------------------------

def test_zero_residual_reproduces_the_reference_action(actor):
    """At init the output layer is zeroed, so Δu == 0 and the motion action must
    come back as the reference to floating point. If this drifts, every rollout
    starts off-distribution from the frozen policy and no amount of RL tuning
    will explain why."""
    a_ref = _ref()
    feats = torch.randn(B, FEAT)
    action, _pt, _, _ = actor.act(feats, a_ref, deterministic=True)
    err = (action[..., :NMOT] - a_ref[..., :NMOT]).abs().max()
    assert err < 1e-6, f"zero residual moved the action by {float(err):.3e}"


def test_gripper_is_emitted_discrete(actor):
    a_ref = _ref()
    action, _pt, _, _ = actor.act(torch.randn(B, FEAT), a_ref, deterministic=True)
    assert torch.isin(action[..., NMOT], torch.tensor([-1.0, 1.0])).all()


def test_gripper_never_goes_through_atanh(actor):
    """`atanh(1) = inf`. A contract that squashed the gripper too would produce
    inf/NaN here, or -- worse, if clamped -- a dimension with ~1e-6 gradient
    that trains to nothing while logging a clean loss."""
    a_ref = _ref()
    action, _pt, lp, value = actor.act(torch.randn(B, FEAT), a_ref)
    for name, t in (("action", action), ("log_prob", lp), ("value", value)):
        assert torch.isfinite(t).all(), f"{name} is not finite"


def test_saturated_motion_reference_is_refused_not_clamped(actor):
    """Clamping keeps the run alive with an inert dimension; that is the failure
    mode this module exists to avoid, so it must raise."""
    a_ref = _ref()
    a_ref[0, 0] = math.tanh(MAX_TRAINABLE_PRE_TANH) + 1e-4
    with pytest.raises(ValueError, match="flat region"):
        actor.act(torch.randn(B, FEAT), a_ref)


def test_pre_squash_round_trip_is_exact_on_the_measured_range():
    """0.9375 is the largest motion action in the libero_10 corpus."""
    a = torch.tensor([[0.9375, -0.9375, 0.3750, 0.0, 0.15, -0.249, 1.0]])
    u = reference_to_pre_squash(a, NMOT)
    assert u.shape[-1] == ADIM, "the gripper slot must be carried through"
    assert (torch.tanh(u[..., :NMOT]) - a[..., :NMOT]).abs().max() < 1e-6


# --- boundedness -----------------------------------------------------------

def test_residual_is_bounded_by_construction(actor):
    """Not a penalty -- a hard bound. Early in training the frozen reference is
    the only thing keeping rollouts on-distribution."""
    with torch.no_grad():
        for layer in actor.residual_net:
            if isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, std=5.0)
                nn.init.normal_(layer.bias, std=5.0)
    a_ref = _ref()
    u_ref = reference_to_pre_squash(a_ref, NMOT)
    delta, _ = actor._heads(torch.randn(B, FEAT) * 10, u_ref)
    assert delta.abs().max() <= actor.residual_scale + 1e-6


def test_motion_identity_mask_is_exact_in_pre_squash_space(actor):
    """A learned near-zero correction is not identity over a long rollout."""
    with torch.no_grad():
        actor.residual_net[-1].bias[:NMOT].fill_(2.0)
    u_ref = torch.randn(B, ADIM)
    features = torch.randn(B, FEAT)
    identity = torch.tensor([True, False, True, False, False])
    delta, _ = actor._heads(
        features, u_ref, motion_identity_mask=identity
    )
    assert torch.equal(delta[identity], torch.zeros_like(delta[identity]))
    assert delta[~identity].abs().sum() > 0
    action, _, _, _ = actor.act(
        features, u_ref=u_ref, deterministic=True,
        motion_identity_mask=identity,
    )
    assert torch.equal(
        action[identity, :NMOT], torch.tanh(u_ref[identity, :NMOT])
    )


def test_motion_identity_mask_refuses_a_per_slot_shape(actor):
    with pytest.raises(ValueError, match=r"must be \[batch\]"):
        actor._heads(
            torch.randn(B, FEAT),
            torch.randn(B, ADIM),
            motion_identity_mask=torch.zeros(B, 1, dtype=torch.bool),
        )


# --- freezing --------------------------------------------------------------

def test_freeze_module_reports_the_total_not_the_delta():
    """`0` must mean "this module has no parameters", nothing else.

    Counting only newly-flipped tensors makes an already-frozen model and a
    typo'd module path both report 0 -- opposite situations. That is not
    hypothetical: `TurboVLAPolicy` hands over a model that is already
    `requires_grad=False`, and the first version of this guard rejected it.
    """
    trunk = nn.Sequential(nn.Linear(4, 4), nn.Tanh(), nn.Linear(4, 4))
    assert freeze_module(trunk) == 4
    assert not any(p.requires_grad for p in trunk.parameters())
    assert not trunk.training
    assert freeze_module(trunk) == 4, "an already-frozen module must still count 4"


def test_freeze_module_returns_zero_only_when_there_is_nothing_to_freeze():
    assert freeze_module(nn.Sequential()) == 0


def test_freeze_module_freezes_an_already_frozen_model_without_complaint():
    trunk = nn.Linear(4, 4)
    for p in trunk.parameters():
        p.requires_grad_(False)
    assert freeze_module(trunk) == 2


def test_no_trunk_parameter_can_reach_the_optimizer(actor):
    trunk = nn.Linear(FEAT, FEAT)
    freeze_module(trunk)
    owned = {id(p) for p in actor.policy_parameters()}
    assert not any(id(p) in owned for p in trunk.parameters())
    assert all(p.requires_grad for p in actor.policy_parameters())


def test_optimizer_parameter_roles_are_explicit_disjoint_and_complete(actor):
    """A rename must not silently route critic weights through actor LR."""
    roles = actor.optimizer_parameter_roles()
    trainable = {name for name, p in actor.named_parameters() if p.requires_grad}
    actor_names = set(roles["actor"])
    critic_names = set(roles["critic"])
    assert actor_names and critic_names
    assert not actor_names & critic_names
    assert actor_names | critic_names == trainable
    assert all(name.startswith("value_head_") for name in critic_names)
    assert all(not name.startswith("value_head_") for name in actor_names)


def test_gradients_reach_residual_and_critics(actor):
    a_ref = _ref()
    _, _pt, lp, value = actor.act(torch.randn(B, FEAT), a_ref)
    (lp.sum() + value.sum()).backward()
    grads = {n: p.grad for n, p in actor.named_parameters()}
    assert grads["log_std"] is not None and grads["log_std"].abs().sum() > 0
    assert grads["residual_net.4.weight"].abs().sum() > 0, "residual head got no gradient"
    # `value_head_*`, not `critic_*`: the REGISTERED name has to contain
    # `value_head` or upstream's optimizer never puts these parameters in the
    # critic group and they silently take the actor lr. Indexing by that name
    # here means these two tests also guard the name from drifting back.
    assert grads["value_head_1.4.weight"].abs().sum() > 0
    assert grads["value_head_2.4.weight"].abs().sum() > 0, "second critic is dead weight"


def test_both_critics_are_trained_at_a_SINGLE_state():
    """The contract, which the batch version above does NOT test.

    With `value() = minimum(v1, v2)` the batch test still passes: across a
    random batch each head is the smaller one somewhere, so both accumulate
    SOME gradient. But at any given state only one head is trained, and there
    is no shared target making them agree -- a twin critic in name only.

    One state, both heads. This is what fails under `minimum`.
    """
    a = ResidualActorCritic(feature_dim=FEAT)
    feats = torch.randn(1, FEAT)
    a.value(feats).sum().backward()
    g = {n: p.grad for n, p in a.named_parameters()}
    for head in ("value_head_1.4.weight", "value_head_2.4.weight"):
        assert g[head] is not None and g[head].abs().sum() > 0, (
            f"{head} received no gradient at a single state -- not a twin critic"
        )


# --- critics ---------------------------------------------------------------

def test_twin_critics_are_independent(actor):
    feats = torch.randn(B, FEAT)
    v1, v2 = actor.values_both(feats)
    assert v2 is not None
    assert not torch.allclose(v1, v2), "the two critics are the same network"


def test_value_is_the_mean_not_the_minimum(actor):
    """`minimum` routes gradient to one head only. See the next test."""
    feats = torch.randn(B, FEAT)
    v1, v2 = actor.values_both(feats)
    assert torch.allclose(actor.value(feats), 0.5 * (v1 + v2))


def test_single_critic_mode_still_returns_a_value():
    a = ResidualActorCritic(feature_dim=FEAT, twin_critic=False)
    feats = torch.randn(B, FEAT)
    _, v2 = a.values_both(feats)
    assert v2 is None
    assert a.value(feats).shape == (B,)


# --- log-prob aggregation --------------------------------------------------

def test_reduce_false_keeps_one_entry_per_action_dim(actor):
    """RLinf's `logprob_type` owns aggregation. Summing here would make
    token_level and chunk_level report the same number."""
    _, _pt, lp, _ = actor.act(torch.randn(B, FEAT), _ref(), reduce=False)
    assert lp.shape == (B, ADIM)
    _, _pt, lp_sum, _ = actor.act(torch.randn(B, FEAT), _ref(), reduce=True)
    assert lp_sum.shape == (B,)


def test_evaluate_actions_matches_act_on_its_own_sample(actor):
    """Same weights, same stored pre_tanh -> the same log-prob. A mismatch here
    is a ratio that is wrong on step one, which reads as a KL problem."""
    a_ref, feats = _ref(), torch.randn(B, FEAT)
    u_ref = reference_to_pre_squash(a_ref, NMOT)
    delta, grip_logit = actor._heads(feats, u_ref)
    mean = u_ref[..., :NMOT] + delta
    torch.manual_seed(7)
    pre_tanh = mean + actor.log_std.exp() * torch.randn_like(mean)
    grip = torch.where(grip_logit >= 0, 1.0, -1.0)
    action = torch.cat([torch.tanh(pre_tanh), grip.unsqueeze(-1)], dim=-1)

    lp_direct = actor._log_prob(pre_tanh, mean, grip_logit, grip).sum(-1)
    lp_eval, _ = actor.evaluate_actions(feats, a_ref, action, pre_tanh)
    assert torch.allclose(lp_direct, lp_eval, atol=1e-6)


def test_gripper_log_prob_is_a_real_bernoulli(actor):
    """A logit of 0 means p = 0.5, so log p = -log 2 for either choice."""
    grip_logit = torch.zeros(B)
    for sign in (1.0, -1.0):
        lp = actor._log_prob(
            torch.zeros(B, NMOT), torch.zeros(B, NMOT), grip_logit,
            torch.full((B,), sign),
        )
        assert torch.allclose(lp[..., NMOT], torch.full((B,), -math.log(2.0)), atol=1e-6)


def test_gripper_log_prob_is_asymmetric_at_a_nonzero_logit(actor):
    """The zero-logit case above CANNOT catch a flipped sign: at p = 0.5 both
    choices give -log 2, so the two branches are indistinguishable there.

    Verified by mutation -- swapping `grip > 0` for `grip < 0` left every other
    test in this file green. Choosing a test point at which the bug is invisible
    is the same mistake as `CurbSource`'s all-straight-line fixtures.
    """
    logit = torch.full((B,), 2.0)
    lp_pos = actor._log_prob(torch.zeros(B, NMOT), torch.zeros(B, NMOT), logit,
                             torch.ones(B))[..., NMOT]
    lp_neg = actor._log_prob(torch.zeros(B, NMOT), torch.zeros(B, NMOT), logit,
                             -torch.ones(B))[..., NMOT]
    p = 1.0 / (1.0 + math.exp(-2.0))
    assert torch.allclose(lp_pos, torch.full((B,), math.log(p)), atol=1e-6)
    assert torch.allclose(lp_neg, torch.full((B,), math.log(1 - p)), atol=1e-6)
    assert float(lp_pos[0]) > float(lp_neg[0]), (
        "a positive logit must make +1 the more likely gripper command"
    )


def test_zero_residual_reproduces_the_reference_gripper(actor):
    """The gripper is a residual too. A zeroed output layer must reproduce the
    frozen policy's gripper decision, not a constant +1.

    The first version ignored the reference here: logit 0 -> `where(>= 0)` ->
    +1 on every step. The arm matched the validated path to 1e-3 while the
    gripper was inverted, and the run scored 0/16 -- a policy that never
    releases anything is indistinguishable from one that cannot do the task."""
    feats = torch.randn(B, FEAT)
    for ref_sign in (1.0, -1.0):
        u_ref = torch.cat([torch.zeros(B, NMOT),
                           torch.full((B, 1), ref_sign * 9.375)], dim=-1)
        action, _pt, _, _ = actor.act(feats, u_ref=u_ref, deterministic=True)
        assert (action[..., NMOT] == ref_sign).all(), (
            f"reference said {ref_sign}, policy emitted {action[0, NMOT]}"
        )


def test_gripper_residual_can_overcome_the_reference(actor):
    """Otherwise grasp timing -- the thing RL most wants to tune -- is frozen at
    the reference forever, and the run would look like it trains."""
    feats = torch.randn(B, FEAT)
    u_ref = torch.cat([torch.zeros(B, NMOT), torch.full((B, 1), -9.375)], dim=-1)
    with torch.no_grad():
        actor.residual_net[-1].bias[NMOT] = 5.0        # saturates tanh -> +scale
    action, _pt, _, _ = actor.act(feats, u_ref=u_ref, deterministic=True)
    assert (action[..., NMOT] == 1.0).all(), "residual cannot flip the gripper"


def test_gripper_scale_that_cannot_flip_is_refused():
    with pytest.raises(ValueError, match="could not be\n *flipped|could not be flipped"):
        ResidualActorCritic(feature_dim=FEAT, grip_base_clip=3.0,
                            grip_residual_scale=2.0)


# --- the pre-squash path (what TurboVLA actually provides) -----------------

def test_u_ref_path_matches_the_atanh_path(actor):
    """`TurboVLAActionHead` computes a pre-tanh `mean` and its action is
    `tanh(mean)`, so handing over `mean` must be identical to recovering it."""
    a_ref, feats = _ref(), torch.randn(B, FEAT)
    u = reference_to_pre_squash(a_ref, NMOT)
    act_a, _pt, lp_a, v_a = actor.act(feats, a_ref, deterministic=True)
    act_u, _pt, lp_u, v_u = actor.act(feats, u_ref=u, deterministic=True)
    assert torch.allclose(act_a[..., :NMOT], act_u[..., :NMOT], atol=1e-6)
    assert torch.allclose(lp_a, lp_u, atol=1e-6)
    assert torch.allclose(v_a, v_u)


def test_u_ref_accepts_a_reference_the_atanh_path_refuses(actor):
    """The reason the direct path exists. A frozen head is free to emit a
    pre-squash value of 8; recovering it from `tanh(8) = 0.99999977` is where
    precision is lost and where `reference_to_pre_squash` refuses outright."""
    u = torch.zeros(B, NMOT)
    u[:, 0] = 8.0
    a_ref = torch.cat([torch.tanh(u), torch.ones(B, 1)], dim=-1)
    with pytest.raises(ValueError, match="flat region"):
        actor.act(torch.randn(B, FEAT), a_ref)
    action, _pt, lp, _ = actor.act(torch.randn(B, FEAT), u_ref=u, deterministic=True)
    assert torch.isfinite(lp).all()
    assert abs(float(action[0, 0]) - math.tanh(8.0)) < 1e-6


def test_exactly_one_reference_form_is_required(actor):
    feats, a_ref = torch.randn(B, FEAT), _ref()
    with pytest.raises(ValueError, match="exactly one"):
        actor.act(feats)
    with pytest.raises(ValueError, match="exactly one"):
        actor.act(feats, a_ref, u_ref=reference_to_pre_squash(a_ref, NMOT))


def test_act_returns_the_pre_squash_draw(actor):
    """The update pass must re-score the SAME draw. Recovering it with
    `atanh(action)` is lossy exactly where a trained policy lives -- the first
    version of the RLinf adapter did that, and only for the deterministic
    branch, which is the branch that does not need it.

    ⚠️ The draw has to be SATURATED for this to have teeth. At |u| ~ 1 the
    atanh round trip is accurate to well under 1e-6 and a version that recovers
    `pre_tanh` from the action passes -- verified by mutation. The error is
    amplified by `1/(1 - tanh(u)^2)`, so it only shows up out where the policy
    actually ends up once it is confident.
    """
    feats = torch.randn(B, FEAT)
    u_ref = torch.full((B, NMOT), 5.0)
    a_ref = None
    torch.manual_seed(3)
    action, pre_tanh, lp, _ = actor.act(feats, u_ref=u_ref, reduce=False)
    assert pre_tanh.shape == (B, NMOT), pre_tanh.shape
    assert torch.allclose(torch.tanh(pre_tanh), action[..., :NMOT], atol=1e-6)
    lp_again, _ = actor.evaluate_actions(feats, None, action, pre_tanh,
                                         reduce=False, u_ref=u_ref)
    assert torch.allclose(lp, lp_again, atol=1e-6), (
        "re-scoring the stored draw must reproduce the rollout log-prob exactly; "
        "a mismatch here is a PPO ratio that is already wrong on step one"
    )


def test_runs_with_a_bf16_trunk_and_returns_fp32_distribution_maths():
    """FSDP casts the residual net to the trunk's dtype. Feeding fp32 features
    into a bf16 net raises `mat1 and mat2 must have the same dtype`; leaving the
    outputs in bf16 instead puts the PPO ratio -- a difference of two nearly
    equal log-probs -- into bf16. Both are silent until they are not."""
    a = ResidualActorCritic(feature_dim=FEAT).to(torch.bfloat16)
    feats = torch.randn(B, FEAT, dtype=torch.bfloat16)
    u_ref = torch.randn(B, NMOT, dtype=torch.bfloat16) * 0.5
    action, pre_tanh, lp, value = a.act(feats, u_ref=u_ref, reduce=False)
    assert lp.dtype == torch.float32, lp.dtype
    assert value.dtype == torch.float32, value.dtype
    assert pre_tanh.dtype == torch.float32, pre_tanh.dtype
    assert torch.isfinite(lp).all()


def test_value_features_are_separable_from_actor_features():
    """The critic scores a state; the actor scores each action-query slot.
    Sharing the per-slot feature gives one value per chunk position, and RLinf
    fails on it inside advantage preprocessing with a reshape error that names
    neither the critic nor the horizon."""
    a = ResidualActorCritic(feature_dim=FEAT)
    horizon = 4
    feats = torch.randn(B, horizon, FEAT)
    u_ref = torch.randn(B, horizon, NMOT) * 0.5
    _, _, lp, value = a.act(feats, u_ref=u_ref, reduce=False,
                            value_features=feats.mean(dim=-2))
    assert lp.shape == (B, horizon, ADIM), lp.shape
    assert value.shape == (B,), f"one value per state, got {tuple(value.shape)}"


# --- unsquashed mode (unbounded reference actions) -------------------------

def test_unsquashed_zero_residual_reproduces_an_out_of_range_reference():
    """TurboVLA's action head applies no tanh and `sanitize_pred_chunk` only
    strips NaN/inf, so its action reaches |a| = 3.78 in practice. Squashing that
    is not a re-parameterisation, it is a different action: tanh(3.78) = 0.999.
    Measured cost of squashing it: 0/16 at 300 steps while the validated batch
    policy scored 15/16 on the same env."""
    a = ResidualActorCritic(feature_dim=FEAT, squash=False)
    a_ref = torch.cat([torch.full((B, NMOT), 3.78), torch.ones(B, 1)], dim=-1)
    action, _, _, _ = a.act(torch.randn(B, FEAT), a_ref, deterministic=True)
    err = (action[..., :NMOT] - a_ref[..., :NMOT]).abs().max()
    assert err < 1e-5, f"out-of-range reference was moved by {float(err):.3e}"


def test_unsquashed_log_prob_has_no_tanh_jacobian():
    """With no tanh there is no Jacobian. Including one anyway biases every
    ratio by a term that does not cancel, because `mean` moves between rollout
    and update."""
    a = ResidualActorCritic(feature_dim=FEAT, squash=False)
    mean = torch.zeros(B, NMOT)
    lp = a._log_prob(mean, mean, torch.zeros(B), torch.ones(B))[..., :NMOT]
    want = -a.log_std - 0.5 * math.log(2 * math.pi)
    assert torch.allclose(lp, want.expand_as(lp), atol=1e-6)


def test_unsquashed_residual_is_still_bounded():
    a = ResidualActorCritic(feature_dim=FEAT, squash=False)
    with torch.no_grad():
        for layer in a.residual_net:
            if isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, std=5.0)
                nn.init.normal_(layer.bias, std=5.0)
    delta, _ = a._heads(torch.randn(B, FEAT) * 10, torch.randn(B, NMOT) * 4)
    assert delta.abs().max() <= a.residual_scale + 1e-6


def test_critics_register_under_a_value_head_name():
    """Critic submodules must REGISTER under a name containing `value_head`.

    Upstream `FSDPModelManager.build_optimizer` splits the critic parameter
    group by asking whether the PARAMETER NAME contains `value_head`. Registered
    as `critic_1/critic_2`, not one parameter matches, so the critic group is
    empty, every critic parameter falls into the actor group and takes
    `optim.lr` (1e-6) instead of `optim.value_lr` (1e-4).

    Measured before this fix: 1 parameter group, lr=[1e-06], and `critic/lr`
    appearing 0 times in 40 steps of training logs -- the key is only emitted
    when there is more than one group, so the evidence was in the log all along.

    The attribute name stays `.critic_1/.critic_2` so `values_both()` is
    untouched; only the registration key moves.
    """
    import torch
    from turbovla_residual_actor import ResidualActorCritic

    ac = ResidualActorCritic(feature_dim=32, action_dim=7, twin_critic=True)

    names = [n for n, _ in ac.named_parameters()]
    critic_named = [n for n in names if "value_head" in n]
    assert critic_named, (
        "no parameter name contains 'value_head', so upstream builds an empty "
        "critic group and value_lr is silently never applied")

    # every critic parameter must be reachable under the matching name
    n_head = sum(p.numel() for n, p in ac.named_parameters() if "value_head" in n)
    n_c1 = sum(p.numel() for p in ac.critic_1.parameters())
    n_c2 = sum(p.numel() for p in ac.critic_2.parameters())
    assert n_head == n_c1 + n_c2, (
        f"value_head-named params ({n_head}) != critic params ({n_c1 + n_c2}); "
        "part of the critic would still take the actor lr")

    # the attribute API must be unchanged -- values_both() depends on it
    assert ac.critic_1 is not None and ac.critic_2 is not None
    v1, v2 = ac.values_both(torch.zeros(2, 4, 32))
    assert v1.shape == (2, 4) and v2.shape == (2, 4)
    assert torch.isfinite(v1).all() and torch.isfinite(v2).all()

    # and nothing should still be registered under the old key
    assert "critic_1" not in ac._modules, (
        "critic_1 is still a registered submodule; its params would be named "
        "critic_1.* and land in the actor group again")
