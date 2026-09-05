#!/usr/bin/env python3
"""The RLinf adapter must honour the contract RLinf's trainer relies on.

What is and is not covered: RLinf is not installed on either box, so nothing
here proves training works. What it proves is that the adapter is internally
consistent and matches the shapes the OpenVLA-OFT adapter returns -- in
particular that the rollout pass and the update pass agree, which is what the
PPO ratio depends on.

The model is a real `TurboVLA`-shaped stub only in the parts the adapter does
not touch (the vision/text encoders); the action head and the seam
`encode_condition -> action_head` are the real classes, because that seam is the
thing under test.
"""
from __future__ import annotations

import os
import sys

from typing import Mapping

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
_ah = pytest.importorskip("turbovla.models.action_head")
_cfg = pytest.importorskip("turbovla.models.configuration")

from rlinf_turbovla_policy import TurboVLAForRLActionPrediction  # noqa: E402

HIDDEN, ACTION_DIM, HORIZON, STATE_DIM, TOKENS = 64, 7, 12, 8, 5


class _Model(nn.Module):
    """TurboVLA's seam with a real action head; encoders replaced by a linear
    map because the adapter only ever calls `encode_condition`."""

    def __init__(self):
        super().__init__()
        cfg = _cfg.ActionHeadConfig(
            action_dim=ACTION_DIM, state_dim=STATE_DIM, horizon=HORIZON,
            num_state_tokens=2, num_layers=2, mlp_hidden_dim=64,
            state_hidden_dim=64, dropout=0.0,
        )
        self.action_head = _ah.TurboVLAActionHead(cfg, HIDDEN, 4, 128)
        self.embed = nn.Linear(STATE_DIM, HIDDEN)

    def encode_condition(self, instructions, samples):
        # mirror TurboVLA._normalize_samples: it accepts a tensor OR a mapping
        # carrying "dinov3". A stub that only took a tensor would have hidden the
        # fact that forward_inputs now transports the mapping flattened.
        if isinstance(samples, Mapping):
            if "dinov3" not in samples:
                raise ValueError("samples mapping must contain 'dinov3'")
            samples = samples["dinov3"]
        base = self.embed(samples)                       # [B, HIDDEN]
        return base.unsqueeze(1).expand(-1, TOKENS, -1).contiguous()


def _obs(batch=3):
    torch.manual_seed(0)
    return {
        "instructions": ["pick up the bowl"] * batch,
        "samples": torch.randn(batch, STATE_DIM),
        "state": torch.randn(batch, STATE_DIM),
    }


def _policy(**kw):
    torch.manual_seed(0)
    return TurboVLAForRLActionPrediction(_Model(), **kw).eval()


def test_rollout_returns_the_openvla_oft_shape():
    p, obs = _policy(), _obs()
    actions, result = p.predict_action_batch(env_obs=obs)
    assert actions.shape == (3, HORIZON, ACTION_DIM)
    assert actions.abs().max() <= 1.0
    assert set(result) == {"prev_logprobs", "prev_values", "forward_inputs"}
    assert result["prev_logprobs"].shape == (3, HORIZON, ACTION_DIM), \
        "RLinf aggregates logprobs itself; hand it the elementwise tensor"
    assert result["prev_values"].shape == (3,)


def test_forward_inputs_carry_pre_tanh_not_the_action():
    """The update pass must re-score the same draw; atanh of the action is lossy
    exactly where a trained policy sits."""
    p, obs = _policy(), _obs()
    _, result = p.predict_action_batch(env_obs=obs)
    fi = result["forward_inputs"]
    assert "pre_tanh" in fi and fi["pre_tanh"].shape == (3, HORIZON, ACTION_DIM)


def test_update_pass_reproduces_the_rollout_logprob():
    """At unchanged parameters the PPO ratio must be exactly 1."""
    p, obs = _policy(), _obs()
    _, result = p.predict_action_batch(env_obs=obs)
    with torch.no_grad():
        out = p.default_forward(
            forward_inputs=result["forward_inputs"],
            compute_logprobs=True, compute_entropy=True, compute_values=True,
        )
    assert torch.allclose(out["logprobs"], result["prev_logprobs"], atol=1e-5)
    assert out["entropy"].shape == (3, HORIZON, ACTION_DIM)
    assert out["values"].shape == (3,)


def test_default_forward_refuses_to_guess_pre_tanh():
    p, obs = _policy(), _obs()
    with pytest.raises(KeyError, match="pre_tanh"):
        p.default_forward(forward_inputs=dict(obs), compute_logprobs=True)


def test_flags_are_honoured():
    p, obs = _policy(), _obs()
    _, r = p.predict_action_batch(env_obs=obs)
    out = p.default_forward(forward_inputs=r["forward_inputs"])
    assert out == {"logprobs": None, "entropy": None, "values": None}
    out = p.default_forward(forward_inputs=r["forward_inputs"], compute_values=True)
    assert out["logprobs"] is None and out["values"] is not None


def test_do_sample_false_is_the_sft_policy():
    """Still the SFT head -- but compared in ENV space, since that is what the
    adapter now returns.

    The reference is de-normalized with TurboVLA's OWN
    `normalized_action_to_env_action`, not with our `_to_env_action`: using the
    implementation under test as its own oracle would pass no matter what the
    conversion did.
    """
    from turbovla.evaluation.policy import normalized_action_to_env_action

    p, obs = _policy(), _obs()
    a1, _ = p.predict_action_batch(env_obs=obs, do_sample=False)
    a2, _ = p.predict_action_batch(env_obs=obs, do_sample=False)
    cond = p._condition(obs["instructions"], obs["samples"])
    with torch.no_grad():
        norm = p.model.action_head(cond, obs["state"])
    assert torch.equal(a1, a2)
    flat = norm.reshape(-1, norm.shape[-1])
    want = torch.stack([torch.from_numpy(normalized_action_to_env_action(r.numpy()))
                        for r in flat]).reshape(norm.shape)
    assert torch.allclose(a1, want, atol=1e-5), (
        "deterministic rollout drifted from the SFT head (compared in env space)"
    )


def test_sampling_is_live():
    p, obs = _policy(), _obs()
    a1, _ = p.predict_action_batch(env_obs=obs, do_sample=True)
    a2, _ = p.predict_action_batch(env_obs=obs, do_sample=True)
    assert not torch.equal(a1, a2)


def test_parameter_groups_partition_cleanly():
    p = _policy()
    rl = {id(x) for x in p.rl_parameters()}
    bb = {id(x) for x in p.backbone_parameters()}
    assert rl and bb and not (rl & bb)
    assert rl | bb == {id(x) for x in p.parameters()}


def test_missing_observation_keys_fail_loudly():
    p = _policy()
    with pytest.raises(KeyError, match="state"):
        p.predict_action_batch(env_obs={"instructions": ["x"], "samples": torch.randn(1, STATE_DIM)})
    with pytest.raises(ValueError, match="env_obs"):
        p.predict_action_batch()


# --------------------------------------------------------------------------
# RLinf's own observation format
# --------------------------------------------------------------------------

def _rlinf_obs(batch=2, h=8, w=8):
    torch.manual_seed(3)
    return {
        "main_images": torch.randint(0, 255, (batch, h, w, 3), dtype=torch.uint8),
        "wrist_images": torch.randint(0, 255, (batch, h, w, 3), dtype=torch.uint8),
        "states": torch.randn(batch, STATE_DIM),
        "task_descriptions": ["pick up the bowl"] * batch,
    }


def test_rlinf_obs_without_a_bridge_raises_instead_of_guessing():
    """Raw images and raw proprio are not what TurboVLA consumes. Passing them
    through would run and return plausible-but-wrong actions -- the failure mode
    with no symptom."""
    p = _policy()
    with pytest.raises(RuntimeError, match="observation bridge"):
        p.predict_action_batch(env_obs=_rlinf_obs())


def test_rlinf_obs_goes_through_the_attached_bridge():
    p = _policy()
    seen = {}

    def bridge(env_obs):
        seen["keys"] = sorted(env_obs)
        n = len(env_obs["task_descriptions"])
        return (list(env_obs["task_descriptions"]),
                torch.randn(n, STATE_DIM), env_obs["states"])

    p.set_obs_bridge(bridge)
    actions, _ = p.predict_action_batch(env_obs=_rlinf_obs())
    assert actions.shape[0] == 2
    assert seen["keys"] == sorted(TurboVLAForRLActionPrediction.RLINF_OBS_KEYS)


def test_unknown_obs_shape_names_both_accepted_forms():
    p = _policy()
    with pytest.raises(KeyError, match="main_images"):
        p.predict_action_batch(env_obs={"nonsense": 1})


@pytest.mark.parametrize("frame,expect_uint8", [
    (torch.randint(0, 255, (6, 5, 3), dtype=torch.uint8), True),      # HWC uint8
    (torch.rand(3, 6, 5), True),                                      # CHW float -> HWC uint8
    (torch.rand(6, 5, 3), True),                                      # HWC float
])
def test_frame_conversion(frame, expect_uint8):
    from rlinf_turbovla_policy import _to_hwc_uint8
    out = _to_hwc_uint8(frame)
    assert out.shape == (6, 5, 3), out.shape
    assert (out.dtype.name == "uint8") is expect_uint8


def test_frame_conversion_rejects_shapes_it_cannot_read():
    from rlinf_turbovla_policy import _to_hwc_uint8
    with pytest.raises(ValueError, match="H,W,C"):
        _to_hwc_uint8(torch.rand(4, 4))
    with pytest.raises(ValueError, match="HWC RGB"):
        _to_hwc_uint8(torch.rand(6, 5, 7))


def test_forward_inputs_are_all_tensors():
    """RLinf splits every value along dim 0 to shard it across actors, so a list
    or a nested dict raises inside `_split_policy_output` -- which is how the
    first real trainer run died."""
    p, obs = _policy(), _obs()
    _, result = p.predict_action_batch(env_obs=obs)
    fi = result["forward_inputs"]
    assert set(fi) == set(TurboVLAForRLActionPrediction.PACKED_KEYS)
    for k, v in fi.items():
        assert torch.is_tensor(v), f"{k} is {type(v).__name__}, not a tensor"
        assert v.shape[0] == 3, f"{k} must be splittable along dim 0, got {v.shape}"


def test_training_task_slot_is_transported_but_not_used_as_policy_input():
    """Task identity is sampler/normalizer metadata, never a policy feature.

    Changing it must not change actions or log-probabilities at fixed RNG state,
    while the exact slot still has to survive in ``forward_inputs`` for GAE.
    """
    p = _policy()
    p.set_obs_bridge(lambda env_obs: (
        list(env_obs["task_descriptions"]),
        env_obs["states"],
        env_obs["states"],
    ))
    obs_a = _rlinf_obs(batch=2)
    obs_a["training_task_slot"] = torch.tensor([3, 7], dtype=torch.long)
    obs_b = dict(obs_a)
    obs_b["training_task_slot"] = torch.tensor([101, 103], dtype=torch.long)

    torch.manual_seed(99)
    action_a, result_a = p.predict_action_batch(env_obs=obs_a)
    torch.manual_seed(99)
    action_b, result_b = p.predict_action_batch(env_obs=obs_b)

    assert torch.equal(action_a, action_b)
    assert torch.equal(result_a["prev_logprobs"], result_b["prev_logprobs"])
    assert torch.equal(
        result_a["forward_inputs"]["training_task_slot"],
        torch.tensor([3, 7]),
    )
    assert torch.equal(
        result_b["forward_inputs"]["training_task_slot"],
        torch.tensor([101, 103]),
    )


def test_instruction_tensor_roundtrip_is_exact():
    from rlinf_turbovla_policy import decode_instructions, encode_instructions
    texts = ["pick up the black bowl", "put the cream cheese in the bowl",
             "turn on the stove", "把碗放到盘子上"]
    assert decode_instructions(encode_instructions(texts)) == texts


def test_overlong_instruction_refuses_to_truncate():
    """Silently truncating would change the task the policy is conditioned on."""
    from rlinf_turbovla_policy import encode_instructions
    with pytest.raises(ValueError, match="MAX_INSTRUCTION_BYTES"):
        encode_instructions(["x" * 500])


def test_packed_forward_inputs_still_reproduce_the_logprob():
    """The packing must be transparent: same sample, same log-prob."""
    p, obs = _policy(), _obs()
    _, result = p.predict_action_batch(env_obs=obs)
    with torch.no_grad():
        out = p.default_forward(forward_inputs=result["forward_inputs"],
                                compute_logprobs=True)
    assert torch.allclose(out["logprobs"], result["prev_logprobs"], atol=1e-5)


def test_rejects_a_model_without_an_action_head():
    with pytest.raises(AttributeError, match="action_head"):
        TurboVLAForRLActionPrediction(nn.Linear(2, 2))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))


def test_defaults_live_in_one_place():
    """The adapter must not repeat the head's numeric defaults.

    TurboVLA shipped three learning rates that each defaulted to 5e-5, so the
    `if head_lr is None: head_lr = lr` fallback could never fire and setting
    --lr silently left the action head at the from-scratch rate (docs/12 §4).
    A duplicated default here would be the same shape of bug.
    """
    import inspect

    from turbovla_stochastic_head import TurboVLAStochasticHead

    adapter = inspect.signature(TurboVLAForRLActionPrediction.__init__).parameters
    head = inspect.signature(TurboVLAStochasticHead.__init__).parameters
    for name in ("init_log_std", "mean_clamp"):
        assert adapter[name].default is None, (
            f"{name} has a concrete default in the adapter; it would silently "
            f"shadow the head's {head[name].default!r}"
        )
    # and the pass-through must actually reach the head
    p = _policy()
    assert p.policy_head.mean_clamp == head["mean_clamp"].default
    p2 = _policy(init_log_std=-2.5, mean_clamp=3.0)
    assert p2.policy_head.mean_clamp == 3.0
    assert torch.allclose(p2.policy_head.log_std, torch.full_like(p2.policy_head.log_std, -2.5))


# --- the residual baseline (route §4 step one) -----------------------------

from rlinf_turbovla_policy import TurboVLAResidualForRL  # noqa: E402


@pytest.fixture()
def residual_policy():
    return TurboVLAResidualForRL(_Model())


def test_residual_policy_freezes_the_backbone(residual_policy):
    """The property the whole baseline is defined by. Asserted on the COUNT and
    not just on a flag: a wrong module path freezes nothing and the run then
    looks completely normal until the reference starts drifting."""
    assert residual_policy.n_frozen > 0
    assert not any(p.requires_grad for p in residual_policy.model.parameters())


def test_residual_policy_trains_only_the_new_tensors(residual_policy):
    backbone = {id(p) for p in residual_policy.model.parameters()}
    trainable = list(residual_policy.policy_parameters())
    assert trainable, "nothing to train"
    assert all(p.requires_grad for p in trainable)
    assert not any(id(p) in backbone for p in trainable), (
        "a frozen backbone tensor reached the optimizer list"
    )


def test_residual_policy_accepts_an_already_frozen_model():
    """`TurboVLAPolicy` is an EVALUATION policy: it hands over a model whose
    parameters are already `requires_grad=False`. The first version of the guard
    counted only newly-flipped tensors, so it rejected exactly the correct case
    -- and would have passed a typo'd module path, which is the case it exists
    to catch. Found by the guard firing on the real trainer run."""
    model = _Model()
    for p in model.parameters():
        p.requires_grad_(False)
    policy = TurboVLAResidualForRL(model)
    assert policy.n_frozen > 0
    assert not any(p.requires_grad for p in policy.model.parameters())


def test_residual_policy_refuses_a_model_with_no_parameters():
    """0 now means one thing only: the module path resolved to nothing."""
    class _Empty(nn.Module):
        def __init__(self):
            super().__init__()
            self.action_head = _Model().action_head

        def parameters(self, recurse: bool = True):
            return iter(())

    with pytest.raises(RuntimeError, match="froze 0 tensors"):
        TurboVLAResidualForRL(_Empty())


def _residual_rollout(policy, obs):
    action, result = policy.predict_action_batch(env_obs=obs)
    return action, result["forward_inputs"], result["prev_logprobs"]


def test_residual_update_pass_reproduces_the_rollout_logprob(residual_policy):
    """Same weights, same stored draw -> the same log-prob. A mismatch is a PPO
    ratio that is already wrong on step one, which reads as a KL problem."""
    obs = _obs()
    torch.manual_seed(11)
    _, fwd, lp_roll = _residual_rollout(residual_policy, obs)
    out = residual_policy.default_forward(fwd, compute_logprobs=True,
                                          compute_values=True)
    assert torch.allclose(lp_roll, out["logprobs"], atol=1e-5), (
        (lp_roll - out["logprobs"]).abs().max()
    )
    assert "values" in out


def test_language_identity_gate_is_shared_by_rollout_and_update(residual_policy):
    """A gate applied only after sampling would silently corrupt the PPO ratio."""
    with torch.no_grad():
        residual_policy.actor.residual_net[-1].bias[: ACTION_DIM - 1].fill_(2.0)

    calls = []

    def gate(instructions, *, device):
        calls.append(tuple(instructions))
        return torch.tensor(
            [text == "identity" for text in instructions], device=device
        )

    residual_policy.set_motion_identity_gate(gate)
    obs = _obs(batch=3)
    obs["instructions"] = ["identity", "residual", "identity"]
    torch.manual_seed(17)
    _, result = residual_policy.predict_action_batch(env_obs=obs)
    out = residual_policy.default_forward(
        result["forward_inputs"], compute_logprobs=True
    )
    assert len(calls) == 2, "rollout and update must both evaluate the gate"
    assert torch.allclose(
        result["prev_logprobs"], out["logprobs"], atol=1e-5
    )


def test_language_identity_gate_refuses_wrong_batch_shape(residual_policy):
    residual_policy.set_motion_identity_gate(
        lambda instructions, *, device: torch.zeros(
            len(instructions), 1, dtype=torch.bool, device=device
        )
    )
    with pytest.raises(ValueError, match="expected"):
        residual_policy.predict_action_batch(env_obs=_obs())


class _GateTextEncoder:
    """Two orthogonal language embeddings, enough to test the loader seam."""

    def encode_bert_hidden(self, instructions, device):
        rows = []
        for text in instructions:
            if text == "residual task":
                rows.append([1.0, 0.0])
            elif text == "identity task":
                rows.append([0.0, 1.0])
            else:
                rows.append([1.0, 1.0])
        hidden = torch.tensor(rows, device=device).unsqueeze(1)
        mask = torch.ones(len(rows), 1, dtype=torch.bool, device=device)
        return hidden, mask, None


def _language_gate_payload(policy, *, base_checkpoint="base.pt"):
    state = {
        key: torch.full_like(value, 0.125)
        for key, value in policy.actor.residual_net.state_dict().items()
    }
    # The production checkpoint guarantees raw-policy gripper identity.
    state["4.weight"][-1].zero_()
    state["4.bias"][-1].zero_()
    return {
        "schema": "t2389-routed-residual-language-gate-v1",
        "base_checkpoint": base_checkpoint,
        "runtime_task_ids": False,
        "gripper": "raw_identity",
        "residual_scale": policy.actor.residual_scale,
        "hidden": policy.actor.residual_net[0].out_features,
        "residual_state_dict": state,
        "language_identity_gate": {
            "kind": "frozen_bert_nearest_prototype",
            "runtime_inputs": "language_strings_only",
            "labels": [2, 3],
            "identity_labels": [3],
            "prototypes": torch.eye(2),
            "prototype_min_margin": 1.0,
        },
    }


def test_residual_initialization_loads_weights_and_language_gate(
    residual_policy, tmp_path
):
    import rlinf_turbovla_policy as mod

    residual_policy.model.text_encoder = _GateTextEncoder()
    payload = _language_gate_payload(residual_policy)
    checkpoint = tmp_path / "residual.pt"
    torch.save(payload, checkpoint)

    mod.load_residual_initialization(
        residual_policy, checkpoint, expected_base_checkpoint="base.pt"
    )
    assert torch.equal(
        residual_policy.actor.residual_net.state_dict()["0.weight"],
        payload["residual_state_dict"]["0.weight"],
    )
    mask = residual_policy._motion_identity_mask(
        ["residual task", "identity task"], device=torch.device("cpu")
    )
    assert mask.tolist() == [False, True]


def test_residual_initialization_refuses_the_wrong_base_before_loading(
    residual_policy, tmp_path
):
    import rlinf_turbovla_policy as mod

    before = {
        key: value.clone()
        for key, value in residual_policy.actor.residual_net.state_dict().items()
    }
    checkpoint = tmp_path / "wrong-base.pt"
    torch.save(
        _language_gate_payload(residual_policy, base_checkpoint="other.pt"),
        checkpoint,
    )
    with pytest.raises(ValueError, match="base checkpoint"):
        mod.load_residual_initialization(
            residual_policy, checkpoint, expected_base_checkpoint="base.pt"
        )
    for key, value in residual_policy.actor.residual_net.state_dict().items():
        assert torch.equal(value, before[key]), key


def test_residual_initialization_refuses_a_nonidentity_gripper_row(
    residual_policy, tmp_path
):
    import rlinf_turbovla_policy as mod

    payload = _language_gate_payload(residual_policy)
    payload["residual_state_dict"]["4.bias"][-1] = 0.5
    checkpoint = tmp_path / "bad-gripper.pt"
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match="gripper"):
        mod.load_residual_initialization(
            residual_policy, checkpoint, expected_base_checkpoint="base.pt"
        )


def test_residual_forward_inputs_carry_the_gripper_draw(residual_policy):
    """`pre_tanh` covers the 6 motion dims only. Without the gripper column the
    update pass re-scores a coin flip it never saw -- on the one dimension that
    decides when the gripper closes."""
    obs = _obs()
    _, fwd, _ = _residual_rollout(residual_policy, obs)
    assert "gripper" in fwd
    assert torch.isin(fwd["gripper"], torch.tensor([-1.0, 1.0])).all()
    del fwd["gripper"]
    # Match the NAME of the missing key, not the prose that explains why it
    # matters -- `match="gripper"` also matches the explanation, so a version
    # that misidentifies which key is absent still passes. Found by mutation.
    with pytest.raises(KeyError, match=r"has no 'gripper'"):
        residual_policy.default_forward(fwd, compute_logprobs=True)


def test_residual_forward_inputs_are_tensors_only(residual_policy):
    """RLinf splits every value along dim 0 to shard it; a list or nested dict
    raises deep inside `_split_policy_output`."""
    obs = _obs()
    _, fwd, _ = _residual_rollout(residual_policy, obs)
    for k, v in fwd.items():
        assert torch.is_tensor(v), f"{k} is {type(v).__name__}, not a tensor"


def test_residual_policy_exposes_complete_optimizer_roles(residual_policy):
    roles = residual_policy.optimizer_parameter_roles()
    actor_names, critic_names = set(roles["actor"]), set(roles["critic"])
    trainable = {
        name for name, param in residual_policy.named_parameters()
        if param.requires_grad
    }
    assert actor_names and critic_names and not actor_names & critic_names
    assert actor_names | critic_names == trainable


def test_policy_kind_defaults_to_the_residual_baseline():
    """Forgetting the flag must give the EARLIER step of the route's sequence.
    The full unlock trains the whole VLA; getting that by omission is the
    expensive direction to be wrong in."""
    import inspect

    import rlinf_turbovla_policy as mod
    src = inspect.getsource(mod.build_from_cfg)
    assert 'cfg.get("policy_kind", "residual")' in src
    assert "TurboVLAResidualForRL(" in src and "TurboVLAForRLActionPrediction(" in src


def test_unknown_policy_kind_is_refused_before_any_model_is_built():
    """A typo must not cost a checkpoint load first. The first version validated
    after `TurboVLAPolicy(**kw)`, so the error you actually saw was about a
    missing dinov3_path -- which says nothing about the real mistake."""
    import rlinf_turbovla_policy as mod

    class _Cfg(dict):
        __getattr__ = dict.get

    with pytest.raises(ValueError, match="policy_kind"):
        mod.build_from_cfg(_Cfg(ckpt_path="/nonexistent", policy_kind="typo"))


def test_residual_values_have_the_shape_rlinf_stacks(residual_policy):
    """`[bsz, 1]`. RLinf stacks these into `[T, bsz, chunk_size]` and reshapes;
    with `logprob_type: chunk_level` that chunk_size is 1. Per-slot values gave
    "shape '[19, 2]' is invalid for input of size 456" and a squeezed `[bsz]`
    gave "Dimension out of range" -- both from inside advantage preprocessing,
    neither naming the critic."""
    obs = _obs()
    _, result = residual_policy.predict_action_batch(env_obs=obs)
    v = result["prev_values"]
    assert v.dim() == 2 and v.shape[-1] == 1, tuple(v.shape)
    out = residual_policy.default_forward(result["forward_inputs"],
                                          compute_values=True)
    assert out["values"].shape == v.shape


@pytest.mark.parametrize("cls_name", ["TurboVLAForRLActionPrediction",
                                      "TurboVLAResidualForRL"])
def test_both_adapters_expose_the_rlinf_entry_points(cls_name):
    """FSDP calls the module, which routes to `forward`. Omitting it on one
    adapter surfaces as `_forward_unimplemented() got an unexpected keyword
    argument 'forward_inputs'` from inside FSDP -- three layers below the
    omission. Same for the helpers `_unpack` reaches through."""
    import rlinf_turbovla_policy as mod

    cls = getattr(mod, cls_name)
    for name in ("forward", "default_forward", "predict_action_batch",
                 "_unpack", "_unpack_packed", "_condition", "set_obs_bridge",
                 "rl_parameters"):
        assert callable(getattr(cls, name, None)), f"{cls_name} lacks {name}"


def test_non_mapping_env_obs_says_what_to_pass():
    """The error path must not raise its own error. `sorted(env_obs)` on a list
    of dicts gives `'<' not supported between instances of 'dict' and 'dict'`,
    which says nothing about the real mistake -- passing `chunk_step`'s obs_list
    instead of its last element."""
    p = _policy()
    with pytest.raises(TypeError, match=r"obs_list\[-1\]"):
        p.predict_action_batch(env_obs=[{"a": 1}, {"b": 2}])


def test_env_action_matches_turbovla_row_by_row(residual_policy):
    """Checked against TurboVLA's OWN `normalized_action_to_env_action`, not a
    re-derivation of the formula. A vectorised copy that agrees with the maths
    in my head and not with the function the validated path calls is the whole
    failure mode here: the first version skipped de-normalisation entirely and
    scored 0/16 at 300 steps with a ~90% CPU-strict checkpoint."""
    from turbovla.evaluation.policy import normalized_action_to_env_action

    torch.manual_seed(5)
    norm = torch.rand(3, 4, ACTION_DIM) * 2 - 1
    norm[..., ACTION_DIM - 1] = torch.where(norm[..., ACTION_DIM - 1] > 0, 1.0, -1.0)
    got = residual_policy._to_env_action(norm)
    for i in range(norm.shape[0]):
        for j in range(norm.shape[1]):
            want = normalized_action_to_env_action(norm[i, j].numpy())
            assert torch.allclose(got[i, j], torch.from_numpy(want), atol=1e-5), (
                f"row ({i},{j}): {got[i, j].tolist()} != {want.tolist()}"
            )


def test_predict_returns_env_space_but_scores_normalized(residual_policy):
    """The env gets de-normalised actions; the log-prob and `pre_tanh` stay in
    normalized space, which is where the distribution is defined. Mixing the two
    would make the PPO ratio compare probabilities under different variables."""
    obs = _obs()
    env_action, result = residual_policy.predict_action_batch(env_obs=obs)
    fwd = result["forward_inputs"]
    assert torch.tanh(fwd["pre_tanh"]).abs().max() <= 1.0 + 1e-6
    # the env action is NOT the tanh output any more
    assert not torch.allclose(env_action[..., :ACTION_DIM - 1],
                              torch.tanh(fwd["pre_tanh"]), atol=1e-4)


@pytest.mark.parametrize("cls_name", ["TurboVLAForRLActionPrediction",
                                      "TurboVLAResidualForRL"])
def test_both_adapters_emit_env_space_actions(cls_name):
    """Both, not one.

    `_to_env_action` lived on the residual adapter only. The full adapter
    returned normalized [-1,1] values to an env expecting
    [ACTION_MIN, ACTION_MAX] and scored 0/32 on libero_10 [2,3,8,9], where the
    same checkpoint reaches ~51% through the residual path.

    Nothing caught it: the shape tests pass either way, and a two-axis code
    review of the same diff did not flag it. It surfaced only when an
    experiment was run through the neglected path. That is why the conversion
    now lives on the shared mixin -- and why this test is parameterized over
    both classes rather than written once against whichever one is in hand.
    """
    import rlinf_turbovla_policy as mod

    cls = getattr(mod, cls_name)
    policy = cls(_Model())
    obs = _obs()
    action, _ = policy.predict_action_batch(env_obs=obs, do_sample=False)

    from turbovla.evaluation.policy import ACTION_MAX, ACTION_MIN

    lo = torch.as_tensor(ACTION_MIN[: ACTION_DIM - 1])
    hi = torch.as_tensor(ACTION_MAX[: ACTION_DIM - 1])
    arm = action[..., : ACTION_DIM - 1]
    # Env space, not normalized space: every arm value must sit inside the
    # de-normalized range, and the range must not be [-1, 1] or this is vacuous.
    assert not torch.allclose(lo, -torch.ones_like(lo)), "bounds are [-1,1]; test is vacuous"
    assert (arm >= lo - 1e-4).all() and (arm <= hi + 1e-4).all(), (
        f"{cls_name} emitted values outside [ACTION_MIN, ACTION_MAX]: "
        f"[{float(arm.min()):.4f}, {float(arm.max()):.4f}] vs "
        f"[{float(lo.min()):.4f}, {float(hi.max()):.4f}]"
    )
    assert torch.isin(action[..., ACTION_DIM - 1], torch.tensor([-1.0, 1.0])).all()
