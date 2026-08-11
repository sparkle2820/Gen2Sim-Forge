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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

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
    p, obs = _policy(), _obs()
    a1, _ = p.predict_action_batch(env_obs=obs, do_sample=False)
    a2, _ = p.predict_action_batch(env_obs=obs, do_sample=False)
    cond = p._condition(obs["instructions"], obs["samples"])
    with torch.no_grad():
        reference = p.model.action_head(cond, obs["state"])
    assert torch.equal(a1, a2)
    assert torch.equal(a1, reference), "deterministic rollout drifted from the SFT head"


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
