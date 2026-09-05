#!/usr/bin/env python3
"""Real integration against an installed RLinf -- not a look-alike.

`test_rlinf_turbovla_policy.py` checks the contract shape and runs with RLinf
absent, because `rlinf_turbovla_policy` falls back to a stand-in `BasePolicy`
when the import fails. That fallback is convenient and it is also exactly how a
contract drift would go unnoticed: every test would keep passing against our own
copy of the interface.

This file only runs when RLinf is actually importable, and its first assertion
is that the module picked up the REAL base class rather than the fallback.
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
pytest.importorskip("rlinf", reason="RLinf not installed; nothing to integrate with")
_ah = pytest.importorskip("turbovla.models.action_head")
_cfg = pytest.importorskip("turbovla.models.configuration")

from rlinf.models.embodiment.base_policy import (  # noqa: E402
    BasePolicy as RealBasePolicy, ForwardType as RealForwardType,
)

import rlinf_turbovla_policy as mod                # noqa: E402
from rlinf_turbovla_policy import TurboVLAForRLActionPrediction  # noqa: E402

HIDDEN, ACTION_DIM, HORIZON, STATE_DIM, TOKENS = 64, 7, 12, 8, 5


class _Model(nn.Module):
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
        # mirrors TurboVLA._normalize_samples: tensor OR mapping with "dinov3"
        if isinstance(samples, Mapping):
            samples = samples["dinov3"]
        return self.embed(samples).unsqueeze(1).expand(-1, TOKENS, -1).contiguous()


def _obs(batch=2):
    torch.manual_seed(0)
    return {
        "instructions": ["pick up the bowl"] * batch,
        "samples": torch.randn(batch, STATE_DIM),
        "state": torch.randn(batch, STATE_DIM),
    }


def test_the_module_picked_up_the_real_base_class():
    """If this fails, everything else in this file is testing our own fallback."""
    assert mod._HAVE_RLINF is True
    assert mod.BasePolicy is RealBasePolicy
    assert mod.ForwardType is RealForwardType


def test_policy_is_a_real_basepolicy_with_no_abstract_methods_left():
    p = TurboVLAForRLActionPrediction(_Model())
    assert isinstance(p, RealBasePolicy)
    leftover = getattr(type(p), "__abstractmethods__", frozenset())
    assert not leftover, f"unimplemented abstract methods: {sorted(leftover)}"


def test_dispatch_goes_through_the_real_forward_type():
    p = TurboVLAForRLActionPrediction(_Model()).eval()
    obs = _obs()
    _, result = p.predict_action_batch(env_obs=obs)
    with torch.no_grad():
        out = p.forward(
            RealForwardType.DEFAULT,
            forward_inputs=result["forward_inputs"],
            compute_logprobs=True, compute_values=True,
        )
    assert torch.allclose(out["logprobs"], result["prev_logprobs"], atol=1e-5)
    with pytest.raises(NotImplementedError):
        p.forward(RealForwardType.SFT, forward_inputs=result["forward_inputs"])


def test_registers_through_rlinf_public_api():
    """No fork: RLinf resolves cfg.model_type == 'turbovla' to our builder."""
    from rlinf.config import EMBODIED_MODEL, SupportedModel

    name = mod.register_with_rlinf("turbovla", force=True)
    assert SupportedModel.get(name).value == name
    assert SupportedModel(name) in EMBODIED_MODEL


def test_unregistered_names_still_raise():
    """Guards against register_with_rlinf quietly registering everything."""
    from rlinf.config import SupportedModel

    with pytest.raises(NotImplementedError):
        SupportedModel.get("turbovla_not_a_real_model")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
