from __future__ import annotations

import os
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.abspath(os.path.join(HERE, "..", "scripts"))
sys.path.insert(0, SCRIPTS)
# 走到名为 `pipeline` 的那一层再插入，不数 dirname 层数——这些文件在 2026-09-04
# 的拆分里从 pipeline/ 下一层挪到了两层，写死的两层 dirname 就落在了
# pipeline/legacy/ 上，_modpath 从此找不到。
_p = os.path.abspath(__file__)
while os.path.basename(_p) != "pipeline" and _p != "/":
    _p = os.path.dirname(_p)
sys.path.insert(0, _p)
from _modpath import setup as _modpath_setup; _modpath_setup()

from rlinf_global_runtime import compute_global_gae  # noqa: E402
from rlinf_global_training import TrainingContractError  # noqa: E402


def _inputs():
    rewards = torch.tensor([[1.0, 2.0, 100.0, 200.0], [0.5, 1.0, 0.0, 0.0]])
    values = torch.zeros(3, 4)
    dones = torch.zeros(3, 4, dtype=torch.bool)
    valid = torch.tensor([[True, True, True, True], [True, True, False, False]])
    slots_t_plus_one = torch.tensor([[0, 0, 1, 1]] * 3)
    return rewards, values, dones, valid, slots_t_plus_one


def test_global_gae_accepts_transport_shape_and_normalizes_per_task():
    rewards, values, dones, valid, slots = _inputs()
    advantages, returns = compute_global_gae(
        rewards, values, dones, task_slots=slots, loss_mask=valid
    )
    assert torch.isfinite(advantages).all() and torch.isfinite(returns).all()
    aligned = slots[:-1]
    for slot in (0, 1):
        mask = valid & (aligned == slot)
        assert float(advantages[mask].mean().abs()) < 1e-6


def test_global_gae_refuses_missing_task_identity():
    rewards, values, dones, valid, _ = _inputs()
    with pytest.raises(TrainingContractError, match="E_TASK_SLOT_MISSING"):
        compute_global_gae(rewards, values, dones, loss_mask=valid)


def test_global_gae_refuses_task_identity_drift_inside_trajectory():
    rewards, values, dones, valid, slots = _inputs()
    slots[1, 0] = 9
    with pytest.raises(TrainingContractError, match="E_TASK_SLOT_DRIFT"):
        compute_global_gae(
            rewards, values, dones, task_slots=slots, loss_mask=valid
        )
