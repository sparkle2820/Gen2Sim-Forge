#!/usr/bin/env python3
"""Runtime hooks for registry-wide RLinf training.

Task slots are sampler/normalizer metadata. They are never exposed to the
policy encoders; this module only consumes the slot carried with each rollout
row so unrelated reward scales are not normalized together.
"""
from __future__ import annotations

import os
from typing import Optional

import torch

from rlinf_global_training import TrainingContractError, compute_taskwise_gae


_REPORTED = False


def _flatten_task_slots(
    task_slots: Optional[torch.Tensor], rewards: torch.Tensor
) -> torch.Tensor:
    if task_slots is None:
        raise TrainingContractError(
            "E_TASK_SLOT_MISSING",
            "global GAE requires forward_inputs.training_task_slot",
        )
    slots = torch.as_tensor(task_slots, device=rewards.device)
    while slots.ndim > 2 and slots.shape[-1] == 1:
        slots = slots.squeeze(-1)
    t_steps, batch = rewards.shape
    if slots.ndim == 1 and slots.shape[0] == batch:
        slots = slots.unsqueeze(0).expand(t_steps, -1)
    elif slots.ndim == 2 and slots.shape[1] == batch:
        if slots.shape[0] == t_steps + 1:
            slots = slots[:t_steps]
        elif slots.shape[0] != t_steps:
            raise TrainingContractError(
                "E_TASK_SLOT_SHAPE",
                f"task slots {tuple(slots.shape)} cannot align to rewards "
                f"{tuple(rewards.shape)}",
            )
    else:
        raise TrainingContractError(
            "E_TASK_SLOT_SHAPE",
            f"task slots {tuple(slots.shape)} cannot align to rewards "
            f"{tuple(rewards.shape)}",
        )
    if t_steps > 1 and not bool((slots == slots[:1]).all()):
        raise TrainingContractError(
            "E_TASK_SLOT_DRIFT", "training_task_slot changed within a trajectory"
        )
    return slots.to(torch.long)


def compute_global_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    task_slots: Optional[torch.Tensor] = None,
    loss_mask: Optional[torch.Tensor] = None,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    normalize_advantages: bool = True,
    **_kwargs,
):
    """RLinf registry-compatible GAE entry point (inputs already flattened)."""
    rewards = torch.as_tensor(rewards).float()
    if rewards.ndim != 2:
        raise TrainingContractError(
            "E_GAE_SHAPE", f"global GAE expects [T,B] rewards, got {rewards.shape}"
        )
    slots = _flatten_task_slots(task_slots, rewards)
    valid = (
        torch.ones_like(rewards, dtype=torch.bool)
        if loss_mask is None
        else torch.as_tensor(loss_mask, device=rewards.device).bool()
    )
    advantages, returns = compute_taskwise_gae(
        rewards,
        values,
        dones,
        valid,
        slots,
        gamma=gamma,
        gae_lambda=gae_lambda,
        normalize_advantages=normalize_advantages,
    )
    global _REPORTED
    if not _REPORTED:
        counts = {
            int(slot): int((valid & (slots == slot)).sum().item())
            for slot in torch.unique(slots[valid])
        }
        print(f"[global-gae] taskwise fp32 GAE active slots={counts}", flush=True)
        _REPORTED = True
    return advantages, returns


def install() -> None:
    """Replace stock GAE only when the global-training lane is explicit."""
    if os.environ.get("RLINF_GLOBAL_TRAINING", "0") != "1":
        return
    import rlinf.algorithms.advantages  # noqa: F401
    from rlinf.algorithms.registry import ADV_REGISTRY

    ADV_REGISTRY["gae"] = compute_global_gae
    if ADV_REGISTRY.get("gae") is not compute_global_gae:
        raise RuntimeError("failed to install global taskwise GAE")
    print("[global-gae] registry override installed", flush=True)
