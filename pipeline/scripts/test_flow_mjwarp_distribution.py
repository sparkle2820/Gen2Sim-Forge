#!/usr/bin/env python3
"""Numerical checks for the bounded action distribution used by flow PPO."""
from __future__ import annotations

import argparse

import torch
import torch.nn as nn

from flow_mjwarp_ppo import FlowActorCritic


class DummyFlowPolicy(nn.Module):
    condition_dim = 4
    action_horizon = 8
    action_dim = 7

    def __init__(self, device):
        super().__init__()
        self.device_ref = torch.device(device)
        self.scale = nn.Parameter(torch.tensor(1.0, device=self.device_ref))

    def action_chunk(
        self, condition, *, latent, gradient_checkpointing=False
    ):
        del gradient_checkpointing
        return latent[:, : self.action_horizon] * self.scale + condition[:, None, :1]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--device",
        default="cpu",
        help="torch device for this backend-independent distribution check",
    )
    parser.add_argument("--action_mean_eps", type=float, default=1e-6)
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    torch.manual_seed(0)
    policy = DummyFlowPolicy(device)
    actor_critic = FlowActorCritic(
        policy, action_mean_eps=args.action_mean_eps
    ).to(device).eval()
    condition = torch.tensor(
        [[-0.8, 0.0, 0.0, 0.0], [0.8, 0.0, 0.0, 0.0]], device=device
    )
    latent = torch.full((2, 16, 7), 0.1, device=device)

    action, pre_tanh, rollout_logprob, _ = actor_critic.rollout(condition, latent)
    eval_logprob, entropy, _ = actor_critic.evaluate(
        condition, latent, pre_tanh, gradient_checkpointing=False
    )
    max_logprob_error = torch.max(torch.abs(rollout_logprob - eval_logprob)).item()
    if max_logprob_error > 1e-5:
        raise AssertionError(
            f"rollout/evaluate log-prob mismatch: {max_logprob_error}"
        )
    if not torch.all((action > -1.0) & (action < 1.0)):
        raise AssertionError("squashed actions must be strictly inside (-1, 1)")
    if not torch.isfinite(eval_logprob).all() or not torch.isfinite(entropy).all():
        raise AssertionError("bounded distribution produced non-finite statistics")
    boundary = torch.tensor(
        [[[-2.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0] for _ in range(8)]],
        device=device,
    )
    bounded_location = actor_critic.distribution(boundary).mean.tanh()
    expected_limit = 1.0 - args.action_mean_eps
    if bounded_location.abs().max() > expected_limit + 1e-6:
        raise AssertionError("action mean exceeded the configured inverse-tanh bound")

    loss = -eval_logprob.mean()
    loss.backward()
    if (
        policy.scale.grad is None
        or not torch.isfinite(policy.scale.grad)
        or policy.scale.grad.abs() <= 0
    ):
        raise AssertionError(
            "bounded distribution did not produce a finite nonzero actor gradient"
        )
    print(
        f"action_range=({action.min().item():.8f},{action.max().item():.8f}) "
        f"max_logprob_error={max_logprob_error:.3e} "
        f"actor_gradient={policy.scale.grad.item():.8f} "
        f"action_mean_eps={args.action_mean_eps:g}"
    )
    print("tanh-squashed flow action distribution PASS")


if __name__ == "__main__":
    main()
