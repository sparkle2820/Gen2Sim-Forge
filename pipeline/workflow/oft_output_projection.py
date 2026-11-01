"""Explicit in-memory OFT output projection installation; base files remain read-only."""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


class FP32Output(nn.Linear):
    def forward(self, x):
        return F.linear(x.float(), self.weight, self.bias)


def install(policy, path: str | Path):
    record = torch.load(path, map_location='cpu', weights_only=True)
    original = policy.action_head.model.fc2
    if record['input_dim'] != original.in_features or record['output_dim'] != original.out_features:
        raise ValueError('Output projection does not fit the selected OFT action head')
    layer = FP32Output(record['input_dim'], record['output_dim']).float()
    layer.load_state_dict(record['state_dict'])
    layer = layer.to(original.weight.device).eval()
    layer.requires_grad_(False)
    policy.action_head.model.fc2 = layer
    return layer
