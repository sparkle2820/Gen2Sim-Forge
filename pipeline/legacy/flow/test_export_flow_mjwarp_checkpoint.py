#!/usr/bin/env python3
"""Regression checks for Flow+MJWarp RL checkpoint export."""

from __future__ import annotations

import tempfile
from pathlib import Path

import torch

from export_flow_mjwarp_checkpoint import export_checkpoint


def main() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        source_path = root / "source.pth"
        rl_path = root / "rl.pt"
        output_path = root / "exported.pth"
        source_state = {"weight": torch.zeros(2, 3), "bias": torch.zeros(2)}
        updated_state = {"weight": torch.ones(2, 3), "bias": torch.ones(2)}
        torch.save(
            {
                "vision_encoder": {},
                "noise_pred_net": source_state,
                "text_encoder_lora": {},
                "epoch": 800,
                "args": {},
            },
            source_path,
        )
        torch.save(
            {
                "format_version": 2,
                "action_distribution": "tanh_squashed_normal",
                "source_epoch": 800,
                "iter": 49,
                "flow_unet": updated_state,
                "actor_logstd": torch.full((1, 8, 7), -3.5),
                "collision_contract": {"variant": "original"},
                "args": {"flow_lr": 1e-10},
            },
            rl_path,
        )
        result = export_checkpoint(source_path, rl_path, output_path)
        exported = torch.load(output_path, map_location="cpu", weights_only=False)
        torch.testing.assert_close(exported["noise_pred_net"]["weight"], torch.ones(2, 3))
        assert exported["flow_mjwarp_rl"]["rl_iter"] == 49
        assert result["source_epoch"] == 800
        assert len(result["output_sha256"]) == 64
        try:
            export_checkpoint(source_path, rl_path, output_path)
        except FileExistsError:
            pass
        else:
            raise AssertionError("export unexpectedly overwrote an existing artifact")
    print("Flow+MJWarp checkpoint export PASS")


if __name__ == "__main__":
    main()
