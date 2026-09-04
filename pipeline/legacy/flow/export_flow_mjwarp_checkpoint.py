#!/usr/bin/env python3
"""Export a Flow+MJWarp RL policy as a standard Flow-Qwen checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path

import torch


SOURCE_REQUIRED_KEYS = {
    "vision_encoder",
    "noise_pred_net",
    "text_encoder_lora",
    "epoch",
    "args",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_state_dict_contract(source: dict, updated: dict) -> None:
    if set(source) != set(updated):
        missing = sorted(set(source).difference(updated))
        extra = sorted(set(updated).difference(source))
        raise ValueError(f"Flow UNet state keys differ: missing={missing} extra={extra}")
    mismatched = [
        key
        for key in source
        if tuple(source[key].shape) != tuple(updated[key].shape)
    ]
    if mismatched:
        raise ValueError(f"Flow UNet tensor shapes differ: {mismatched[:8]}")


def atomic_torch_save(payload: dict, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f"{output.name}.tmp.{os.getpid()}")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)


def export_checkpoint(source_path: Path, rl_path: Path, output_path: Path) -> dict:
    source_path = source_path.expanduser().resolve()
    rl_path = rl_path.expanduser().resolve()
    output_path = output_path.expanduser().resolve()
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite {output_path}")
    if output_path in (source_path, rl_path):
        raise ValueError("output must differ from both input checkpoints")

    source = torch.load(source_path, map_location="cpu", weights_only=False)
    missing = sorted(SOURCE_REQUIRED_KEYS.difference(source))
    if missing:
        raise ValueError(f"source checkpoint is missing keys: {missing}")
    rl = torch.load(rl_path, map_location="cpu", weights_only=False)
    if rl.get("format_version") != 2:
        raise ValueError("RL checkpoint format_version must be 2")
    if rl.get("action_distribution") != "tanh_squashed_normal":
        raise ValueError("unsupported RL action distribution")
    if "flow_unet" not in rl or "actor_logstd" not in rl:
        raise ValueError("RL checkpoint is missing policy state")
    if int(rl.get("source_epoch", -1)) != int(source["epoch"]):
        raise ValueError(
            f"source epoch mismatch: RL={rl.get('source_epoch')} "
            f"Flow={source['epoch']}"
        )
    validate_state_dict_contract(source["noise_pred_net"], rl["flow_unet"])

    source_sha = sha256_file(source_path)
    rl_sha = sha256_file(rl_path)
    exported = dict(source)
    exported["noise_pred_net"] = rl["flow_unet"]
    exported["flow_mjwarp_rl"] = {
        "format_version": 1,
        "source_checkpoint": str(source_path),
        "source_checkpoint_sha256": source_sha,
        "rl_checkpoint": str(rl_path),
        "rl_checkpoint_sha256": rl_sha,
        "rl_iter": int(rl["iter"]),
        "action_distribution": rl["action_distribution"],
        "actor_logstd": rl["actor_logstd"].detach().cpu(),
        "collision_contract": rl.get("collision_contract", {"variant": "original"}),
        "rl_args": dict(rl.get("args") or {}),
    }
    atomic_torch_save(exported, output_path)

    verified = torch.load(output_path, map_location="cpu", weights_only=False)
    if verified.get("flow_mjwarp_rl", {}).get("rl_checkpoint_sha256") != rl_sha:
        raise RuntimeError("exported checkpoint provenance verification failed")
    validate_state_dict_contract(verified["noise_pred_net"], rl["flow_unet"])
    return {
        "output": str(output_path),
        "output_sha256": sha256_file(output_path),
        "source_sha256": source_sha,
        "rl_sha256": rl_sha,
        "source_epoch": int(source["epoch"]),
        "rl_iter": int(rl["iter"]),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--rl-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = export_checkpoint(args.source, args.rl_checkpoint, args.output)
    for key, value in result.items():
        print(f"{key}={value}")


if __name__ == "__main__":
    main()
