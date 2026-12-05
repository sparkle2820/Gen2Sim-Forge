#!/usr/bin/env python3
"""Distill CPU-rendered Flow vision features from paired MJWarp images.

The source checkpoint is never modified.  A derived checkpoint is written with
only its ResNet vision encoder replaced; text and Flow weights stay byte-for-byte
equivalent at the state-dict level.  CPU-image feature preservation is included
in the loss so adaptation cannot silently optimize only the MJWarp domain.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
# 走到名为 `pipeline` 的那一层再插入，不数 dirname 层数——这些文件在 2026-09-04
# 的拆分里从 pipeline/ 下一层挪到了两层，写死的两层 dirname 就落在了
# pipeline/legacy/ 上，_modpath 从此找不到。
_p = os.path.abspath(__file__)
while os.path.basename(_p) != "pipeline" and _p != "/":
    _p = os.path.dirname(_p)
sys.path.insert(0, _p)
from _modpath import setup as _modpath_setup; _modpath_setup()
from flow_mjwarp_frozen_eval import atomic_json_dump, sha256_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flow_root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--pairs", nargs="+", required=True)
    parser.add_argument("--output_checkpoint", required=True)
    parser.add_argument("--output_summary")
    parser.add_argument(
        "--train_scope", choices=("stem", "early", "all"), default="stem"
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--preserve_weight", type=float, default=1.0)
    parser.add_argument("--cosine_weight", type=float, default=0.1)
    parser.add_argument("--validation_fraction", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def load_pairs(paths: list[Path]) -> dict[str, torch.Tensor]:
    cpu_images = []
    warp_images = []
    group_ids = []
    provenance = []
    group_offset = 0
    for path in paths:
        with h5py.File(path, "r") as handle:
            cpu = np.asarray(handle["cpu_images"], dtype=np.uint8)
            warp = np.asarray(handle["mjwarp_images"], dtype=np.uint8)
            demos = np.asarray(handle["demo_ids"], dtype=np.int64)
            if (
                cpu.shape != warp.shape
                or cpu.ndim != 5
                or cpu.shape[1:] != (2, 256, 256, 3)
            ):
                raise ValueError(
                    f"invalid paired image shapes in {path}: {cpu.shape}, {warp.shape}"
                )
            if len(demos) != len(cpu):
                raise ValueError(f"demo id count mismatch in {path}")
            unique = sorted(np.unique(demos).tolist())
            mapping = {demo: group_offset + index for index, demo in enumerate(unique)}
            groups = np.asarray([mapping[int(value)] for value in demos], dtype=np.int64)
            group_offset += len(unique)
            cpu_images.append(cpu)
            warp_images.append(warp)
            group_ids.append(groups)
            provenance.append(
                {
                    "path": str(path),
                    "sha256": sha256_file(path),
                    "samples": len(cpu),
                    "model_xml_sha256": str(
                        handle.attrs.get("model_xml_sha256", "")
                    ),
                }
            )
    return {
        "cpu_images": torch.from_numpy(np.concatenate(cpu_images)),
        "mjwarp_images": torch.from_numpy(np.concatenate(warp_images)),
        "group_ids": torch.from_numpy(np.concatenate(group_ids)),
        "provenance": provenance,
    }


def split_by_group(group_ids: torch.Tensor, fraction: float, seed: int):
    groups = torch.unique(group_ids).cpu().numpy()
    if len(groups) < 2:
        raise ValueError("at least two source demo groups are required")
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    validation_count = min(
        len(groups) - 1, max(1, int(math.ceil(len(groups) * fraction)))
    )
    validation_groups = torch.as_tensor(groups[:validation_count])
    validation_mask = torch.isin(group_ids, validation_groups)
    validation = torch.nonzero(validation_mask, as_tuple=False).flatten()
    training = torch.nonzero(~validation_mask, as_tuple=False).flatten()
    if not len(training) or not len(validation):
        raise RuntimeError("grouped train/validation split is empty")
    return training, validation, sorted(int(value) for value in groups[:validation_count])


def build_encoder(flow_root: Path, checkpoint: dict):
    models = flow_root / "external" / "models"
    if not (models / "resnet.py").is_file():
        raise FileNotFoundError(f"invalid flow root: {flow_root}")
    sys.path.insert(0, str(models))
    from resnet import get_resnet, replace_bn_with_gn

    encoder = replace_bn_with_gn(get_resnet("resnet18"))
    encoder.load_state_dict(checkpoint["vision_encoder"], strict=True)
    return encoder


def set_train_scope(encoder, scope: str) -> list[str]:
    prefixes = {
        "stem": ("conv1.", "bn1."),
        "early": ("conv1.", "bn1.", "layer1."),
        "all": ("",),
    }[scope]
    trainable = []
    for name, parameter in encoder.named_parameters():
        enabled = any(name.startswith(prefix) for prefix in prefixes)
        parameter.requires_grad_(enabled)
        if enabled:
            trainable.append(name)
    if not trainable:
        raise RuntimeError(f"train_scope={scope} selected no parameters")
    return trainable


def prepare_images(
    images: torch.Tensor,
    indices: torch.Tensor,
    device: torch.device,
    *,
    hflip: bool,
    normalize_images_01: bool,
) -> torch.Tensor:
    selected = images.index_select(0, indices.cpu()).to(device, non_blocking=True)
    selected = selected.permute(0, 1, 4, 2, 3).reshape(-1, 3, 256, 256)
    selected = selected.float()
    if hflip:
        selected = torch.flip(selected, dims=(-1,))
    if normalize_images_01:
        selected = selected / 255.0
    return selected


def feature_metrics(student, teacher, data, indices, device, normalize_images_01):
    totals = {
        "samples": 0,
        "warp_mse": 0.0,
        "warp_cosine": 0.0,
        "cpu_mse": 0.0,
        "cpu_cosine": 0.0,
    }
    batch_size = 16
    student.eval()
    teacher.eval()
    with torch.inference_mode():
        for start in range(0, len(indices), batch_size):
            batch = indices[start : start + batch_size]
            cpu = prepare_images(
                data["cpu_images"],
                batch,
                device,
                hflip=False,
                normalize_images_01=normalize_images_01,
            )
            warp = prepare_images(
                data["mjwarp_images"],
                batch,
                device,
                hflip=True,
                normalize_images_01=normalize_images_01,
            )
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                target = teacher(cpu).float()
                warp_feature = student(warp).float()
                cpu_feature = student(cpu).float()
            count = len(target)
            totals["samples"] += count
            totals["warp_mse"] += F.mse_loss(
                warp_feature, target, reduction="sum"
            ).item()
            totals["cpu_mse"] += F.mse_loss(
                cpu_feature, target, reduction="sum"
            ).item()
            totals["warp_cosine"] += F.cosine_similarity(
                warp_feature, target
            ).sum().item()
            totals["cpu_cosine"] += F.cosine_similarity(
                cpu_feature, target
            ).sum().item()
    samples = totals.pop("samples")
    features = samples * 512
    return {
        "camera_samples": samples,
        "warp_feature_mse": totals["warp_mse"] / features,
        "warp_feature_cosine": totals["warp_cosine"] / samples,
        "cpu_preservation_mse": totals["cpu_mse"] / features,
        "cpu_preservation_cosine": totals["cpu_cosine"] / samples,
    }


def main() -> None:
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0:
        raise ValueError("epochs, batch size, and learning rate must be positive")
    if args.weight_decay < 0 or args.preserve_weight < 0 or args.cosine_weight < 0:
        raise ValueError("loss and optimizer weights must be nonnegative")
    if not 0 < args.validation_fraction < 1:
        raise ValueError("validation_fraction must be in (0, 1)")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("vision adaptation requires CUDA")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_device(device)

    flow_root = Path(args.flow_root).expanduser().resolve()
    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    pair_paths = [Path(value).expanduser().resolve() for value in args.pairs]
    output_checkpoint = Path(args.output_checkpoint).expanduser().resolve()
    output_summary = (
        Path(args.output_summary).expanduser().resolve()
        if args.output_summary
        else output_checkpoint.with_suffix(output_checkpoint.suffix + ".summary.json")
    )
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    for path in pair_paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    if output_checkpoint.exists():
        raise FileExistsError(output_checkpoint)
    if output_summary.exists():
        raise FileExistsError(output_summary)
    output_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    output_summary.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    saved_args = dict(checkpoint.get("args") or {})
    normalize_images_01 = bool(saved_args.get("normalize_images_01", False))
    data = load_pairs(pair_paths)
    training_indices, validation_indices, validation_groups = split_by_group(
        data["group_ids"], args.validation_fraction, args.seed
    )

    teacher = build_encoder(flow_root, checkpoint).to(device).eval()
    student = copy.deepcopy(teacher).to(device)
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    trainable_names = set_train_scope(student, args.train_scope)
    trainable_parameters = [
        parameter for parameter in student.parameters() if parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    baseline = feature_metrics(
        student,
        teacher,
        data,
        validation_indices,
        device,
        normalize_images_01,
    )
    best_score = float("inf")
    best_epoch = None
    best_state = None
    history = []
    generator = torch.Generator().manual_seed(args.seed)
    for epoch in range(1, args.epochs + 1):
        order = training_indices[
            torch.randperm(len(training_indices), generator=generator)
        ]
        student.train()
        running = 0.0
        batches = 0
        for start in range(0, len(order), args.batch_size):
            indices = order[start : start + args.batch_size]
            cpu = prepare_images(
                data["cpu_images"],
                indices,
                device,
                hflip=False,
                normalize_images_01=normalize_images_01,
            )
            warp = prepare_images(
                data["mjwarp_images"],
                indices,
                device,
                hflip=True,
                normalize_images_01=normalize_images_01,
            )
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad(), torch.autocast(
                device_type="cuda", dtype=torch.bfloat16
            ):
                target = teacher(cpu).float()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                warp_feature = student(warp).float()
                cpu_feature = student(cpu).float()
            target_scale = target.square().mean().sqrt().clamp_min(1e-6)
            adaptation = F.mse_loss(
                warp_feature / target_scale, target / target_scale
            )
            preservation = F.mse_loss(
                cpu_feature / target_scale, target / target_scale
            )
            cosine = 1.0 - F.cosine_similarity(warp_feature, target).mean()
            loss = (
                adaptation
                + args.preserve_weight * preservation
                + args.cosine_weight * cosine
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_parameters, 1.0)
            optimizer.step()
            running += float(loss.item())
            batches += 1

        validation = feature_metrics(
            student,
            teacher,
            data,
            validation_indices,
            device,
            normalize_images_01,
        )
        score = validation["warp_feature_mse"] + args.preserve_weight * validation[
            "cpu_preservation_mse"
        ]
        record = {
            "epoch": epoch,
            "training_loss": running / max(batches, 1),
            "validation_score": score,
            **validation,
        }
        history.append(record)
        print(json.dumps(record, sort_keys=True), flush=True)
        if score < best_score:
            best_score = score
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in student.state_dict().items()
            }

    if best_state is None:
        raise RuntimeError("training produced no checkpoint state")
    student.load_state_dict(best_state, strict=True)
    final_validation = feature_metrics(
        student,
        teacher,
        data,
        validation_indices,
        device,
        normalize_images_01,
    )

    derived = copy.deepcopy(checkpoint)
    derived["vision_encoder"] = best_state
    derived["mjwarp_vision_adaptation"] = {
        "format_version": 1,
        "source_checkpoint": str(checkpoint_path),
        "source_checkpoint_sha256": sha256_file(checkpoint_path),
        "pair_artifacts": data["provenance"],
        "train_scope": args.train_scope,
        "best_epoch": best_epoch,
        "baseline_validation": baseline,
        "adapted_validation": final_validation,
        "cpu_preservation_required": True,
        "promotion_status": "experimental_not_promoted",
    }
    temporary = output_checkpoint.with_name(
        output_checkpoint.name + f".tmp.{os.getpid()}"
    )
    torch.save(derived, temporary)
    os.replace(temporary, output_checkpoint)

    payload = {
        "format_version": 1,
        "purpose": "mjwarp_to_cpu_vision_feature_distillation",
        "source_checkpoint": str(checkpoint_path),
        "source_checkpoint_sha256": sha256_file(checkpoint_path),
        "output_checkpoint": str(output_checkpoint),
        "output_checkpoint_sha256": sha256_file(output_checkpoint),
        "source_epoch": int(checkpoint.get("epoch", -1)),
        "pair_artifacts": data["provenance"],
        "image_samples": int(len(data["cpu_images"])),
        "training_samples": int(len(training_indices)),
        "validation_samples": int(len(validation_indices)),
        "validation_groups": validation_groups,
        "normalize_images_01": normalize_images_01,
        "mjwarp_policy_transform": "hflip",
        "train_scope": args.train_scope,
        "trainable_parameter_names": trainable_names,
        "epochs": args.epochs,
        "best_epoch": best_epoch,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "preserve_weight": args.preserve_weight,
        "cosine_weight": args.cosine_weight,
        "baseline_validation": baseline,
        "adapted_validation": final_validation,
        "history": history,
        "promotion_status": "experimental_not_promoted",
        "required_next_gates": [
            "load_contract",
            "CPU_MuJoCo_frozen_success",
            "MJWarp_frozen_success",
            "four_suite_CPU_strict_before_public_promotion",
        ],
    }
    atomic_json_dump(payload, output_summary)
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
