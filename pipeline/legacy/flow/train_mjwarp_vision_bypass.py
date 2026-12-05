#!/usr/bin/env python3
"""Train an MJWarp-only bypass adapter that leaves the CPU path bit-identical.

Why this replaces train_mjwarp_vision_adapter.py
------------------------------------------------
The previous design fine-tuned the ResNet stem (``conv1/bn1/layer1``) to map MJWarp
images onto CPU features, with a "preservation" loss to keep CPU features stable.
Those layers are **shared by both observation paths**, so every MJWarp gain was paid
for with CPU risk -- and the preservation loss was measured on the same narrow
distribution it was trained on, so it certified nothing.

CPU strict over four suites then measured the real cost:

    libero_spatial   455/500 = 91.0%   (+1.6 pp)
    libero_object     33/500 =  6.6%   (-81.4 pp)   <-- destroyed
    libero_goal      461/500 = 92.2%   (+0.8 pp)

libero_object is the suite whose whole point is *object-type transfer*, so damage to
generic early features costs the most exactly there.

This trainer fixes the structural flaw rather than the hyperparameters:

  * the base vision encoder is **frozen and never written back**;
  * the correction lives in a **separate module applied only to MJWarp features**;
  * therefore the CPU path is bit-identical *by construction*, not by regularization.

That property is checkable in minutes (``verify_cpu_path_untouched``) instead of the
10-12 hour CPU strict sweep, and it cannot silently regress on an unseen suite.

Design
------
``MJWarpVisionBypass`` is a per-camera residual MLP over the 512-d ResNet18 feature:

    f_out = f_in + gate * mlp(f_in)

``gate`` starts at 0 and the last linear layer is zero-initialised, so an untrained
adapter is the exact identity. Cameras get separate parameters because the domain gap
is not symmetric -- MJWarp changes ~95% of agentview pixels and ~98% of wrist pixels.

Training data must span suites. ``--train_pairs`` and ``--val_pairs`` take disjoint
sets of pair files; validation is reported separately for **in-distribution** and
**held-out** tasks so out-of-distribution generalization is visible during training
rather than discovered afterwards by a four-suite sweep.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# 走到名为 `pipeline` 的那一层再插入，不数 dirname 层数——这些文件在 2026-09-04
# 的拆分里从 pipeline/ 下一层挪到了两层，写死的两层 dirname 就落在了
# pipeline/legacy/ 上，_modpath 从此找不到。
_p = os.path.abspath(__file__)
while os.path.basename(_p) != "pipeline" and _p != "/":
    _p = os.path.dirname(_p)
sys.path.insert(0, _p)
from _modpath import setup as _modpath_setup; _modpath_setup()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True,
                        help="source flow checkpoint; read only, never overwritten")
    parser.add_argument("--flow_root", default=None)
    parser.add_argument("--train_pairs", nargs="+", required=True,
                        help="pairs.h5 files used for training")
    parser.add_argument("--val_pairs", nargs="+", default=[],
                        help="pairs.h5 from tasks NOT in --train_pairs; this is the "
                             "only measurement that predicts CPU-strict behaviour")
    parser.add_argument("--output_checkpoint", required=True)
    parser.add_argument("--output_summary", default=None)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--hidden_dim", type=int, default=1024)
    parser.add_argument("--cosine_weight", type=float, default=1.0)
    parser.add_argument("--validation_fraction", type=float, default=0.2,
                        help="in-distribution holdout, split by demo group")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def build_bypass(feature_dim: int, hidden_dim: int, num_cameras: int = 2):
    import torch
    import torch.nn as nn

    class MJWarpVisionBypass(nn.Module):
        """Residual correction applied ONLY to MJWarp-derived features."""

        def __init__(self, feature_dim: int, hidden_dim: int, num_cameras: int):
            super().__init__()
            self.feature_dim = int(feature_dim)
            self.num_cameras = int(num_cameras)
            self.blocks = nn.ModuleList()
            for _ in range(self.num_cameras):
                last = nn.Linear(hidden_dim, feature_dim)
                nn.init.zeros_(last.weight)
                nn.init.zeros_(last.bias)
                self.blocks.append(nn.Sequential(
                    nn.LayerNorm(feature_dim),
                    nn.Linear(feature_dim, hidden_dim),
                    nn.GELU(),
                    last,
                ))
            # Per-camera gate initialised to ONE, not zero.
            #
            # Identity-at-init comes from the zero-initialised last Linear above, so
            # the gate does not also need to be zero -- and it must not be: with both
            # at zero the gradient vanishes in both directions (d/d(gate) is
            # proportional to the mlp output, which is 0; d/d(last layer) is
            # proportional to the gate, which is 0). That double zero-init silently
            # freezes the adapter at exact identity forever, which is precisely what
            # happened on the first training attempt: loss stuck at 0.017260 and
            # mse 0.008788 -> 0.008788 for 30 epochs.
            self.gate = nn.Parameter(torch.ones(self.num_cameras))

        def forward(self, features: "torch.Tensor") -> "torch.Tensor":
            """features: (B * num_cameras, feature_dim), camera-major per sample."""
            if features.dim() != 2 or features.shape[-1] != self.feature_dim:
                raise ValueError(
                    f"expected (B*{self.num_cameras}, {self.feature_dim}), "
                    f"got {tuple(features.shape)}")
            if features.shape[0] % self.num_cameras:
                raise ValueError(
                    f"batch {features.shape[0]} not divisible by "
                    f"{self.num_cameras} cameras")
            grouped = features.view(-1, self.num_cameras, self.feature_dim)
            outputs = []
            for camera in range(self.num_cameras):
                slice_ = grouped[:, camera]
                outputs.append(slice_ + self.gate[camera] * self.blocks[camera](slice_))
            return torch.stack(outputs, dim=1).reshape_as(features)

    return MJWarpVisionBypass(feature_dim, hidden_dim, num_cameras)


def feature_stats(predicted, target) -> dict:
    import torch
    import torch.nn.functional as F
    mse = F.mse_loss(predicted, target).item()
    cosine = F.cosine_similarity(predicted, target, dim=-1).mean().item()
    return {"mse": mse, "cosine": cosine}


def evaluate(encoder, bypass, data, indices, device, normalize_images_01,
             prepare_images, batch_size=16) -> dict:
    """Report MJWarp error before/after the bypass, and the CPU path unchanged."""
    import torch
    encoder.eval()
    if bypass is not None:
        bypass.eval()
    totals = {k: 0.0 for k in ("warp_mse_raw", "warp_cos_raw",
                               "warp_mse_adapted", "warp_cos_adapted")}
    count = 0
    with torch.no_grad():
        for start in range(0, indices.numel(), batch_size):
            batch = indices[start:start + batch_size]
            cpu_img = prepare_images(data["cpu_images"], batch, device,
                                     hflip=False,
                                     normalize_images_01=normalize_images_01)
            warp_img = prepare_images(data["mjwarp_images"], batch, device,
                                      hflip=True,
                                      normalize_images_01=normalize_images_01)
            target = encoder(cpu_img)
            raw = encoder(warp_img)
            adapted = bypass(raw) if bypass is not None else raw
            n = batch.numel()
            for key, value in (("warp_mse_raw", feature_stats(raw, target)["mse"]),
                               ("warp_cos_raw", feature_stats(raw, target)["cosine"]),
                               ("warp_mse_adapted", feature_stats(adapted, target)["mse"]),
                               ("warp_cos_adapted", feature_stats(adapted, target)["cosine"])):
                totals[key] += value * n
            count += n
    return {k: (v / count if count else float("nan")) for k, v in totals.items()}


def verify_cpu_path_untouched(encoder, encoder_state_before) -> dict:
    """The base encoder must be byte-identical after training.

    This is the whole point of the bypass design: the CPU observation path never
    sees the adapter, so if the encoder weights are unchanged then CPU-strict
    results are unchanged *by construction* and need not be re-measured.
    """
    import torch
    mismatches = []
    current = encoder.state_dict()
    for name, before in encoder_state_before.items():
        after = current[name]
        if not torch.equal(before.cpu(), after.cpu()):
            mismatches.append(name)
    return {
        "encoder_tensors_checked": len(encoder_state_before),
        "encoder_tensors_changed": len(mismatches),
        "changed_names": mismatches[:20],
        "cpu_path_bit_identical": not mismatches,
    }


def main() -> int:
    args = parse_args()
    os.environ.setdefault("MUJOCO_GL", "osmesa")
    flow_root = args.flow_root or os.environ.get("FLOW_REPO")
    if not flow_root:
        raise SystemExit("--flow_root or $FLOW_REPO is required")
    sys.path.insert(0, flow_root)
    sys.path.insert(0, os.path.join(flow_root, "examples"))

    import torch
    import torch.nn.functional as F

    from train_mjwarp_vision_adapter import (
        build_encoder, load_pairs, prepare_images, split_by_group,
    )
    from flow_mjwarp_frozen_eval import atomic_json_dump

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)

    train_data = load_pairs([Path(p) for p in args.train_pairs])
    held_out = load_pairs([Path(p) for p in args.val_pairs]) if args.val_pairs else None

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    normalize_images_01 = bool(
        dict(checkpoint.get("args") or {}).get("normalize_images_01", True))

    encoder = build_encoder(Path(flow_root), checkpoint).to(device)
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    encoder.eval()
    encoder_state_before = {k: v.detach().clone()
                            for k, v in encoder.state_dict().items()}

    with torch.no_grad():
        probe = prepare_images(train_data["cpu_images"],
                               torch.arange(1), device,
                               hflip=False, normalize_images_01=normalize_images_01)
        feature_dim = int(encoder(probe).shape[-1])

    bypass = build_bypass(feature_dim, args.hidden_dim).to(device)
    trainable = sum(p.numel() for p in bypass.parameters())
    print(f"feature_dim={feature_dim}  bypass params={trainable:,}")
    print(f"train pairs : {len(args.train_pairs)} files, "
          f"{train_data['cpu_images'].shape[0]} samples")
    if held_out is not None:
        print(f"held-out    : {len(args.val_pairs)} files, "
              f"{held_out['cpu_images'].shape[0]} samples  <- OOD generalization")

    # In-distribution split by demo group so frames from one demo cannot leak.
    train_idx, val_idx, val_groups = split_by_group(
        train_data["group_ids"], args.validation_fraction, args.seed)
    print(f"in-dist split: train={train_idx.numel()} val={val_idx.numel()} "
          f"(held-out demo groups {val_groups})")

    optimizer = torch.optim.AdamW(bypass.parameters(), lr=args.learning_rate,
                                  weight_decay=args.weight_decay)
    history, best_score, best_state = [], float("inf"), None

    for epoch in range(args.epochs):
        bypass.train()
        perm = train_idx[torch.randperm(train_idx.numel())]
        running, seen = 0.0, 0
        for start in range(0, perm.numel(), args.batch_size):
            batch = perm[start:start + args.batch_size]
            with torch.no_grad():
                cpu_img = prepare_images(train_data["cpu_images"], batch, device,
                                         hflip=False,
                                         normalize_images_01=normalize_images_01)
                warp_img = prepare_images(train_data["mjwarp_images"], batch, device,
                                          hflip=True,
                                          normalize_images_01=normalize_images_01)
                target = encoder(cpu_img)
                raw = encoder(warp_img)
            adapted = bypass(raw)
            loss = F.mse_loss(adapted, target)
            if args.cosine_weight:
                loss = loss + args.cosine_weight * (
                    1.0 - F.cosine_similarity(adapted, target, dim=-1).mean())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            running += loss.item() * batch.numel()
            seen += batch.numel()

        in_dist = evaluate(encoder, bypass, train_data, val_idx, device,
                           normalize_images_01, prepare_images)
        record = {"epoch": epoch, "train_loss": running / max(1, seen),
                  "in_distribution": in_dist}
        if held_out is not None:
            ood_idx = torch.arange(held_out["cpu_images"].shape[0])
            record["held_out"] = evaluate(encoder, bypass, held_out, ood_idx, device,
                                          normalize_images_01, prepare_images)
        history.append(record)

        # Model selection is driven by HELD-OUT error when available. Selecting on
        # in-distribution error is exactly how the previous adapter passed its own
        # gate while destroying libero_object.
        score = (record.get("held_out") or in_dist)["warp_mse_adapted"]
        if score < best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone()
                          for k, v in bypass.state_dict().items()}

        line = (f"epoch {epoch:>3}  loss={record['train_loss']:.6f}  "
                f"in-dist mse {in_dist['warp_mse_raw']:.6f}->"
                f"{in_dist['warp_mse_adapted']:.6f}")
        if "held_out" in record:
            h = record["held_out"]
            line += (f"  | OOD mse {h['warp_mse_raw']:.6f}->"
                     f"{h['warp_mse_adapted']:.6f} cos {h['warp_cos_adapted']:.4f}")
        print(line)

    bypass.load_state_dict(best_state)
    integrity = verify_cpu_path_untouched(encoder, encoder_state_before)
    print("\nCPU path integrity:")
    for key, value in integrity.items():
        print(f"  {key}: {value}")
    if not integrity["cpu_path_bit_identical"]:
        raise SystemExit("FATAL: base encoder was modified; the bypass contract is "
                         "broken and CPU strict would have to be re-measured")

    derived = dict(checkpoint)
    # The correction is stored under its own key. `vision_encoder` is passed through
    # untouched, which is what makes the CPU path provably unchanged.
    derived["mjwarp_vision_bypass"] = best_state
    derived["mjwarp_vision_bypass_meta"] = {
        "feature_dim": feature_dim,
        "hidden_dim": args.hidden_dim,
        "num_cameras": 2,
        "applies_to": "observation_backend=mjwarp only",
        "source_checkpoint": os.path.abspath(args.checkpoint),
        "train_pairs": [os.path.abspath(p) for p in args.train_pairs],
        "held_out_pairs": [os.path.abspath(p) for p in args.val_pairs],
        "selection_metric": "held_out warp_mse_adapted" if args.val_pairs
                            else "in_distribution warp_mse_adapted",
    }
    out = Path(args.output_checkpoint)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(derived, out)
    print(f"\ncheckpoint -> {out}")

    summary = {
        "output_checkpoint": str(out),
        "source_checkpoint": os.path.abspath(args.checkpoint),
        "feature_dim": feature_dim,
        "bypass_parameters": trainable,
        "epochs": args.epochs,
        "best_score": best_score,
        "cpu_path_integrity": integrity,
        "history": history,
        "final": history[-1] if history else None,
    }
    atomic_json_dump(summary, Path(args.output_summary or
                                   str(out) + ".summary.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
