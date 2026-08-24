#!/usr/bin/env python3
"""Install/check valid-only PPO diagnostics on RLinf's embodied actor path.

RLinf's zero-mask fast path returns zeros for ``actor/ratio`` and related
diagnostics. ``EmbodiedFSDPActor.run_training`` then averages every
micro-batch, including those placeholders. With ``micro_batch_size == 1`` this
makes the displayed ratio equal approximately

    fraction(valid samples) * mean(ratio | valid)

rather than a probability ratio.  Keep the upstream metric for historical
comparability as ``*_all_mbs`` and publish ``*_valid`` by dividing by the
globally reduced valid-micro-batch fraction.  The patch refuses any other
micro-batch size because the algebra would no longer be exact.
"""
from __future__ import annotations

import argparse
import ast
import io
import os
import shutil
import sys


MARKER = "metric-validity-v1"


def _method_span(source: str, cls_name: str, method_name: str) -> tuple[int, int]:
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == cls_name:
            for child in node.body:
                if (isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
                        and child.name == method_name):
                    return offsets[child.lineno - 1], offsets[child.end_lineno]
    raise ValueError(f"missing {cls_name}.{method_name}")


def _method_source(source: str) -> str:
    start, end = _method_span(source, "EmbodiedFSDPActor", "run_training")
    return source[start:end]


def check_source(source: str) -> None:
    method = _method_source(source)
    required = (
        MARKER,
        "metric_valid_fraction",
        'f"{key}_all_mbs"',
        'f"{key}_valid"',
        'self.cfg.actor.micro_batch_size) != 1',
    )
    missing = [item for item in required if item not in method]
    if missing:
        raise ValueError(
            "EmbodiedFSDPActor.run_training lacks valid-only metric fix: "
            + ", ".join(missing))


def install(source: str) -> str:
    if MARKER in _method_source(source):
        check_source(source)
        return source

    start, end = _method_span(source, "EmbodiedFSDPActor", "run_training")
    method = source[start:end]
    count_anchor = (
        '        rollout_size = self.rollout_batch["prev_logprobs"].size(0)\n'
        "        batch_size_per_rank = self.cfg.actor.global_batch_size // self._world_size\n"
    )
    count_block = (
        '        rollout_size = self.rollout_batch["prev_logprobs"].size(0)\n'
        f"        # {MARKER}: zero-mask fast-path metrics are placeholders.\n"
        "        if int(self.cfg.actor.micro_batch_size) != 1:\n"
        "            raise ValueError(\n"
        '                "valid-only embodied PPO metrics require micro_batch_size == 1; "\n'
        '                "a larger micro-batch needs token-count weighting")\n'
        '        metric_loss_mask = self.rollout_batch.get("loss_mask", None)\n'
        "        if metric_loss_mask is None:\n"
        "            metric_valid_local = rollout_size\n"
        "        else:\n"
        "            metric_valid_local = int(\n"
        "                metric_loss_mask.reshape(rollout_size, -1).any(dim=1).sum().item())\n"
        "        metric_validity = torch.tensor(\n"
        "            [float(metric_valid_local), float(rollout_size)],\n"
        "            device=self.device, dtype=torch.float64)\n"
        "        torch.distributed.all_reduce(\n"
        "            metric_validity, op=torch.distributed.ReduceOp.SUM)\n"
        "        metric_valid_fraction = float(\n"
        "            (metric_validity[0] / metric_validity[1]).item())\n"
        "        batch_size_per_rank = self.cfg.actor.global_batch_size // self._world_size\n"
    )
    if method.count(count_anchor) != 1:
        raise ValueError(
            f"valid-count anchor occurs {method.count(count_anchor)} times, expected 1")
    method = method.replace(count_anchor, count_block, 1)

    aggregate_anchor = (
        "        mean_metric_dict = all_reduce_dict(\n"
        "            mean_metric_dict, op=torch.distributed.ReduceOp.AVG\n"
        "        )\n"
        "        if explained_variance_stats:\n"
    )
    aggregate_block = (
        "        mean_metric_dict = all_reduce_dict(\n"
        "            mean_metric_dict, op=torch.distributed.ReduceOp.AVG\n"
        "        )\n"
        "        valid_only_keys = (\n"
        '            "actor/ratio", "actor/ratio_abs", "actor/clipped_ratio",\n'
        '            "actor/dual_cliped_ratio", "actor/approx_kl",\n'
        '            "actor/clip_fraction", "actor/approx_kl_norm",\n'
        '            "actor/clip_fraction_norm",\n'
        "        )\n"
        "        for key in valid_only_keys:\n"
        "            if key in mean_metric_dict:\n"
        '                mean_metric_dict[f"{key}_all_mbs"] = mean_metric_dict[key]\n'
        '                mean_metric_dict[f"{key}_valid"] = (\n'
        "                    mean_metric_dict[key] / metric_valid_fraction\n"
        "                    if metric_valid_fraction > 0.0 else float(\"nan\"))\n"
        '        mean_metric_dict["actor/metric_valid_fraction"] = metric_valid_fraction\n'
        "        if explained_variance_stats:\n"
    )
    if method.count(aggregate_anchor) != 1:
        raise ValueError(
            f"aggregation anchor occurs {method.count(aggregate_anchor)} times, expected 1")
    method = method.replace(aggregate_anchor, aggregate_block, 1)
    updated = source[:start] + method + source[end:]
    check_source(updated)
    return updated


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("target")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    source = io.open(args.target, encoding="utf-8").read()
    if args.check:
        check_source(source)
        print("PASS: embodied valid-only PPO metrics are installed")
        return 0
    updated = install(source)
    if updated != source:
        backup = args.target + ".bak_metric_validity"
        if not os.path.exists(backup):
            shutil.copy2(args.target, backup)
        with io.open(args.target, "w", encoding="utf-8") as fh:
            fh.write(updated)
    check_source(io.open(args.target, encoding="utf-8").read())
    print("PASS: installed embodied valid-only PPO metrics")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (SyntaxError, ValueError) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        sys.exit(1)
