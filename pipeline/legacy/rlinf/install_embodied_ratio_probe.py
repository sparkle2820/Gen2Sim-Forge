#!/usr/bin/env python3
"""Install/check the first-micro-batch ratio probe on RLinf's embodied path.

The first probe was inserted into ``FSDPActor.training_step``.  TurboVLA uses
``EmbodiedFSDPActor.run_training -> train_micro_batch`` instead, so a complete
one-step run emitted zero probe lines even though the patched file's md5 was in
the run header.  This installer makes the execution-path requirement
executable: ``--check`` fails unless the marker and its call-site flag both
live inside ``EmbodiedFSDPActor``.
"""
from __future__ import annotations

import argparse
import ast
import io
import os
import shutil
import sys


MARKER = "[first-mbs-ratio-embodied]"
TRAJECTORY_MARKER = "[ratio-trajectory-embodied]"
DEAD_MARKER = "[first-mbs-ratio]"


def method_source(source: str, tree: ast.AST, cls_name: str, method: str) -> str:
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == cls_name:
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                        and child.name == method:
                    return ast.get_source_segment(source, child) or ""
    raise ValueError(f"missing {cls_name}.{method}")


def check_source(source: str) -> None:
    tree = ast.parse(source)
    run = method_source(source, tree, "EmbodiedFSDPActor", "run_training")
    micro = method_source(source, tree, "EmbodiedFSDPActor", "train_micro_batch")
    problems = []
    if MARKER not in micro:
        problems.append("marker is not in EmbodiedFSDPActor.train_micro_batch")
    if "probe_first=" not in run:
        problems.append("EmbodiedFSDPActor.run_training never passes probe_first")
    if "probe_first: bool = False" not in micro:
        problems.append("train_micro_batch has no fail-closed probe flag")
    if TRAJECTORY_MARKER not in micro:
        problems.append("run-internal ratio trajectory marker is missing")
    if "probe_position=" not in run:
        problems.append("run_training never passes a trajectory position")
    if "probe_position: tuple[int, int, int, int] | None = None" not in micro:
        problems.append("train_micro_batch has no fail-closed trajectory position")
    if DEAD_MARKER in source:
        problems.append("dead FSDPActor probe is still present and ambiguous")
    if problems:
        raise ValueError("; ".join(problems))


def remove_dead_probe(source: str) -> str:
    start_token = "            # --- first-micro-batch ratio 探针"
    start = source.find(start_token)
    if start < 0:
        return source
    end_token = "                      flush=True)\n\n"
    end = source.find(end_token, start)
    if end < 0:
        raise ValueError("found dead-probe start but not its end")
    return source[:start] + source[end + len(end_token):]


def install(source: str) -> str:
    if MARKER not in source:
        source = remove_dead_probe(source)

        replacements = [
            (
                "        for _ in range(update_epoch):\n",
                "        for update_idx in range(update_epoch):\n",
            ),
            (
                "            for train_global_batch in rollout_dataloader_iter:\n",
                "            for global_batch_idx, train_global_batch in "
                "enumerate(rollout_dataloader_iter):\n",
            ),
            (
                "                        is_last=(idx + 1) == self.gradient_accumulation,\n"
                "                    )\n",
                "                        is_last=(idx + 1) == self.gradient_accumulation,\n"
                "                        probe_first=(update_idx == 0 and "
                "global_batch_idx == 0 and idx == 0),\n"
                "                    )\n",
            ),
            (
                "        *,\n        is_last: bool,\n    ) -> None:\n",
                "        *,\n        is_last: bool,\n        probe_first: bool = False,\n"
                "    ) -> None:\n",
            ),
            (
                "        loss, metrics_data = policy_loss(**loss_kwargs)\n"
                "        entropy_loss = torch.tensor(",
                "        loss, metrics_data = policy_loss(**loss_kwargs)\n"
                "        if probe_first:\n"
                "            ratio = metrics_data.get(\"actor/ratio\")\n"
                "            approx_kl = metrics_data.get(\"actor/approx_kl\")\n"
                f"            print(f\"{MARKER} rank={{self._rank}} \"\n"
                "                  f\"ratio={float(ratio) if ratio is not None else float('nan'):.6f} \"\n"
                "                  f\"approx_kl={float(approx_kl) if approx_kl is not None else float('nan'):.6f}\",\n"
                "                  flush=True)\n"
                "        entropy_loss = torch.tensor(",
            ),
        ]
        for old, new in replacements:
            count = source.count(old)
            if count != 1:
                raise ValueError(f"patch anchor count {count}, expected 1: {old[:70]!r}")
            source = source.replace(old, new, 1)

    if TRAJECTORY_MARKER not in source:
        upgrades = [
            (
                "                        probe_first=(update_idx == 0 and global_batch_idx == 0 and idx == 0),\n"
                "                    )\n",
                "                        probe_first=(update_idx == 0 and global_batch_idx == 0 and idx == 0),\n"
                "                        probe_position=(update_idx, global_batch_idx, idx,\n"
                "                                        rollout_size // batch_size_per_rank),\n"
                "                    )\n",
            ),
            (
                "        probe_first: bool = False,\n    ) -> None:\n",
                "        probe_first: bool = False,\n"
                "        probe_position: tuple[int, int, int, int] | None = None,\n"
                "    ) -> None:\n",
            ),
            (
                "                  flush=True)\n"
                "        entropy_loss = torch.tensor(",
                "                  flush=True)\n"
                "        if probe_position is not None:\n"
                "            update_idx, global_batch_idx, micro_idx, batch_count = probe_position\n"
                "            selected = (update_idx == 0 and\n"
                "                        (global_batch_idx % 16 == 0 or\n"
                "                         global_batch_idx + 1 == batch_count))\n"
                "            if selected:\n"
                "                ratio = metrics_data.get(\"actor/ratio\")\n"
                "                ratio_abs = metrics_data.get(\"actor/ratio_abs\")\n"
                "                approx_kl = metrics_data.get(\"actor/approx_kl\")\n"
                "                valid = int(loss_mask.sum().item()) if loss_mask is not None else -1\n"
                f"                print(f\"{TRAJECTORY_MARKER} rank={{self._rank}} \"\n"
                "                      f\"global_batch={global_batch_idx}/{batch_count} micro={micro_idx} \"\n"
                "                      f\"valid={valid} ratio={float(ratio):.6f} \"\n"
                "                      f\"ratio_abs={float(ratio_abs):.6f} \"\n"
                "                      f\"approx_kl={float(approx_kl):.6f}\", flush=True)\n"
                "        entropy_loss = torch.tensor(",
            ),
        ]
        for old, new in upgrades:
            count = source.count(old)
            if count != 1:
                raise ValueError(f"upgrade anchor count {count}, expected 1: {old[:70]!r}")
            source = source.replace(old, new, 1)
    check_source(source)
    return source


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("target")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    source = io.open(args.target, encoding="utf-8").read()
    if args.check:
        check_source(source)
        print("PASS: embodied ratio probe is on the executed path")
        return 0

    updated = install(source)
    if updated != source:
        backup = args.target + ".bak_ratio_wrongpath"
        if not os.path.exists(backup):
            shutil.copy2(args.target, backup)
        io.open(args.target, "w", encoding="utf-8").write(updated)
    check_source(io.open(args.target, encoding="utf-8").read())
    print("PASS: installed embodied ratio probe")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (SyntaxError, ValueError) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        sys.exit(1)
