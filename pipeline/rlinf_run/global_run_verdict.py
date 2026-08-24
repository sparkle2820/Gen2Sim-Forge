#!/usr/bin/env python3
"""Classify a global RLinf run without letting missing tail markers hide crashes."""
from __future__ import annotations

import argparse
from pathlib import Path


REQUIRED_MARKERS = (
    ("[global-gae] registry override installed", "GLOBAL_GAE_NOT_INSTALLED"),
    ("explicit optimizer roles", "OPTIMIZER_ROLES_NOT_INSTALLED"),
    ("[global-gae] taskwise fp32 GAE active", "TASKWISE_GAE_NOT_EXECUTED"),
    ("critic/lr", "CRITIC_LR_NOT_OBSERVED"),
    ("mujoco_warp", "MJWARP_NOT_OBSERVED"),
)


def classify_run(text: str, *, rc: int, steps: int, budget: int) -> str:
    if rc != 0:
        return "RUNTIME_ERROR"
    if steps < budget:
        return "STOPPED_EARLY"
    if "OffScreenRenderEnv" in text or "SubprocVectorEnv" in text:
        return "CPU_FALLBACK"
    for marker, verdict in REQUIRED_MARKERS:
        if marker not in text:
            return verdict
    return "COMPLETED"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("log")
    parser.add_argument("--rc", type=int, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--budget", type=int, required=True)
    args = parser.parse_args()
    text = Path(args.log).read_text(errors="replace")
    print(classify_run(text, rc=args.rc, steps=args.steps, budget=args.budget))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
