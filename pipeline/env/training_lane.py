#!/usr/bin/env python3
"""Which lane produced this number, and a gate that refuses to mix the two.

The requirement is one sentence: **"当前 CPU schema 只能作为参考通道，不能直接
写成 GPU scale-up 结果"** -- a reference-lane number must not be reported as a
scale-up result.

Nothing enforced that. The distinction was already being DETECTED --
`run_residual.sh` greps the log for `OffScreenRenderEnv|SubprocVectorEnv` (CPU
fallback) and for `mujoco_warp` -- but only as an exit code. The run's *result*
carried no trace of which lane produced it, so once the numbers were out of the
shell they were indistinguishable, and both lanes emit the same metric keys
(`actor/approx_kl_norm`, `success_once`, ...). Two runs, one table, no marker.

That is the same shape as every other defect this pipeline has paid for: the
check existed, printed, and gated nothing.

## The two lanes

    reference   official recipe, algorithm, scheduling and checkpoint semantics.
                RLinf's own CPU LIBERO. Comparable with upstream, and that is
                its whole job.
    scale       MJWarp GPU env, Torch adapter, device-resident chunk data.
                The only lane whose throughput and scale numbers mean anything
                about scaling.

## Lane is read from the log, not declared

A declared lane is a claim someone can get wrong -- and the specific way it goes
wrong is silent: a run *intended* as scale that fell back to CPU LIBERO still
completes, still reports clean curves, and would carry `lane: scale` because
that is what the launcher meant. The log says what actually loaded.

⚠️ **Ambiguous logs raise.** A log with neither marker is not "probably
reference"; it is a log we cannot classify, and guessing would put an unlabelled
number into exactly the table this module exists to protect.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

REFERENCE = "reference"
SCALE = "scale"
LANES = (REFERENCE, SCALE)

# Markers, and what each proves. Both are needed: `mujoco_warp` appearing only
# proves the module loaded, and the CPU fallback markers appear in a run that
# ALSO imported mujoco_warp before falling back -- which is precisely the case
# `run_residual.sh` exit 6 was written for.
CPU_FALLBACK = re.compile(r"OffScreenRenderEnv|SubprocVectorEnv")
MJWARP_LOADED = re.compile(r"mujoco_warp")


def lane_from_log(path: str) -> str:
    """`reference` or `scale`, from what the log shows actually loaded.

    Raises on an unclassifiable log rather than defaulting. The default would be
    wrong in the dangerous direction exactly when it matters -- a truncated log
    from a crashed scale run has no markers, and calling it `reference` would
    quietly downgrade a result instead of flagging that we do not know.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    text = open(path, errors="ignore").read()
    fell_back = bool(CPU_FALLBACK.search(text))
    warp = bool(MJWARP_LOADED.search(text))
    if fell_back:
        return REFERENCE
    if warp:
        return SCALE
    raise ValueError(
        f"{path}: neither a CPU-fallback marker nor `mujoco_warp` appears. The "
        f"lane cannot be determined, and an unlabelled number is the thing this "
        f"module exists to keep out of a scale-up table. Check the log is "
        f"complete before recording a result from it.")


def metrics_from_tensorboard(event_dir_or_file: str,
                             keep: Optional[List[str]] = None) -> Dict[str, float]:
    """Last value of each scalar, from RLinf's TensorBoard event file.

    ## Why not parse the text log

    Because the text log truncates. RLinf prints metrics in a box-drawing table
    of fixed-width `│key=value│` cells, and a value too wide for its cell is cut
    with an ellipsis:

        │actor/actor/sync_model_to_rollout=1.2…  │

    Measured on one real run: **80 truncated values**. Stripping the ellipsis
    and parsing `1.2` would be a silently wrong number, which is the one thing
    this pipeline cannot afford. The truncation is a property of the cell width,
    so no key is safe from it a priori.

    The event file is the same data before formatting: verified on a real run,
    50 scalar tags, full step series, no truncation.

    ⚠️ Requires `tensorboard`, which lives in the training env (`rlinf-train`)
    and not in the analysis env. **If it is missing this raises** rather than
    falling back to the text table -- a fallback would silently swap the
    authoritative source for the lossy one exactly when nobody is watching.
    """
    try:
        from tensorboard.backend.event_processing.event_accumulator import (
            EventAccumulator,
        )
    except ImportError as exc:                                     # noqa: BLE001
        raise RuntimeError(
            "tensorboard is required to read run metrics. Refusing to fall back "
            "to parsing the text log: it truncates values with an ellipsis (80 "
            "occurrences in one measured run), so the fallback would return "
            "silently wrong numbers."
        ) from exc

    import glob as _glob
    path = event_dir_or_file
    if os.path.isdir(path):
        files = sorted(_glob.glob(os.path.join(path, "events.out.tfevents.*")))
        if not files:
            raise FileNotFoundError(f"no event files under {path}")
        path = files[-1]
    acc = EventAccumulator(path, size_guidance={"scalars": 0})
    acc.Reload()
    out = {}
    for tag in acc.Tags()["scalars"]:
        if keep and not any(k in tag for k in keep):
            continue
        events = acc.Scalars(tag)
        if events:
            out[tag] = float(events[-1].value)
    if not out:
        raise ValueError(f"{path}: no scalars matched {keep!r}")
    return out


@dataclass
class RunRecord:
    """One training run's result, carrying its lane.

    `log_sha256` is here because the lane is DERIVED from the log: a record whose
    log has since changed is a record whose lane claim is no longer checkable.
    """
    name: str
    lane: str
    verdict: str                       # COMPLETED | STOPPED_EARLY | ...
    steps: int
    budget: int
    log_sha256: str
    metrics: Dict[str, float] = field(default_factory=dict)

    def __post_init__(self):
        if self.lane not in LANES:
            raise ValueError(f"lane must be one of {LANES}, got {self.lane!r}")
        if self.steps > self.budget:
            raise ValueError(f"{self.name}: {self.steps} steps of a {self.budget} budget")

    @staticmethod
    def from_log(name: str, log_path: str, *, verdict: str, steps: int,
                 budget: int, metrics: Optional[Dict[str, float]] = None) -> "RunRecord":
        digest = hashlib.sha256(open(log_path, "rb").read()).hexdigest()
        return RunRecord(name=name, lane=lane_from_log(log_path), verdict=verdict,
                         steps=steps, budget=budget, log_sha256=digest,
                         metrics=dict(metrics or {}))

    def to_json(self, path: str) -> None:
        tmp = path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(asdict(self), fh, indent=2, sort_keys=True)
        os.replace(tmp, path)

    @staticmethod
    def from_json(path: str) -> "RunRecord":
        return RunRecord(**json.load(open(path)))


def refuse_mixed_lanes(records: List[RunRecord], *, claim: str) -> str:
    """The gate. Returns the single lane these records may be reported under.

    Raises when they disagree. A table that averages a reference run with a
    scale run produces a number belonging to neither, and nothing about the
    output would show it -- both lanes emit identical metric keys.

    `claim` names what is being asserted, so the error says which report is
    wrong rather than only that something is.
    """
    if not records:
        raise ValueError(f"{claim}: no runs -- an empty report is not a result")
    lanes = {r.lane for r in records}
    if len(lanes) > 1:
        by_lane = {l: sorted(r.name for r in records if r.lane == l) for l in sorted(lanes)}
        raise ValueError(
            f"{claim}: mixes lanes {sorted(lanes)} -- {by_lane}. A reference-lane "
            f"number cannot be reported as a scale-up result; both lanes emit the "
            f"same metric keys, so nothing downstream would show the mixture.")
    return lanes.pop()


def assert_scale_lane(records: List[RunRecord], *, claim: str) -> None:
    """For reports that are specifically about scaling.

    Separate from `refuse_mixed_lanes` because a set of runs can be internally
    consistent and still be the wrong lane for the claim -- all-reference runs
    pass the mixing check and are still not a scale-up result.
    """
    lane = refuse_mixed_lanes(records, claim=claim)
    if lane != SCALE:
        raise ValueError(
            f"{claim}: these are {lane}-lane runs. The reference lane reuses the "
            f"official recipe on CPU LIBERO; its numbers are for comparability "
            f"with upstream, not for claims about GPU scale-up.")
