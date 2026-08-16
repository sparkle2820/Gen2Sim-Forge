#!/usr/bin/env python3
"""Paired fidelity gate around a Warp version change.

Newton 1.5.0 requires `warp-lang>=1.16.0` while the pipeline runs on 1.14.0, and
`mujoco_warp` declares only `warp-lang>=1.14` -- an open upper bound, so pip will
perform the upgrade without complaint. **Nominally permitted is not the same as
verified**, and Warp sits underneath MJWarp's physics and rendering, so an
upgrade that pip calls clean can still move the numbers.

This runs the existing fidelity tools before and after, with identical arguments
and seeds, and diffs the two. Nothing here is new measurement machinery; the
point is the PAIRING.

## Why the baseline cannot be the number in docs/05

`docs/05` records `max|qpos diff| = 1.00e-05` from a past run. Comparing a fresh
post-upgrade number against it would be differencing two quantities taken at
different times, under a toolchain that has changed in other ways since -- the
mistake `CLAUDE.md` §5.2 is about. The baseline is re-measured here, on the same
machine, in the same conditions, minutes before the upgrade.

## Why it refuses to run beside the corpus build

Two GPU batches sharing a machine already destroyed a whole run of 1km data once
(§4c): the second batch's cleanup killed the first batch's nodes and the
recording kept going, producing files that looked entirely normal. This gate
does not kill anything, but a baseline measured under load and an after-run
measured idle would be confounded by the load, not by Warp -- so it refuses
rather than silently comparing two different conditions.

    python warp_upgrade_gate.py --phase before   # baseline, pre-upgrade
    # ... upgrade ...
    python warp_upgrade_gate.py --phase after
    python warp_upgrade_gate.py --phase compare  # verdict
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

OUT_DIR = os.environ.get("WARP_GATE_DIR", "/root/warp_upgrade")

# Identical arguments in both phases. Any drift here invalidates the pairing, so
# they live in one place rather than in two invocations.
TRAJECTORY_ARGS = [
    "--suite", "libero_spatial", "--task_id", "0", "--demo_id", "0",
    "--control_steps", "100", "--control_freq", "20.0",
    "--model_seed", "0", "--con", "1024", "--jac", "1600",
]

# From docs/05, measured on warp 1.14. Used as the ABSOLUTE floor; the paired
# before/after difference is the real signal.
ABS_LIMITS = {"qpos": 2e-5, "qvel": 2e-4}


def _busy() -> str | None:
    """A corpus build on the same box makes the pairing meaningless."""
    try:
        out = subprocess.check_output(
            ["pgrep", "-af", "build_mjwarp_demo_dataset"], text=True)
    except subprocess.CalledProcessError:
        return None
    lines = [l for l in out.splitlines() if "pgrep" not in l]
    return lines[0] if lines else None


def _versions() -> dict:
    import importlib
    v = {}
    for mod, attr in (("warp", "config"), ("mujoco", "__version__"),
                      ("mujoco_warp", "__version__"), ("newton", "__version__")):
        try:
            m = importlib.import_module(mod)
            v[mod] = (m.config.version if attr == "config"
                      else getattr(m, attr, "unknown"))
        except Exception as exc:                                   # noqa: BLE001
            v[mod] = f"absent ({type(exc).__name__})"
    return v


def run_phase(phase: str, allow_busy: bool) -> int:
    busy = _busy()
    if busy and not allow_busy:
        print(f"REFUSED: a corpus build is running -- {busy[:90]}\n"
              f"A baseline taken under load and an after-run taken idle differ "
              f"by the load, not by Warp. Wait, or pass --allow-busy and record "
              f"that both phases ran under the same load.", file=sys.stderr)
        return 2

    os.makedirs(OUT_DIR, exist_ok=True)
    dst = os.path.join(OUT_DIR, f"trajectory_{phase}.json")
    here = os.path.dirname(os.path.abspath(__file__))
    cmd = [sys.executable, os.path.join(here, "diagnose_cpu_mjwarp_trajectory.py"),
           *TRAJECTORY_ARGS, "--output", dst]
    print("running:", " ".join(cmd), flush=True)
    rc = subprocess.call(cmd, cwd=here)

    meta = {"phase": phase, "versions": _versions(), "rc": rc,
            "ran_under_load": bool(busy), "args": TRAJECTORY_ARGS}
    with open(os.path.join(OUT_DIR, f"meta_{phase}.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    print(json.dumps(meta["versions"], indent=2))
    return rc


def _peak(doc: dict) -> dict:
    """Pull the qpos/qvel divergence out of whatever shape the tool wrote.

    Searched rather than indexed by a fixed key path: the tool's schema is not
    ours, and a hard-coded path that silently misses would report 0.0 -- a clean
    pass produced by not finding the number.
    """
    found = {}
    def walk(node):
        if isinstance(node, dict):
            for k, v in node.items():
                kl = k.lower()
                if isinstance(v, (int, float)):
                    if "qpos" in kl:
                        found["qpos"] = max(found.get("qpos", 0.0), abs(float(v)))
                    elif "qvel" in kl:
                        found["qvel"] = max(found.get("qvel", 0.0), abs(float(v)))
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
    walk(doc)
    if not found:
        raise ValueError(
            "no qpos/qvel figure found in the tool output -- refusing to report "
            "a pass built on a value that was never located")
    return found


def compare() -> int:
    paths = {p: os.path.join(OUT_DIR, f"trajectory_{p}.json")
             for p in ("before", "after")}
    for p, path in paths.items():
        if not os.path.isfile(path):
            print(f"missing {p} phase at {path}", file=sys.stderr)
            return 2
    docs = {p: json.load(open(path)) for p, path in paths.items()}
    metas = {p: json.load(open(os.path.join(OUT_DIR, f"meta_{p}.json")))
             for p in paths}

    if metas["before"]["versions"].get("warp") == metas["after"]["versions"].get("warp"):
        print("REFUSED: both phases ran on the same Warp version. Nothing was "
              "upgraded between them, so this comparison measures nothing.",
              file=sys.stderr)
        return 2
    if metas["before"]["ran_under_load"] != metas["after"]["ran_under_load"]:
        print("REFUSED: one phase ran under load and the other did not; the "
              "difference would be the load.", file=sys.stderr)
        return 2

    peaks = {p: _peak(d) for p, d in docs.items()}
    print(f"warp {metas['before']['versions']['warp']} -> "
          f"{metas['after']['versions']['warp']}\n")
    bad = False
    for key, limit in ABS_LIMITS.items():
        b, a = peaks["before"].get(key), peaks["after"].get(key)
        if b is None or a is None:
            print(f"  {key}: missing on one side"); bad = True; continue
        ratio = a / b if b else float("inf")
        over = a > limit
        print(f"  {key}: {b:.3e} -> {a:.3e}   x{ratio:.2f}   "
              f"absolute limit {limit:.1e} {'EXCEEDED' if over else 'ok'}")
        bad = bad or over
    print("\nVERDICT:", "FAIL" if bad else "PASS")
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["before", "after", "compare"])
    ap.add_argument("--allow-busy", action="store_true")
    a = ap.parse_args()
    return compare() if a.phase == "compare" else run_phase(a.phase, a.allow_busy)


if __name__ == "__main__":
    raise SystemExit(main())
