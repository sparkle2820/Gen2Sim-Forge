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
_BASE = ["--suite", "libero_spatial", "--task_id", "0", "--demo_id", "0",
         "--control_freq", "20.0", "--model_seed", "0",
         "--con", "1024", "--jac", "1600"]

# Two probes, because one measurement cannot do both jobs.
#
# ## Why the long probe cannot be the gate
#
# The first version of this gate ran 100 control steps and compared the peak
# divergence against limits copied from `docs/05`. Both halves were wrong:
#
#   * `docs/05`'s 1.00e-05 is a different measurement (short-horizon, same
#     actions). Against a 100-step CLOSED LOOP it is off by ~5000x, so the gate
#     would have failed before and after regardless of the upgrade -- a
#     permanently red light, which is as useless as a permanently green one.
#   * measured, that run is **not repeatable**: the same binary, same seed,
#     twice, moved `qpos_max_abs` by 8.7% and `qvel_max_abs` by 24.1%. A
#     before/after difference smaller than that says nothing at all.
#
# Chaos needs steps to amplify. At one control step (25 physics substeps) the
# same comparison is deterministic: 38 non-zero quantities repeated exactly,
# including the MJWarp-vs-CPU divergences this gate is actually about.
DETERMINISTIC_ARGS = _BASE + ["--control_steps", "1"]
CHAOTIC_ARGS = _BASE + ["--control_steps", "100"]

# Gated on. Deterministic across repeats, and each is an MJWarp-vs-CPU physics
# divergence -- the thing a Warp change would move.
#
# ⚫ Their SENSITIVITY to a Warp change is reasoned, not measured: they are the
# engine-vs-engine error itself, so a physics change has to move them. It cannot
# be verified without performing the upgrade, which is what the gate guards.
GATED_KEYS = ("max_errors.body_position", "max_errors.eef_position",
              "max_errors.qpos", "max_errors.qvel")

# Measured repeat noise at one control step: 0.00% on three of the four,
# 0.03% on `qpos`. 1e-3 sits above that and far below any behavioural change.
GATE_REL_TOL = 1e-3

# Reported, never adjudicated. 8.7-24.1% repeat noise (see above).
REPORTED_KEYS = ("qpos_max_abs", "qvel_max_abs", "final_qpos_max_abs",
                 "final_qvel_max_abs")


def _busy() -> str | None:
    """A corpus build on the same box makes the pairing meaningless."""
    try:
        out = subprocess.check_output(
            ["pgrep", "-af", "build_mjwarp_demo_dataset"], text=True)
    except subprocess.CalledProcessError:
        return None
    # Exclude our own process tree by PID, not by filtering on "pgrep".
    #
    # `pgrep -f` matches the command line of whatever invoked us, and a shell
    # whose command line happens to mention the build would make this gate
    # refuse a perfectly idle machine. That trap has cost this project three
    # separate incidents (`CLAUDE.md` §4), and the first version of this filter
    # -- dropping lines containing "pgrep" -- did not cover it: the offending
    # line was a `bash -c` with no "pgrep" in it.
    mine = {str(os.getpid()), str(os.getppid())}
    lines = []
    for line in out.splitlines():
        pid = line.split(None, 1)[0] if line.split() else ""
        if pid in mine or "pgrep" in line:
            continue
        # a shell echoing the pattern is not a build
        if " -c " in line and "python" not in line.split(" -c ")[0]:
            continue
        lines.append(line)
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
    here = os.path.dirname(os.path.abspath(__file__))
    env = _child_env(here)

    results = {}
    for probe, args in (("det", DETERMINISTIC_ARGS), ("chaotic", CHAOTIC_ARGS)):
        dst = os.path.join(OUT_DIR, f"{probe}_{phase}.json")
        cmd = [sys.executable,
               os.path.join(here, "diagnose_cpu_mjwarp_trajectory.py"),
               *args, "--output", dst]
        print(f"running {probe}:", " ".join(cmd[-6:]), flush=True)
        rc = subprocess.call(cmd, cwd=here, env=env)
        results[probe] = rc
        if rc != 0:
            print(f"{probe} probe failed rc={rc}", file=sys.stderr)

    meta = {"phase": phase, "versions": _versions(), "rc": results,
            "ran_under_load": bool(busy),
            "det_args": DETERMINISTIC_ARGS, "chaotic_args": CHAOTIC_ARGS}
    with open(os.path.join(OUT_DIR, f"meta_{phase}.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    print(json.dumps(meta["versions"], indent=2))
    return 0 if all(v == 0 for v in results.values()) else 1


def _child_env(here: str) -> dict:
    """The tool resolves its own import path instead of trusting the caller's.

    The first automated run of this gate failed on `No module named 'libero'`
    because the watcher invoked it without PYTHONPATH -- the baseline never ran
    and (correctly) nothing was upgraded. A gate that needs its caller to set up
    the environment will fail on the one unattended run that matters.
    """
    env = dict(os.environ)
    roots = [here, os.path.abspath(os.path.join(here, "..", "..")),
             os.environ.get("LIBERO_REPO", ""),
             os.path.abspath(os.path.join(here, "..", "..", "LIBERO"))]
    for guess in ("/root/openvla-oft", "/root/openvla-oft/LIBERO"):
        if os.path.isdir(guess):
            roots.append(guess)
    roots = [r for r in roots if r and os.path.isdir(r)]
    env["PYTHONPATH"] = os.pathsep.join(
        roots + [env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    env.setdefault("MUJOCO_GL", "osmesa")
    return env


def _flat(doc: dict, prefix: str = "") -> dict:
    """Flatten to `a.b.c -> float`.

    Named paths rather than a search: the earlier version walked the tree
    looking for any key containing "qpos", which silently conflated
    `max_errors.qpos` with `qpos_max_abs` -- two different quantities, one
    deterministic and one not.
    """
    out = {}
    for k, v in (doc.items() if isinstance(doc, dict) else []):
        if isinstance(v, bool):
            continue
        if isinstance(v, (int, float)):
            out[prefix + k] = float(v)
        elif isinstance(v, dict):
            out.update(_flat(v, prefix + k + "."))
    return out


def compare() -> int:
    """Gate on the deterministic probe; report the chaotic one.

    The separation is the whole design. A verdict built on a measurement with a
    24% repeat noise floor is not a verdict.
    """
    metas = {}
    for phase in ("before", "after"):
        mp = os.path.join(OUT_DIR, f"meta_{phase}.json")
        if not os.path.isfile(mp):
            print(f"missing {phase} phase at {mp}", file=sys.stderr)
            return 2
        metas[phase] = json.load(open(mp))

    wb = metas["before"]["versions"].get("warp")
    wa = metas["after"]["versions"].get("warp")
    if wb == wa:
        print(f"REFUSED: both phases ran on Warp {wb}. Nothing was upgraded "
              f"between them, so this comparison measures nothing.",
              file=sys.stderr)
        return 2
    if metas["before"]["ran_under_load"] != metas["after"]["ran_under_load"]:
        print("REFUSED: one phase ran under load and the other did not; the "
              "difference would be the load.", file=sys.stderr)
        return 2

    det = {}
    for phase in ("before", "after"):
        path = os.path.join(OUT_DIR, f"det_{phase}.json")
        if not os.path.isfile(path):
            print(f"missing deterministic probe: {path}", file=sys.stderr)
            return 2
        det[phase] = _flat(json.load(open(path)))

    print(f"warp {wb} -> {wa}\n")
    print("GATE (deterministic probe, 1 control step)")
    failed, missing = [], []
    for key in GATED_KEYS:
        b, a = det["before"].get(key), det["after"].get(key)
        if b is None or a is None:
            missing.append(key)
            continue
        rel = abs(a - b) / max(abs(b), 1e-15)
        ok = rel <= GATE_REL_TOL
        print(f"  {key:32s} {b:13.6g} -> {a:13.6g}   {rel:9.3%}  "
              f"{'ok' if ok else 'MOVED'}")
        if not ok:
            failed.append((key, b, a, rel))
    if missing:
        # Absent is not passing. A renamed key would otherwise turn the gate
        # green by producing nothing to compare.
        print(f"\n  REFUSED: gated keys absent from the probe output: {missing}",
              file=sys.stderr)
        return 2

    chaotic = {}
    for phase in ("before", "after"):
        path = os.path.join(OUT_DIR, f"chaotic_{phase}.json")
        chaotic[phase] = _flat(json.load(open(path))) if os.path.isfile(path) else {}
    if all(chaotic.values()):
        print("\nREPORTED ONLY (100 control steps; repeat noise 8.7-24.1%, "
              "so these do NOT adjudicate)")
        for key in REPORTED_KEYS:
            b, a = chaotic["before"].get(key), chaotic["after"].get(key)
            if b is None or a is None:
                continue
            rel = abs(a - b) / max(abs(b), 1e-15)
            print(f"  {key:32s} {b:13.6g} -> {a:13.6g}   {rel:9.3%}")

    print("\nVERDICT:", "FAIL" if failed else "PASS")
    if failed:
        print("  A deterministic engine-vs-engine divergence moved. That is a "
              "physics change, not noise -- these repeat exactly.")
    return 1 if failed else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["before", "after", "compare"])
    ap.add_argument("--allow-busy", action="store_true")
    a = ap.parse_args()
    return compare() if a.phase == "compare" else run_phase(a.phase, a.allow_busy)


if __name__ == "__main__":
    raise SystemExit(main())
