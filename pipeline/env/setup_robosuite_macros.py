#!/usr/bin/env python3
"""Guard robosuite's `macros_private.py` -- the shadow file that can silently
change what our numbers mean.

robosuite prints three warning lines on every import ("No private macro file
found!"). The official fix is `scripts/setup_macros.py`, which copies
`macros.py` to `macros_private.py`. Harmless in itself -- the copy is
byte-identical -- but the mechanism is not: `macros.py` ends with

    try:
        from robosuite.macros_private import *   # overrides everything above
    except ImportError:
        ...warn...

and robosuite deliberately keeps `macros_private.py` **out of version control**.
So it is a file that (a) overrides simulation settings, (b) nobody reviews, and
(c) does not travel with the repo. Two of the values it can override decide what
our results mean:

    IMAGE_CONVENTION = "opengl"    the whole image-transform vocabulary
                                   (hflip / rot180 / mjwarp_hflip) was calibrated
                                   under this. Flip it to "opencv" and every
                                   closed-loop success rate is wrong, silently.
    SIMULATION_TIMESTEP = 0.002    written into the experiment contract.

Hence: allowed to exist, not allowed to differ.

    python setup_robosuite_macros.py            # check (default), non-zero on drift
    python setup_robosuite_macros.py --apply    # create it, quiet logging only

`--check` compares against the **live** `macros.py`, not a hash recorded when the
private file was created. The failure mode to catch is robosuite being upgraded
while the private copy stays behind -- a creation-time hash would still match
itself and report success.
"""
from __future__ import annotations

import argparse
import ast
import os
import shutil
import sys

# Differences allowed between macros.py and macros_private.py. Logging only:
# anything that can change simulation or image semantics must be identical.
ALLOWED_OVERRIDES = {"CONSOLE_LOGGING_LEVEL", "FILE_LOGGING_LEVEL"}

# The project's pinned contract. Checked on the EFFECTIVE values after import,
# so it also catches someone editing macros.py itself.
PINNED = {
    "SIMULATION_TIMESTEP": 0.002,
    "IMAGE_CONVENTION": "opengl",
    "CONCATENATE_IMAGES": False,
    "USING_INSTANCE_RANDOMIZATION": False,
}


def _robosuite_dir() -> str:
    import robosuite

    return os.path.dirname(robosuite.__file__)


def _assignments(path: str) -> dict:
    """Top-level literal assignments in a macros file."""
    tree = ast.parse(open(path, encoding="utf-8").read(), filename=path)
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name):
                try:
                    out[target.id] = ast.literal_eval(node.value)
                except ValueError:
                    pass
    return out


def check(verbose: bool = True) -> list:
    """Return a list of problems; empty means clean."""
    root = _robosuite_dir()
    public = os.path.join(root, "macros.py")
    private = os.path.join(root, "macros_private.py")
    problems = []

    pub = _assignments(public)
    if os.path.isfile(private):
        priv = _assignments(private)
        for key, value in priv.items():
            if key in ALLOWED_OVERRIDES:
                continue
            if key not in pub:
                problems.append(f"macros_private defines {key!r}, absent from macros.py")
            elif pub[key] != value:
                problems.append(
                    f"macros_private overrides {key} = {value!r} "
                    f"(macros.py has {pub[key]!r}) -- not in the allowlist"
                )
        for key in pub:
            if key not in priv and key not in ALLOWED_OVERRIDES:
                problems.append(
                    f"macros_private is missing {key!r}: it is a STALE copy, so "
                    f"robosuite's own value silently wins for that key while the "
                    f"file looks like it is in charge"
                )
        if verbose:
            print(f"  macros_private.py: present ({len(priv)} assignments)")
    elif verbose:
        print("  macros_private.py: absent (robosuite will print its 3 warnings)")

    # What the FILES say (authoritative, no bytecode involved)
    from_source = dict(pub)
    if os.path.isfile(private):
        from_source.update(_assignments(private))

    # What Python actually LOADS. Kept as a separate reading on purpose: these
    # two can disagree when a stale .pyc is reused, which is not hypothetical --
    # flipping IMAGE_CONVENTION "opengl" -> "opencv" keeps the file size
    # identical, so with second-granularity mtime CPython happily serves the old
    # bytecode and this guard would pass while the effective value is wrong.
    import robosuite.macros as effective

    for key, want in PINNED.items():
        src = from_source.get(key, "<missing>")
        got = getattr(effective, key, "<missing>")
        if src != got:
            problems.append(
                f"{key}: files say {src!r} but Python loaded {got!r} -- stale "
                f"bytecode. Clear robosuite/__pycache__ before trusting any of this"
            )
        if src != want:
            problems.append(f"{key} = {src!r} in the files, project pins {want!r}")
        elif verbose:
            print(f"  {key:30s} {src!r}  OK")
    return problems


def apply(quiet_logging: bool = True) -> str:
    root = _robosuite_dir()
    public = os.path.join(root, "macros.py")
    private = os.path.join(root, "macros_private.py")
    shutil.copyfile(public, private)
    if quiet_logging:
        text = open(private, encoding="utf-8").read()
        text = text.replace(
            'CONSOLE_LOGGING_LEVEL = "WARN"',
            'CONSOLE_LOGGING_LEVEL = "ERROR"   # only sanctioned divergence',
        )
        open(private, "w", encoding="utf-8").write(text)
    return private


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true",
                    help="create macros_private.py (quiet logging only)")
    ap.add_argument("-q", "--quiet", action="store_true")
    args = ap.parse_args()

    if args.apply:
        path = apply()
        print(f"wrote {path}")

    problems = check(verbose=not args.quiet)
    if problems:
        print("\nDRIFT DETECTED:")
        for p in problems:
            print("  ✗", p)
        return 1
    print("\nmacros OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
