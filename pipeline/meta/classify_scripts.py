#!/usr/bin/env python3
"""Which of these modules is load-bearing, and which ran once?

Opening a module directory gives no way to tell. A one-off analysis from July
and the module that renders the training corpus look identical: same directory,
same style, same `argparse` main. The naming prefixes do not help either --
measured, `diagnose_`, `audit_`, `measure_`, `probe_` and `run_` each span both
categories.

That matters more for a platform base than it sounds. Every reader, human or
otherwise, has to re-derive load-bearingness by grepping for callers, and the
cheap heuristics are wrong in both directions: an earlier pass here filtered on
`if __name__ == "__main__"` and classified six live scripts as dead, because
they execute at module level instead.

## The three roles, and the evidence for each

    library    something imports it
    tool       runnable, and a doc or shell script names it
    one-off    runnable, and nothing anywhere refers to it

Evidence, not intent: a module is a tool because something points at it, and the
moment that stops being true the classification changes on its own.

⚠️ Evidence is not proof of role. A tool driven from outside the repo has no
in-repo reference and lands in `one-off` -- correctly by the rule, wrongly by
intent. Those cases go in `OVERRIDES` **with the reason**, so the disagreement is
recorded rather than papered over by loosening the rule.

📌 But an override is the second-best fix. `warp_upgrade_gate.py` needed one
until `docs/15` described it; documenting the tool made the evidence true, and
`test_every_override_is_still_needed` then flagged the override as redundant.
**Write the doc first; reach for an override only when there is nothing to
point at.**

## Scope

Scans **every** module directory (`_modpath.all_python_files()`), not this one.
It used to `glob(HERE + "/*.py")`, which meant "every module" only while the
modules shared a directory; after the 2026-09-04 split that same line meant
"the five files in `meta/`" and the whole index quietly shrank -- with the test
still passing, because the test compares the file against a classifier that had
narrowed identically. Both sides have to read the same scope from one place.
"""
from __future__ import annotations

import ast
import os
import subprocess
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))


def _repo_root() -> str:
    """The checkout, or `pipeline/` itself when this is a deployed copy.

    ⚠ This used to be `HERE/../..` unconditionally, which is the checkout root
    on a laptop and **the entire home directory** on the GPU box, where
    `pipeline/` is rsynced to `/root/pipeline`. The evidence scan then read every
    `.md` and `.sh` under `/root` -- run logs, TurboVLA's checkout, years of
    scratch scripts -- so the same code classified the same modules differently
    depending on where it ran, and `test_index_matches_the_directory` failed on
    the remote with an index that was correct. Classification must not depend on
    what happens to sit next to the deployment.
    """
    try:
        out = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=HERE,
                             capture_output=True, text=True, timeout=10)
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return os.path.dirname(HERE)  # deployed copy: `pipeline/` is all there is


REPO = _repo_root()
_p = os.path.abspath(__file__)
while os.path.basename(_p) != "pipeline" and _p != "/":
    _p = os.path.dirname(_p)
sys.path.insert(0, _p)
PIPELINE = _p
import _modpath  # noqa: E402

# Modules the evidence classifies wrongly, and why. Each entry is a claim that
# has to stay true; `test_scripts_index` fails if the evidence catches up and an
# override becomes redundant.
# `warp_upgrade_gate.py` lived here until `docs/15` documented it -- at which
# point the evidence agreed and `test_every_override_is_still_needed` said so.
# Documenting a tool is the fix; an override is what you write when you cannot,
# and the one entry below is that case.
OVERRIDES: dict = {
    # CPython imports `sitecustomize` at interpreter startup for any process
    # whose PYTHONPATH contains it -- which is the entire point: it registers
    # TurboVLA inside Ray's worker processes, which nothing in this repo starts
    # or imports. No in-repo reference can exist, so the evidence cannot ever
    # agree; there is nothing to point at and no doc that would make it true.
    "sitecustomize.py": ("tool", "imported by CPython at startup, not by code"),
    "materialize_rgb.py": ("library", "external replay consumers import workflow.materialize_rgb.materialize; see pipeline/workflow/materialize_rgb.py"),
}


def _module_imports() -> dict:
    imp = defaultdict(set)
    for path in _modpath.all_python_files():
        try:
            tree = ast.parse(open(path, errors="ignore").read())
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            mods = []
            if isinstance(node, ast.ImportFrom) and node.module:
                mods.extend(node.module.split("."))
            if isinstance(node, ast.Import):
                mods += [part for a in node.names for part in a.name.split(".")]
            for m in mods:
                imp[m].add(os.path.basename(path))
    return imp


def _mentioned_in_prose() -> set:
    """Names appearing in any .md or .sh -- documentation or a runner script."""
    # ⚠ INDEX.md is excluded, and that exclusion is load-bearing. The index
    # lists every module by name, and it is a `.md` inside REPO -- so scanning
    # it would make every module "mentioned", promoting all 22 one-offs to
    # `tool` on the very next run. The classifier would have agreed with itself
    # forever. Caught by `test_every_override_is_still_needed`, which noticed
    # an override had become redundant for the wrong reason.
    out = subprocess.run(
        ["grep", "-rho", "-E", r"[a-zA-Z0-9_]+\.py",
         "--include=*.md", "--include=*.sh",
         "--exclude=INDEX.md", REPO],
        capture_output=True, text=True).stdout
    return set(out.split())


def _is_runnable(tree: ast.Module) -> bool:
    """`__main__` guard OR module-level calls.

    The second half is what an earlier pass missed: several scripts here run
    their work at import time, so filtering on the guard alone called them dead.
    """
    for node in tree.body:
        if isinstance(node, ast.If):
            test = node.test
            if isinstance(test, ast.Compare) and isinstance(test.left, ast.Name) \
                    and test.left.id == "__name__":
                return True
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            return True
    return False


def _where(path: str) -> str:
    """The module directory a file lives in, relative to `pipeline/`."""
    return os.path.relpath(os.path.dirname(path), PIPELINE)


def classify() -> dict:
    imports, prose = _module_imports(), _mentioned_in_prose()
    result = {}
    for path in _modpath.all_python_files():
        name = os.path.basename(path)
        if name.startswith("test_"):
            continue
        try:
            tree = ast.parse(open(path, errors="ignore").read())
        except SyntaxError:
            result[name] = ("unparseable", "file does not parse", _where(path))
            continue
        module_name = os.path.basename(os.path.dirname(path)) if name == "__init__.py" else name[:-3]
        importers = imports.get(module_name, set()) - {name}
        if importers:
            role, why = "library", f"imported by {len(importers)}"
        elif not _is_runnable(tree):
            role, why = "dead", "no importer and nothing to run"
        elif name in prose:
            role, why = "tool", "named in a doc or runner"
        else:
            role, why = "one-off", "runnable, nothing refers to it"
        if name in OVERRIDES:
            role, why = OVERRIDES[name][0], "override: " + OVERRIDES[name][1]
        result[name] = (role, why, _where(path))
    return result


def render_index(rows: dict) -> str:
    order = {"library": 0, "tool": 1, "one-off": 2, "dead": 3, "unparseable": 4}
    lines = [
        "# pipeline — what each module is",
        "",
        "Generated by `meta/classify_scripts.py` from **evidence**, not intent, and",
        "kept in sync by `meta/test_scripts_index.py`. Adding a module without it",
        "appearing here fails that test.",
        "",
        "Directories are documented in `CONTEXT.md` (docs branch), *Where code lives*.",
        "Module names are globally unique and imports stay flat — see `_modpath.py`.",
        "",
        "| role | meaning |",
        "|---|---|",
        "| `library` | something imports it |",
        "| `tool` | runnable, and a doc or runner script names it |",
        "| `one-off` | runnable, and nothing refers to it — an analysis that ran |",
        "| `dead` | not importable-from and not runnable |",
        "",
        "⚠️ `one-off` is not a deletion list. These produced results that are cited",
        "elsewhere; what they are not is load-bearing. Deleting one costs the ability",
        "to re-run its measurement.",
        "",
        "⚠️ `legacy/*` rows are retired lines kept for the evidence chain, whatever",
        "their role reads as — see `legacy/README.md`.",
        "",
    ]
    by_dir = defaultdict(dict)
    for name, (role, why, where) in rows.items():
        by_dir[where][name] = (role, why)
    for where in sorted(by_dir):
        lines += [f"## `{where}/`", "", "| module | role | evidence |", "|---|---|---|"]
        for name, (role, why) in sorted(by_dir[where].items(), key=lambda kv: (order[kv[1][0]], kv[0])):
            lines.append(f"| `{name}` | {role} | {why} |")
        lines.append("")
    counts = defaultdict(int)
    for role, _, _ in rows.values():
        counts[role] += 1
    lines += ["## Totals", "", "| role | count |", "|---|---:|"]
    for role in sorted(counts, key=lambda r: order[r]):
        lines.append(f"| {role} | {counts[role]} |")
    lines += ["", "| directory | modules |", "|---|---:|"]
    for where in sorted(by_dir):
        lines.append(f"| `{where}/` | {len(by_dir[where])} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="update INDEX.md")
    a = ap.parse_args()
    text = render_index(classify())
    if a.write:
        open(os.path.join(HERE, "INDEX.md"), "w").write(text)
        print("wrote INDEX.md")
    else:
        print(text)
