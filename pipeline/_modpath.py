"""Make every `pipeline/` module directory importable from any other.

Why this exists: these modules were a single flat directory (`pipeline/scripts/`)
until 2026-09-04, and ~315 import statements across them say `import
warp_vec_env`, not `from pipeline.env import warp_vec_env`. Splitting the
directory into `env/ policies/ assets/ corpus/ eval/ probes/ legacy/` without
this would have meant rewriting all 315 -- a change whose regressions mostly
only surface on a GPU box, i.e. exactly the kind this repo keeps paying for.

So the flat import surface is preserved deliberately: files moved, imports did
not. The cost is that module names must stay unique across all of these
directories, which they already are.

Usage, replacing the old `sys.path.insert(0, dirname(abspath(__file__)))`:

    import os, sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from _modpath import setup; setup()

`setup()` is idempotent and safe to call from any of these directories, and
from a test collected by pytest.
"""
from __future__ import annotations

import os
import sys

#: Directories holding importable modules, relative to this file.
MODULE_DIRS = (
    "env", "policies", "assets", "appearance", "corpus", "eval", "probes", "meta",
    os.path.join("legacy", "turbovla"),
    os.path.join("legacy", "rlinf"),
    os.path.join("legacy", "flow"),
)

#: Directories holding runnable entry points -- launchers, evaluators, preflight
#: probes. Deliberately **not** on `sys.path`: nothing imports these, and putting
#: run scripts on the import surface would let a launcher shadow a module by
#: name. Scans that ask "what is in this repo" (the index) must still cover them,
#: so they are named here rather than left for each caller to remember.
ENTRYPOINT_DIRS = (
    "experiments",
    os.path.join("experiments", "preflight"),
    os.path.join("legacy", "turbovla", "probes"),
)

# Standalone packages keep their namespace; whole-repository scans include them
# without injecting their internal module names into the legacy flat surface.
PACKAGE_DIRS = ("workflow",)


def module_dirs() -> list[str]:
    root = os.path.dirname(os.path.abspath(__file__))
    return [os.path.join(root, d) for d in MODULE_DIRS]


def entrypoint_dirs() -> list[str]:
    root = os.path.dirname(os.path.abspath(__file__))
    return [os.path.join(root, d) for d in ENTRYPOINT_DIRS]


def setup() -> None:
    """Prepend every module directory to `sys.path`, once."""
    for path in module_dirs():
        if os.path.isdir(path) and path not in sys.path:
            sys.path.insert(0, path)


def find_module(filename: str) -> str:
    """Absolute path of a module file, whichever module directory holds it.

    Guard tests in this repo scan their subject's SOURCE (for a forbidden
    call, a stale allowlist, a silently-growing exemption list). They used to
    reach it with `os.path.join(dirname(__file__), name)` because everything
    lived in one flat directory. After the 2026-09-04 split that assumption
    became a FileNotFoundError -- and, worse, a scan that walks a directory
    would silently cover fewer files instead of failing. Use this instead.
    """
    root = os.path.dirname(os.path.abspath(__file__))
    search = module_dirs() + [os.path.join(root, name) for name in PACKAGE_DIRS]
    for d in search:
        candidate = os.path.join(d, filename)
        if os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError(
        f"{filename!r} is in none of the module directories: {MODULE_DIRS}"
    )


def all_module_files() -> list[str]:
    """Every `.py` across all module directories, for whole-repo scans.

    `os.listdir(HERE)` used to mean "every module"; after the split it means
    "every module that happens to share my directory". A scan that quietly
    narrows is worse than one that breaks, so callers should use this.
    """
    out: list[str] = []
    for d in module_dirs():
        if not os.path.isdir(d):
            continue
        out.extend(
            os.path.join(d, n) for n in sorted(os.listdir(d)) if n.endswith(".py")
        )
    return sorted(out)


def all_python_files() -> list[str]:
    """Every `.py` in the repo's own surface: modules **and** entry points.

    `all_module_files()` answers "what can be imported"; this answers "what is
    here". The index needs the second, or a launcher can be added and no check
    notices.
    """
    root = os.path.dirname(os.path.abspath(__file__))
    packages = [os.path.join(root, name) for name in PACKAGE_DIRS]
    return all_module_files() + _files_in(entrypoint_dirs()) + _files_in(packages)


def _files_in(dirs: list[str]) -> list[str]:
    out: list[str] = []
    for d in dirs:
        if not os.path.isdir(d):
            continue
        out.extend(os.path.join(d, n) for n in sorted(os.listdir(d)) if n.endswith(".py"))
    return out


#: Where this repo's `pipeline/` is deployed on the GPU box. The remote layout
#: is a copy of `pipeline/`, so the same directory names resolve there.
#: Overridable because the two boxes disagree and always will.
REMOTE_ROOT_ENV = "PIPELINE_ROOT"


def setup_remote() -> str:
    """Put the module directories on `sys.path` **wherever this is running**.

    Entry points under `experiments/` run on the GPU box, where `pipeline/` sits
    at `$PIPELINE_ROOT` (default `/root/pipeline`). They used to hard-code
    `sys.path.insert(0, "/root/openvla-oft/scripts")` -- one literal per file,
    29 of them, each a separate thing to remember when the layout moves. This
    resolves the root once and reuses `MODULE_DIRS`, so a rename lands in both
    places from one edit.

    Falls back to the local checkout when the remote root is absent, which is
    what makes these scripts importable for a syntax check on the laptop.

    Returns the root it used, so a caller can log which one it got -- silently
    picking the wrong root would leave the failure to surface as a missing
    module several frames later.
    """
    root = os.environ.get(REMOTE_ROOT_ENV, "/root/pipeline")
    if not os.path.isdir(root):
        root = os.path.dirname(os.path.abspath(__file__))
    for d in MODULE_DIRS + ENTRYPOINT_DIRS:
        path = os.path.join(root, d)
        if os.path.isdir(path) and path not in sys.path:
            sys.path.insert(0, path)
    return root
