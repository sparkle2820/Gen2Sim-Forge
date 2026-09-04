#!/usr/bin/env python3
"""Path expansion that refuses to hand back an unexpanded variable.

The publication sanitisation pass rewrote real paths into `$VAR` form INSIDE
Python string literals, where nothing expands them. Seven places broke, and all
seven broke quietly:

    sys.path.insert(0, "$PROJECT_ROOT/scripts")     inserts a missing dir: no-op
    argparse default "$TURBOVLA_ASSETS/weights"     a directory with that name
    os.environ.setdefault("LIBERO_ROOT", "$PROJECT_ROOT/LIBERO")
                                                    poisons every downstream read

`os.path.expandvars` alone is not enough: it leaves the text untouched when the
variable is unset, so the literal survives and the failure moves somewhere less
obvious. This raises instead.
"""
import os


def expand(path: str, *, what: str) -> str:
    """Expand `$VAR` and `~`, and refuse to return anything still containing `$`."""
    out = os.path.expanduser(os.path.expandvars(path))
    if "$" in out:
        missing = [w for w in out.split("/") if w.startswith("$")]
        raise ValueError(
            f"{what}: {path!r} still contains {missing} after expansion -- the "
            f"variable is unset, and returning the literal would create or look "
            f"for a directory with that name.")
    return out
