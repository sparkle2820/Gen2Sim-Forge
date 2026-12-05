"""Pin `MJWARP_GL_CLAMP_ORDER`'s default and its truthiness parsing.

Why this is worth a test of its own: the flag decides which of two shading
compositions renders every frame the policy sees, and the two disagree only
on over-lit surfaces -- so a wrong value produces a picture that looks fine,
runs fine, and quietly costs success. Measured on libero_10/t2 with the
official OpenVLA-OFT checkpoint, n=20, warp/warp/warp:

    MJWARP_GL_CLAMP_ORDER=0   12/20 =  60%
    MJWARP_GL_CLAMP_ORDER=1   20/20 = 100%

The default was 0 from 2026-08-20 (a rollout-safety hold while an online RL
job was in flight) until 2026-09-04. `run_suite_eval.sh` always exported 1,
so the suite tables were fine; standalone probes written later inherited the
0 and under-reported those four tasks. This pins the post-2026-09-04
behaviour so the default cannot drift back silently.

Parsing is checked separately from the default because the empty string is
the interesting case: while the default was "0", `MJWARP_GL_CLAMP_ORDER=""`
fell into the off-list and read as OFF. With the default flipped, an empty
value must mean "unset" -> ON, not "off".
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import pytest

# Resolved through `_modpath`, not by assuming a sibling file: this test and
# its subject sat in one flat directory until the 2026-09-04 split, and a
# hardcoded `parent / "..."` silently became a FileNotFoundError the moment
# they landed in different module directories.
_p = os.path.abspath(__file__)
while os.path.basename(_p) != "pipeline" and _p != "/":
    _p = os.path.dirname(_p)
sys.path.insert(0, _p)
from _modpath import module_dirs  # noqa: E402

SRC = next(
    (Path(d) / "warp_flow_observation.py"
     for d in module_dirs()
     if (Path(d) / "warp_flow_observation.py").is_file()),
    None,
)
assert SRC is not None, "warp_flow_observation.py not found in any module dir"


def _parse_expr() -> str:
    """The one line in the source that resolves the env var."""
    text = SRC.read_text(encoding="utf-8")
    m = re.search(r'gl_clamp_order = os\.environ\.get\("MJWARP_GL_CLAMP_ORDER".*', text)
    assert m, "the env-var resolution line moved; update this test with it"
    return m.group(0)


def _resolve(env_value: str | None) -> bool:
    """Evaluate that exact line under a chosen env value.

    Reads the real source rather than restating the logic: a test that
    reimplements the parse would keep passing after the source changed.
    """
    line = _parse_expr()
    env = {} if env_value is None else {"MJWARP_GL_CLAMP_ORDER": env_value}
    ns: dict = {"os": type("_M", (), {"environ": env})()}
    exec(line.strip(), ns)  # noqa: S102 - executing one known line from our own source
    return bool(ns["gl_clamp_order"])


def test_default_is_on_when_unset():
    assert _resolve(None) is True, (
        "MJWARP_GL_CLAMP_ORDER must default ON since 2026-09-04; the "
        "rollout-safety reason for the old OFF default expired when that "
        "online RL job finished"
    )


def test_empty_string_means_unset_not_off():
    """The regression the flip could have introduced.

    Under the old OFF default, "" was listed alongside "0" as falsey, which
    was harmless when the default was already off. With the default ON, "" in
    the off-list would silently turn the fix back off for any caller that
    exports the variable empty.
    """
    assert _resolve("") is True


@pytest.mark.parametrize("val", ["0", "false", "False"])
def test_explicit_off_values(val):
    assert _resolve(val) is False


@pytest.mark.parametrize("val", ["1", "true", "True", "yes"])
def test_anything_else_is_on(val):
    assert _resolve(val) is True
