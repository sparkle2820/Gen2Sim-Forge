#!/usr/bin/env python3
"""`macros_private.py` may exist; it may not differ.

robosuite's shadow-macros mechanism is a file that overrides simulation settings,
is deliberately kept out of version control, and that nobody reviews. Two of the
values it can override decide what our numbers mean -- `IMAGE_CONVENTION`
(the entire hflip/rot180 transform vocabulary was calibrated under "opengl") and
`SIMULATION_TIMESTEP` (written into the experiment contract). Flipping either
produces results that are wrong and look completely normal.

This test is the standing guard. It runs against whatever robosuite is installed
in the current environment, so it also catches "we upgraded robosuite and the
private copy stayed behind".
"""
from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _modpath import setup as _modpath_setup; _modpath_setup()
pytest.importorskip("robosuite")

from setup_robosuite_macros import (          # noqa: E402
    ALLOWED_OVERRIDES, PINNED, _assignments, _robosuite_dir, check,
)


def test_no_macro_drift():
    problems = check(verbose=False)
    assert not problems, "robosuite macro drift:\n  " + "\n  ".join(problems)


def test_pinned_values_are_the_ones_results_depend_on():
    """If someone trims PINNED, this says which entries may not be dropped."""
    assert "IMAGE_CONVENTION" in PINNED
    assert "SIMULATION_TIMESTEP" in PINNED
    assert PINNED["IMAGE_CONVENTION"] == "opengl"
    assert PINNED["SIMULATION_TIMESTEP"] == 0.002


def test_allowlist_stays_logging_only():
    """The allowlist is the whole safety argument: anything that can change
    simulation or image semantics must NOT be waivable."""
    assert ALLOWED_OVERRIDES <= {"CONSOLE_LOGGING_LEVEL", "FILE_LOGGING_LEVEL"}


def test_guard_would_catch_a_semantic_override(tmp_path, monkeypatch):
    """Verified to fail before the fix, permanently: a private file that flips
    IMAGE_CONVENTION must be reported, not waved through."""
    root = _robosuite_dir()
    real = _assignments(os.path.join(root, "macros.py"))
    assert real.get("IMAGE_CONVENTION") == "opengl"

    fake_root = tmp_path / "robosuite"
    fake_root.mkdir()
    src = open(os.path.join(root, "macros.py"), encoding="utf-8").read()
    (fake_root / "macros.py").write_text(src, encoding="utf-8")
    (fake_root / "macros_private.py").write_text(
        src.replace('IMAGE_CONVENTION = "opengl"', 'IMAGE_CONVENTION = "opencv"'),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "setup_robosuite_macros._robosuite_dir", lambda: str(fake_root)
    )
    problems = check(verbose=False)
    assert any("IMAGE_CONVENTION" in p for p in problems), problems


def test_guard_allows_a_logging_only_override(tmp_path, monkeypatch):
    root = _robosuite_dir()
    src = open(os.path.join(root, "macros.py"), encoding="utf-8").read()
    fake_root = tmp_path / "robosuite"
    fake_root.mkdir()
    (fake_root / "macros.py").write_text(src, encoding="utf-8")
    (fake_root / "macros_private.py").write_text(
        src.replace('CONSOLE_LOGGING_LEVEL = "WARN"',
                    'CONSOLE_LOGGING_LEVEL = "ERROR"'),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "setup_robosuite_macros._robosuite_dir", lambda: str(fake_root)
    )
    assert check(verbose=False) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
