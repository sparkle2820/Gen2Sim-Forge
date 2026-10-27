#!/usr/bin/env python3
"""README step 3 must run on a fresh clone, not only under pytest.

`pipeline/assets/source_catalog.py` and `pipeline/assets/asset_registry.py`
are two of the direct CLI entry points named by README step 3.  The 2026-09-04
directory split moved `appearance_manifest` behind `_modpath`, but these two
scripts imported it without bootstrapping `pipeline/`.  A normal pytest process
does not expose that bug because another test's setup has already imported
`_modpath`; only a clean subprocess is a faithful test of the README command.
"""
from __future__ import annotations

import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import _modpath  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(_modpath.__file__)))

COMMANDS = (
    (
        "source_catalog",
        [
            "pipeline/assets/source_catalog.py",
            "pipeline/catalogs/overlay_sources.json",
        ],
    ),
    ("asset_registry_help", ["pipeline/assets/asset_registry.py", "--help"]),
)


@pytest.mark.parametrize("name,argv", COMMANDS, ids=[name for name, _ in COMMANDS])
def test_readme_step_3_cli_bootstrap_is_self_contained(name: str, argv: list[str]):
    """The direct CLI entry must not depend on an ambient PYTHONPATH.

    This is the failure mode README step 3 hits on a fresh clone: the script
    starts from the repository root and imports `appearance_manifest` before
    `pipeline/` is on sys.path.  The subprocess is deliberately run with
    `PYTHONPATH` removed, because pytest's own process cannot prove this.
    """
    del name
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    result = subprocess.run(
        [sys.executable, *argv],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "ModuleNotFoundError" not in result.stderr
