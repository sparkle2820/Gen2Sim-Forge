#!/usr/bin/env python3
"""H0y V1: the renderer's background is a pure post-process.

These tests do not render: they pin the argument surface and the range checks
that run before any MuJoCo work.  The pixel-level proof lives in
`verify_v1_background.py` and its output is archived with the round.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import render_coacd_asset_compare as RC  # noqa: E402


def _argv(tmp_path, extra):
    a = tmp_path / "a.xml"
    b = tmp_path / "b.xml"
    a.write_text("<mujoco/>")
    b.write_text("<mujoco/>")
    return ["prog", "--original-mjcf", str(a), "--candidate-mjcf", str(b),
            "--output-dir", str(tmp_path / "out")] + extra


def test_default_background_is_light_neutral_grey(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", _argv(tmp_path, []))
    args = RC.parse_args()
    assert tuple(args.background_rgb) == RC.DEFAULT_BACKGROUND_RGB
    assert tuple(args.background_rgb) == (0.95, 0.95, 0.95)


def test_background_can_be_overridden(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", _argv(tmp_path, ["--background-rgb", "0", "0.5", "1"]))
    args = RC.parse_args()
    assert tuple(args.background_rgb) == (0.0, 0.5, 1.0)


@pytest.mark.parametrize("values", [("1.5", "0", "0"), ("0", "-0.1", "0")])
def test_out_of_range_background_is_refused(monkeypatch, tmp_path, values):
    monkeypatch.setattr(sys, "argv", _argv(tmp_path, ["--background-rgb", *values]))
    with pytest.raises(ValueError, match="background-rgb"):
        RC.main()


def test_out_of_range_collision_rgba_is_still_refused(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv",
                        _argv(tmp_path, ["--collision-rgba", "0", "1", "0", "2"]))
    with pytest.raises(ValueError, match="collision-rgba"):
        RC.main()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
