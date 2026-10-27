#!/usr/bin/env python3
"""Executed-path proofs for the render verifier's stock/clamp dispatch."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _modpath import setup as _modpath_setup; _modpath_setup()
import mjwarp_gl_clamp as CLAMP  # noqa: E402
import verify_ycb_mjwarp as VERIFY  # noqa: E402


class _FakeMJWarp:
    def __init__(self):
        self.stock_calls = 0

    def render(self, *_args):
        self.stock_calls += 1
        return "stock"


def test_clamp_arm_calls_patched_renderer_and_never_stock(monkeypatch):
    fake = _FakeMJWarp()
    patched_calls = []
    monkeypatch.setattr(
        CLAMP, "render",
        lambda *args: patched_calls.append(args) or "patched",
    )
    VERIFY._RENDER_CALLS.update(stock=0, gl_clamp=0)

    result = VERIFY.dispatch_render(fake, "m", "d", "rc", True)

    assert result == "patched"
    assert len(patched_calls) == 1
    assert fake.stock_calls == 0
    assert VERIFY._RENDER_CALLS == {"stock": 0, "gl_clamp": 1}


def test_stock_arm_calls_stock_renderer_and_never_patch(monkeypatch):
    fake = _FakeMJWarp()
    patched_calls = []
    monkeypatch.setattr(
        CLAMP, "render",
        lambda *args: patched_calls.append(args) or "patched",
    )
    VERIFY._RENDER_CALLS.update(stock=0, gl_clamp=0)

    result = VERIFY.dispatch_render(fake, "m", "d", "rc", False)

    assert result == "stock"
    assert patched_calls == []
    assert fake.stock_calls == 1
    assert VERIFY._RENDER_CALLS == {"stock": 1, "gl_clamp": 0}


def test_renderer_arm_rejects_typo_instead_of_guessing():
    assert VERIFY.requested_gl_clamp_order("1") is True
    assert VERIFY.requested_gl_clamp_order("true") is True
    assert VERIFY.requested_gl_clamp_order("0") is False
    assert VERIFY.requested_gl_clamp_order("false") is False
    try:
        VERIFY.requested_gl_clamp_order("tru")
    except ValueError as exc:
        assert "must be one of" in str(exc)
    else:
        raise AssertionError("misspelled renderer arm must be refused")


def test_nonfinite_simulation_is_a_failure_even_if_render_is_available():
    verdict = VERIFY.simulation_verdict({
        "finite": False,
        "nworld": 64,
        "steps": 200,
        "qpos_absmax": float("nan"),
        "qvel_absmax": float("inf"),
    })

    assert verdict["passed"] is False
    assert "cannot override" in verdict["detail"]


def test_finite_simulation_is_a_positive_record():
    verdict = VERIFY.simulation_verdict({
        "finite": True,
        "nworld": 64,
        "steps": 200,
        "qpos_absmax": 1.0,
        "qvel_absmax": 0.1,
    })

    assert verdict["passed"] is True
    assert verdict["measured"]["nworld"] == 64


def test_per_world_capacities_do_not_scale_with_world_count(monkeypatch):
    import sys
    import types
    import pytest

    class AllocationRecorded(Exception):
        pass

    calls = []

    def put_data(model, data, **kwargs):
        calls.append(kwargs)
        raise AllocationRecorded

    fake = types.SimpleNamespace(put_model=lambda model: model, put_data=put_data)
    monkeypatch.setitem(sys.modules, "mujoco_warp", fake)
    monkeypatch.setitem(sys.modules, "warp", types.SimpleNamespace())
    for worlds in (1, 64):
        with pytest.raises(AllocationRecorded):
            VERIFY.mjwarp_step_and_render(
                "model", "data", worlds, 0,
                nconmax_per_world=1024, njmax_per_world=2048)
    assert calls == [
        {"nworld": 1, "nconmax": 1024, "njmax": 2048},
        {"nworld": 64, "nconmax": 1024, "njmax": 2048},
    ]


def test_finite_state_with_transient_overflow_is_refused():
    row = {"finite": True, "overflow": 513, "overflow_by_world": [513, 0],
           "nworld": 2, "steps": 200, "nconmax_per_world": 512,
           "njmax_per_world": 512, "qpos_absmax": 1.0, "qvel_absmax": 0.1}
    verdict = VERIFY.simulation_verdict(row)
    assert verdict["passed"] is False
    assert verdict["measured"]["finite"] is True
    assert verdict["measured"]["overflow"] == 513
    assert "overflow bitmask=513" in verdict["detail"]
