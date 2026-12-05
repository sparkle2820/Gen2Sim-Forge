"""Structural checks on the shim itself, before it is wired into the evaluator.

Deliberately does NOT re-test TurboVLABatchPolicy (test_turbovla_batch_policy.py
already asserts B=1 bit-identity, no cross-talk, and no growth with B).  What is
new here is the FORMAT CONVERSION and the three guards -- the places where a
mistake lets the policy run and quietly fail every episode.

Each guard test is written so that removing the guard makes it fail.
"""
import os
import sys
import numpy as np
import torch

# 走到名为 `pipeline` 的那一层再插入，不数 dirname 层数——这些文件在 2026-09-04
# 的拆分里从 pipeline/ 下一层挪到了两层，写死的两层 dirname 就落在了
# pipeline/legacy/ 上，_modpath 从此找不到。
_p = os.path.abspath(__file__)
while os.path.basename(_p) != "pipeline" and _p != "/":
    _p = os.path.dirname(_p)
sys.path.insert(0, _p)

from _modpath import setup as _modpath_setup; _modpath_setup()
sys.path.insert(0, "$SCRIPTS")
from mjwarp_turbovla_policy import MJWarpTurboVLAPolicy   # noqa: E402


class _StubInner:
    """Mirrors TurboVLAPolicy: a plain wrapper whose network lives in `.model`.

    The first version of this stub exposed an nn.Module directly as `.policy`,
    which let a real bug through -- the shim handed the WRAPPER to the
    evaluator's parameter probe and only failed on the box with
    `'TurboVLAPolicy' object has no attribute 'parameters'`.  A stub has to
    mirror the shape it stands in for, or the test is decoration.
    """
    def __init__(self):
        self.model = torch.nn.Linear(1, 1)


class _StubBatchPolicy:
    """Records what it was handed; returns a deterministic ramp."""
    def __init__(self):
        self.calls = []
        self.policy = _StubInner()

    def act(self, primary, wrist, instructions, states, execute_steps=None):
        self.calls.append(dict(primary=primary, wrist=wrist,
                               instructions=list(instructions), states=states,
                               execute_steps=execute_steps))
        n = len(primary)
        return np.tile(np.arange(execute_steps * 7, dtype=np.float32)
                       .reshape(execute_steps, 7), (n, 1, 1))


def _mk(n=4, h=8, w=8):
    stub = _StubBatchPolicy()
    pol = MJWarpTurboVLAPolicy(stub, device=torch.device("cpu"),
                               compute_dtype=torch.float32)
    main = torch.rand(n, 3, h, w)
    wrist = torch.rand(n, 3, h, w)
    prop = torch.rand(n, 8)
    return stub, pol, main, wrist, prop


def test_image_conversion_is_uint8_hwc_and_contiguous():
    stub, pol, main, wrist, prop = _mk()
    pol.encode_observation(main, wrist, prop, "pick up the bowl",
                           observation_source="mjwarp")
    pol.action_chunk(None)
    got = stub.calls[0]["primary"]
    assert got.dtype == np.uint8, got.dtype
    assert got.shape == (4, 8, 8, 3), got.shape
    assert got.flags["C_CONTIGUOUS"], "non-contiguous array reaches the policy"
    # value round-trip: float [0,1] -> uint8
    expect = (main[0, :, 0, 0].numpy() * 255).round().clip(0, 255).astype(np.uint8)
    assert np.array_equal(got[0, 0, 0], expect), (got[0, 0, 0], expect)


def test_one_instruction_per_world():
    stub, pol, main, wrist, prop = _mk(n=5)
    pol.encode_observation(main, wrist, prop, "task text")
    pol.action_chunk(None)
    assert stub.calls[0]["instructions"] == ["task text"] * 5


def test_latent_is_refused():
    """Paired-episode noise cannot apply to TurboVLA; absorbing it would report
    a pairing that never happened."""
    _, pol, main, wrist, prop = _mk()
    pol.encode_observation(main, wrist, prop, "t")
    try:
        pol.action_chunk(None, latent=torch.zeros(4, 12, 7))
    except ValueError as e:
        assert "paired" in str(e).lower(), e
    else:
        raise AssertionError("a latent was silently ignored")


def test_stash_is_single_use():
    _, pol, main, wrist, prop = _mk()
    pol.encode_observation(main, wrist, prop, "t")
    pol.action_chunk(None)
    try:
        pol.action_chunk(None)
    except RuntimeError as e:
        assert "stale" in str(e).lower() or "fresh" in str(e).lower(), e
    else:
        raise AssertionError("stale observations were reused")


def test_batch_mismatch_is_caught():
    _, pol, main, wrist, prop = _mk(n=4)
    try:
        pol.encode_observation(main, wrist[:3], prop, "t")
    except ValueError as e:
        assert "batch mismatch" in str(e), e
    else:
        raise AssertionError("mismatched batch accepted")


def test_action_shape_and_horizon():
    _, pol, main, wrist, prop = _mk(n=3)
    pol.encode_observation(main, wrist, prop, "t")
    out = pol.action_chunk(None)
    assert out.shape == (3, pol.action_horizon, pol.action_dim), out.shape
    assert pol.action_horizon == 12, "TurboVLA protocol is chunk 12"


def test_unknown_transform_refused():
    try:
        MJWarpTurboVLAPolicy(_StubBatchPolicy(), device=torch.device("cpu"),
                             image_transform="definitely_not_a_transform")
    except ValueError as e:
        assert "unknown image_transform" in str(e), e
    else:
        raise AssertionError("an unknown image transform was accepted")


def test_probe_resolves_a_real_module():
    """The evaluator calls next(policy.noise_pred_net.parameters()); handing back
    a non-Module wrapper is what broke the first live run."""
    _, pol, _, _, _ = _mk()
    assert next(pol.noise_pred_net.parameters()) is not None
    assert next(pol.parameters()) is not None


def test_probe_rejects_missing_module():
    class _Bad:
        pass
    class _BadBatch:
        policy = _Bad()
    try:
        MJWarpTurboVLAPolicy(_BadBatch(), device=torch.device("cpu"))
    except TypeError as e:
        assert "nn.Module" in str(e), e
    else:
        raise AssertionError("a wrapper without .model was accepted")


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for f in fns:
        f()
        print("  PASS %s" % f.__name__)
    print("%d/%d passed" % (len(fns), len(fns)))
