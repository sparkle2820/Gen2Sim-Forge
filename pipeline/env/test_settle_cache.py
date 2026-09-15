#!/usr/bin/env python3
"""Tests for the shared settle state.

The cache exists so a paired A/B starts from identical conditions rather than
from two runs of a physics step that is not bit-reproducible between processes.
Its whole value therefore rests on one property: restoring must be exact, and
restoring the WRONG cache must fail loudly. A cache that quietly restores
another draw would leave the manifest saying "paired" while the policy looks at
a different scene -- the same shape of defect as a config key nothing reads.
"""
import os
import sys

import numpy as np
import pytest

_p = os.path.abspath(__file__)
while os.path.basename(_p) != "pipeline":
    _parent = os.path.dirname(_p)
    if _parent == _p:
        raise RuntimeError("could not locate the pipeline/ root from %s" % __file__)
    _p = _parent
sys.path.insert(0, _p)
sys.path.insert(0, os.path.join(_p, "env"))

from settle_cache import SCHEMA, fingerprint, load, save  # noqa: E402


class FakeEnv:
    """Just the two methods the cache uses, with the same per-world semantics."""

    def __init__(self, n=4, nq=7, nv=6):
        self.qpos = np.arange(n * nq, dtype=np.float64).reshape(n, nq)
        self.qvel = np.zeros((n, nv), dtype=np.float64)
        self.ctrl = np.full((n, 3), 0.5, dtype=np.float64)

    def snapshot_worlds(self, idx):
        idx = np.asarray(idx, dtype=np.int64)
        return {"qpos": self.qpos[idx].copy(), "qvel": self.qvel[idx].copy(),
                "ctrl": self.ctrl[idx].copy()}

    def restore_worlds(self, snap, idx):
        idx = np.asarray(idx, dtype=np.int64)
        self.qpos[idx] = snap["qpos"]
        self.qvel[idx] = snap["qvel"]
        self.ctrl[idx] = snap["ctrl"]


def test_a_restored_world_is_bit_identical(tmp_path):
    env = FakeEnv()
    idx = np.array([0, 1, 2, 3])
    pre = env.qpos.copy()
    env.qpos += 0.037          # stand in for settle()
    env.qvel += 0.004
    settled_q, settled_v = env.qpos.copy(), env.qvel.copy()
    save(env, tmp_path / "s.npz", idx, pre)

    other = FakeEnv()          # a second process, same draw, no settle
    load(other, tmp_path / "s.npz", idx, pre)
    assert other.qpos.tobytes() == settled_q.tobytes()
    assert other.qvel.tobytes() == settled_v.tobytes()


def test_the_cache_carries_every_field_the_snapshot_does(tmp_path):
    env = FakeEnv()
    pre = env.qpos.copy()
    env.ctrl[:] = 0.9
    got = save(env, tmp_path / "s.npz", np.arange(4), pre)
    assert got["fields"] == ["ctrl", "qpos", "qvel"]
    other = FakeEnv()
    load(other, tmp_path / "s.npz", np.arange(4), pre)
    assert other.ctrl.tobytes() == env.ctrl.tobytes()


def test_a_cache_for_another_draw_is_refused(tmp_path):
    env = FakeEnv()
    pre = env.qpos.copy()
    save(env, tmp_path / "s.npz", np.arange(4), pre)
    other_draw = pre.copy()
    other_draw[2, 0] += 1e-9          # a different bank entry, barely
    with pytest.raises(ValueError, match="different bank draw"):
        load(FakeEnv(), tmp_path / "s.npz", np.arange(4), other_draw)


def test_a_cache_of_the_wrong_size_is_refused(tmp_path):
    env = FakeEnv()
    pre = env.qpos.copy()
    save(env, tmp_path / "s.npz", np.arange(4), pre)
    with pytest.raises(ValueError, match="holds 4 worlds"):
        load(FakeEnv(), tmp_path / "s.npz", np.arange(2), pre[:2])


def test_a_foreign_schema_is_refused(tmp_path):
    p = tmp_path / "s.npz"
    np.savez(str(p), __schema__=np.array("something_else"),
             __idx__=np.arange(1), __pre__=np.array(["x"]),
             state__qpos=np.zeros((1, 7)))
    with pytest.raises(ValueError, match="expected %r" % SCHEMA):
        load(FakeEnv(), p, np.arange(1), np.zeros((1, 7)))


def test_save_rejects_a_fingerprint_list_that_does_not_match_the_worlds(tmp_path):
    env = FakeEnv()
    with pytest.raises(ValueError, match="one row per world"):
        save(env, tmp_path / "s.npz", np.arange(4), env.qpos[:2])


def test_fingerprint_is_the_qpos_and_nothing_else():
    a = np.array([1.0, 2.0, 3.0])
    assert fingerprint(a) == fingerprint(a.copy())
    assert fingerprint(a) == fingerprint(list(a))
    b = a.copy()
    b[1] = np.nextafter(2.0, 3.0)
    assert fingerprint(a) != fingerprint(b)
