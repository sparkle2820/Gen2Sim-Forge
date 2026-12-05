#!/usr/bin/env python3
"""The ``.msh`` writer and reader agree byte for byte, and refuse malformed input.

Round-tripping matters because the swap pipeline's identity control (C0) was
"read every LIBERO msh and write it back"; if that is not byte-identical, every
later difference in success rate could be the writer's.  The count check is pinned
because the only way to satisfy it wrongly -- welding seam vertices -- is the bug
that scrambled the round's textures (decision.md §58).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _modpath import setup as _setup  # noqa: E402

_setup()

from libero_msh import read_msh, write_msh  # noqa: E402


def _arrays(n=7, f=5, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.normal(size=(n, 3)), rng.normal(size=(n, 3)), rng.random((n, 2)),
            rng.integers(0, n, size=(f, 3)))


def test_round_trip_is_byte_identical(tmp_path):
    p1, p2 = tmp_path / "a.msh", tmp_path / "b.msh"
    write_msh(p1, *_arrays())
    m = read_msh(p1)
    write_msh(p2, m["vert"], m["norm"], m["uv"], m["face"])
    assert p1.read_bytes() == p2.read_bytes()
    V, N, UV, F = _arrays()
    assert np.allclose(m["vert"], V.astype("<f4")) and np.array_equal(m["face"], F)


def test_trailing_bytes_are_rejected(tmp_path):
    p = tmp_path / "a.msh"
    write_msh(p, *_arrays())
    p.write_bytes(p.read_bytes() + b"\0\0\0\0")
    with pytest.raises(ValueError, match="left after parsing"):
        read_msh(p)


def test_unequal_counts_point_at_seams_not_welding(tmp_path):
    V, N, UV, F = _arrays()
    with pytest.raises(ValueError, match="do NOT weld"):
        write_msh(tmp_path / "a.msh", V, N, UV[:-1], F)


def test_face_indices_out_of_range(tmp_path):
    V, N, UV, F = _arrays()
    F = F.copy(); F[0, 0] = len(V)
    with pytest.raises(ValueError, match="out of range"):
        write_msh(tmp_path / "a.msh", V, N, UV, F)
