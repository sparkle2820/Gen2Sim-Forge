#!/usr/bin/env python3
"""A collision key must change when the parts are arranged differently.

Reported by the horizontal track on PR #2 (2026-09-15): `collision_hash` was
the sorted per-part `geometry_hash`es, and that hash centres and rms-normalises
its input, so each part's own pose was invisible.  Two decompositions with the
same part shapes in different places got the same key -- the same identity for
a different object, which is the failure an identity function exists to prevent.

These tests hold v2 to both sides of the contract: the arrangement must matter,
and the invariances v1 was built for (part order, and a rigid motion or uniform
scaling of the whole assembly) must survive.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _modpath import setup as _setup  # noqa: E402

_setup()

from asset_registry import (  # noqa: E402
    COLLISION_HASH_VERSION, collision_hash, geometry_hash)

# A unit cube, written as an OBJ.  Distinct edge lengths would make the shape
# hash itself carry orientation, which would hide what these tests are about;
# the cube keeps the per-part term constant so only the arrangement varies.
_CUBE = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                  [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype=float)
_FACES = [(1, 2, 3), (1, 3, 4), (5, 7, 6), (5, 8, 7), (1, 5, 6), (1, 6, 2),
          (2, 6, 7), (2, 7, 3), (3, 7, 8), (3, 8, 4), (4, 8, 5), (4, 5, 1)]


def _write_obj(path, verts) -> str:
    lines = ["v %.9f %.9f %.9f" % tuple(v) for v in np.asarray(verts, float)]
    lines += ["f %d %d %d" % f for f in _FACES]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)


def _two_boxes(tmp_path, second_offset, tag, rotation=None):
    """Two unit cubes, the second one placed at `second_offset`."""
    a = _write_obj(tmp_path / f"{tag}_a.obj", _CUBE)
    second = _CUBE if rotation is None else _CUBE @ np.asarray(rotation, float).T
    b = _write_obj(tmp_path / f"{tag}_b.obj", second + np.asarray(second_offset, float))
    return [a, b]


def test_moving_one_part_relative_to_the_other_changes_the_key(tmp_path):
    """The reported defect: v1 returned the same key for both of these."""
    near = _two_boxes(tmp_path, (2.0, 0.0, 0.0), "near")
    far = _two_boxes(tmp_path, (9.0, 0.0, 0.0), "far")
    assert geometry_hash(near[0]) == geometry_hash(far[0])
    assert geometry_hash(near[1]) == geometry_hash(far[1]), (
        "per-part hashes are equal, which is exactly why v1 could not tell these apart")
    assert collision_hash(near) != collision_hash(far)


def test_moving_a_part_sideways_changes_the_key(tmp_path):
    """Not only distance: the direction of the offset is part of the arrangement."""
    along_x = _two_boxes(tmp_path, (3.0, 0.0, 0.0), "x")
    diagonal = _two_boxes(tmp_path, (3.0 / np.sqrt(2), 3.0 / np.sqrt(2), 0.0), "d")
    assert collision_hash(along_x) != collision_hash(diagonal)


def test_rotating_one_part_in_place_changes_the_key(tmp_path):
    """A part rotated about its own centroid keeps its `geometry_hash`, so this
    is the second half of the same blind spot."""
    c, s = np.cos(0.4), np.sin(0.4)
    upright = _two_boxes(tmp_path, (3.0, 0.0, 0.0), "up")
    tilted = _two_boxes(tmp_path, (3.0, 0.0, 0.0), "tilt",
                        rotation=[[c, -s, 0], [s, c, 0], [0, 0, 1]])
    assert geometry_hash(upright[1]) == geometry_hash(tilted[1])
    assert collision_hash(upright) != collision_hash(tilted)


def test_part_order_still_does_not_matter(tmp_path):
    """v1's invariance, kept: a reordered directory listing must not mint a key."""
    parts = _two_boxes(tmp_path, (2.0, 1.0, 0.0), "order")
    assert collision_hash(parts) == collision_hash(list(reversed(parts)))


def test_moving_the_whole_assembly_does_not_change_the_key(tmp_path):
    """The invariance v1 was built for: where the decomposition sits, and how
    big it is, are not its identity."""
    here = _two_boxes(tmp_path, (2.0, 1.0, 0.0), "here")
    rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    moved = [
        _write_obj(tmp_path / "moved_a.obj", (_CUBE * 3.0) @ rot.T + [10.0, -4.0, 7.0]),
        _write_obj(tmp_path / "moved_b.obj",
                   ((_CUBE + [2.0, 1.0, 0.0]) * 3.0) @ rot.T + [10.0, -4.0, 7.0]),
    ]
    assert collision_hash(here) == collision_hash(moved)


def test_the_same_occupied_space_cut_into_different_parts_differs(tmp_path):
    """The per-part term still carries information: one file holding both cubes
    has the same combined point set as two files holding one each."""
    both = np.concatenate([_CUBE, _CUBE + [2.0, 0.0, 0.0]])
    one_file = tmp_path / "both.obj"
    lines = ["v %.9f %.9f %.9f" % tuple(v) for v in both]
    lines += ["f %d %d %d" % f for f in _FACES]
    lines += ["f %d %d %d" % tuple(i + 8 for i in f) for f in _FACES]
    one_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    two = _two_boxes(tmp_path, (2.0, 0.0, 0.0), "split")
    assert collision_hash([str(one_file)]) != collision_hash(two)


def test_a_v1_key_cannot_collide_with_a_v2_key(tmp_path):
    """The version is in the hash input, so the two schemes cannot agree by
    accident -- the hardest kind of wrong to find."""
    import hashlib

    parts = _two_boxes(tmp_path, (2.0, 0.0, 0.0), "ver")
    v1 = hashlib.sha256(
        "|".join(sorted(geometry_hash(p) for p in parts)).encode()).hexdigest()[:16]
    assert collision_hash(parts) != v1
    assert COLLISION_HASH_VERSION == 2


def test_a_single_part_still_works_and_is_stable(tmp_path):
    """`ingest_duobench` passes exactly one hull."""
    only = _write_obj(tmp_path / "one.obj", _CUBE)
    assert collision_hash([only]) == collision_hash([only])
    assert len(collision_hash([only])) == 16


def test_an_empty_decomposition_is_still_refused():
    with pytest.raises(ValueError, match="at least one part"):
        collision_hash([])
