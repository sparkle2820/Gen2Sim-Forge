#!/usr/bin/env python3
"""Backup and incremental restore of an object directory.

"Restored" is the precondition of every swap condition, so it is checked, not
assumed.  The test edits each kind of file a swap touches -- XML, visual msh,
texture -- and adds the ``collision_coacd/`` directory a swap creates, then requires
``diff_objects`` to see all of it and ``restore`` to leave nothing behind.  Textures
are in the list because a round once "restored" without them (C6).
"""
from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _modpath import setup as _setup  # noqa: E402

_setup()

pytest.importorskip("trimesh")
pytest.importorskip("PIL")

import libero_asset_backup as BK  # noqa: E402
from synthetic_libero_object import build_object  # noqa: E402


def test_diff_sees_every_touched_kind_and_restore_clears_it(tmp_path):
    assets, backup = tmp_path / "assets", tmp_path / "backup"
    xml = build_object(assets)
    assert BK.backup_once(assets, backup) and not BK.backup_once(assets, backup)
    assert BK.diff_objects(assets, backup, ["toy_bottle"]) == []

    xml.write_text(xml.read_text().replace("0.95 0.3 0.1", "0.5 0.3 0.1"))
    (xml.parent / "visual" / "body_vis.msh").write_bytes(b"\0" * 16)
    (xml.parent / "label.png").write_bytes(b"not a png")
    (xml.parent / "collision_coacd").mkdir()
    diff = BK.diff_objects(assets, backup, ["toy_bottle"])
    assert len(diff) == 4 and any(d.endswith("collision_coacd") for d in diff)

    counts = BK.restore(assets, backup, ["toy_bottle"])
    assert counts == {"restored_files": 3, "removed_dirs": 1}
    assert BK.diff_objects(assets, backup, ["toy_bottle"]) == []


def test_unknown_object_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        BK.object_dir(tmp_path, "nope")


def test_runtime_object_wins_over_same_named_scene_copy(tmp_path):
    """LIBERO loads BlackBook from turbosquid_objects, not its scene copy."""
    scene = tmp_path / "scenes" / "black_book"
    runtime = tmp_path / "turbosquid_objects" / "black_book"
    scene.mkdir(parents=True)
    runtime.mkdir(parents=True)
    assert BK.object_dir(tmp_path, "black_book") == runtime


def test_scene_copy_is_not_an_operable_object(tmp_path):
    (tmp_path / "scenes" / "black_book").mkdir(parents=True)
    with pytest.raises(FileNotFoundError):
        BK.object_dir(tmp_path, "black_book")


def test_two_runtime_objects_with_the_same_name_are_ambiguous(tmp_path):
    (tmp_path / "turbosquid_objects" / "book").mkdir(parents=True)
    (tmp_path / "custom_objects" / "book").mkdir(parents=True)
    with pytest.raises(ValueError, match="ambiguous.*book"):
        BK.object_dir(tmp_path, "book")


def test_diff_and_restore_follow_runtime_object_with_scene_copy(tmp_path):
    """A clean scene copy must not hide an edited runtime asset from status."""
    assets, backup = tmp_path / "assets", tmp_path / "backup"
    scene = assets / "scenes" / "black_book"
    runtime = assets / "turbosquid_objects" / "black_book"
    scene.mkdir(parents=True)
    runtime.mkdir(parents=True)
    (scene / "black_book.xml").write_text("scene original")
    (runtime / "black_book.xml").write_text("runtime original")
    BK.backup_once(assets, backup)
    (runtime / "black_book.xml").write_text("runtime swapped")

    assert BK.diff_objects(assets, backup, ["black_book"]) == [str(runtime / "black_book.xml")]
    assert BK.restore(assets, backup, ["black_book"]) == {"restored_files": 1, "removed_dirs": 0}
    assert (runtime / "black_book.xml").read_text() == "runtime original"
    assert (scene / "black_book.xml").read_text() == "scene original"
