"""MJCF-level collision identity tests.

The unit is one compiled collision scheme, not one leftover ``*_col.obj`` file.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _modpath import setup as _modpath_setup; _modpath_setup()
import asset_registry as AR


def _write(path, collision_geoms, *, visual_size="1 1 1"):
    path.write_text(
        "<mujoco><worldbody><body>"
        f'<geom name="visual" type="box" size="{visual_size}" '
        'contype="0" conaffinity="0" group="1"/>'
        + collision_geoms
        + "</body></worldbody></mujoco>",
        encoding="utf-8",
    )


def _hasher():
    fn = getattr(AR, "mjcf_collision_scheme", None)
    assert callable(fn), (
        "collision audit still counts loose *_col files instead of compiled MJCF schemes")
    return fn


def test_compiled_collision_scheme_ignores_names_order_and_visual_only_changes(tmp_path):
    fn = _hasher()
    a = tmp_path / "a.xml"
    b = tmp_path / "b.xml"
    _write(
        a,
        '<geom name="left" type="box" pos="-1 0 0" size=".1 .2 .3"/>'
        '<geom name="right" type="sphere" pos="1 0 0" size=".4"/>',
        visual_size="1 1 1",
    )
    _write(
        b,
        '<geom name="renamed-right" type="sphere" pos="1 0 0" size=".4"/>'
        '<geom name="renamed-left" type="box" pos="-1 0 0" size=".1 .2 .3"/>',
        visual_size="9 9 9",
    )
    one = fn(str(a))
    two = fn(str(b))
    assert one["collision_hash"] == two["collision_hash"]
    assert one["collision_geom_count"] == two["collision_geom_count"] == 2


def test_compiled_collision_scheme_changes_when_collision_geometry_changes(tmp_path):
    fn = _hasher()
    a = tmp_path / "a.xml"
    b = tmp_path / "b.xml"
    _write(a, '<geom type="box" pos="0 0 0" size=".1 .2 .3"/>')
    _write(b, '<geom type="box" pos="0 0 .01" size=".1 .2 .3"/>')
    assert fn(str(a))["collision_hash"] != fn(str(b))["collision_hash"]


def test_local_mjcf_audit_reports_failures_instead_of_dropping_them(tmp_path):
    audit = getattr(AR, "audit_mjcf_collision_library", None)
    assert callable(audit), "there is no fail-closed MJCF collision library audit"
    good = tmp_path / "good.xml"
    bad = tmp_path / "bad.xml"
    _write(good, '<geom type="box" size=".1 .2 .3"/>')
    bad.write_text("<mujoco>", encoding="utf-8")
    report = audit([str(good), str(bad)], loose_collision_parts=[])
    assert report["input_mjcf_files"] == 2
    assert report["measured_schemes"] == 1
    assert report["failed_schemes"] == 1
    assert report["failures"][0]["path"].endswith("bad.xml")
