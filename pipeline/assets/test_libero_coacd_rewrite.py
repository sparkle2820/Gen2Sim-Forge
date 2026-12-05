#!/usr/bin/env python3
"""Collision rebuilt from the visual mesh, reproducibly, one object per process.

Two contracts: the hulls replace the ``group=0`` geoms and inherit their contact
attributes, and the result does not depend on how many objects ran in parallel --
the 18-object build gave 427 hulls on three separate builds (decision.md §61).
Real CoACD is required: its multithreaded non-determinism is the reason the
single-thread rule exists, so a fake would test nothing.  Run with
``OMP_NUM_THREADS=1``; otherwise the module refuses and these tests skip loudly.
"""
from __future__ import annotations

import os
import shutil
import sys
import xml.etree.ElementTree as ET

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _modpath import setup as _setup  # noqa: E402

_setup()

pytest.importorskip("trimesh")
pytest.importorskip("coacd")
if os.environ.get("OMP_NUM_THREADS") != "1":
    pytest.skip("CoACD tests need OMP_NUM_THREADS=1 set before Python starts", allow_module_level=True)

import libero_coacd_rewrite as CR  # noqa: E402
from synthetic_libero_object import build_object  # noqa: E402


def test_hulls_replace_collision_and_keep_contact_attributes(tmp_path):
    xml = build_object(tmp_path)
    res = CR.rewrite_object_xml(xml)
    assert res.hulls and res.hulls >= 1 and res.removed == 1
    root = ET.parse(xml).getroot()
    col = [g for g in root.iter("geom") if g.get("group") == "0"]
    assert len(col) == res.hulls and all(g.get("type") == "mesh" for g in col)
    assert {g.get("friction") for g in col} == {"0.95 0.3 0.1"}
    assert all((xml.parent / "collision_coacd" / f"{g.get('mesh')}.obj").exists() for g in col)


def test_parallel_build_matches_serial_build(tmp_path):
    a = build_object(tmp_path / "a"); b = build_object(tmp_path / "b")
    serial = CR.rewrite_object_xml(a)
    par = CR.rewrite_many([b], workers=2)
    assert par[0].hulls == serial.hulls
    for f in sorted((a.parent / "collision_coacd").glob("*.obj")):
        assert f.read_bytes() == (b.parent / "collision_coacd" / f.name).read_bytes()


def test_refuses_without_single_thread(monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    with pytest.raises(RuntimeError, match="OMP_NUM_THREADS=1"):
        CR.require_single_thread()
