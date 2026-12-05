#!/usr/bin/env python3
"""H0y P4: a refused asset is a structured rejection, not a crash.

Three defects used to abort the whole asset with a traceback, even though each
one is a predictable producer verdict:

    SOURCE_DEFECT          the archive has no textured.obj
    COACD_REPAIR_REFUSED   coacd declined to publish a part (convexity repair)
    MJCF_DEGENERATE_PART   MuJoCo refuses a part whose mesh volume is too small

These tests run no real CoACD and no real MuJoCo: the boundaries are the cache
criterion, the exception mapping and the manifest bookkeeping.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import sys
import tarfile
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from _modpath import setup as _modpath_setup; _modpath_setup()

import ingest_ycb as IY

REPAIR_MESSAGE = (
    "python coacd_asset_pipeline.py failed:\n"
    "[CoACD] [info] threshold 0.05\n"
    "RuntimeError: numerical convexity repair exceeds limits: "
    '{"accepted": false, "violations": ["surface_gap_over_scale"], '
    '"surface_gap_over_scale": 0.0116, "scale": 0.0284}')


def _obj(tmp_path: Path) -> Path:
    path = tmp_path / "textured.obj"
    path.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    return path


def _write_index(root: Path, asset: str = "a") -> None:
    (root / "assets" / asset).mkdir(parents=True, exist_ok=True)
    (root / "index.json").write_text(json.dumps(
        {"assets": [{"asset": asset, "parts": [],
                     "parameters": {"threshold": 0.05}}]}))


def test_coacd_rebuilds_a_directory_that_has_no_index(tmp_path, monkeypatch):
    obj, work = _obj(tmp_path), tmp_path / "work"
    root = work / "coacd" / "x" / "t0.05"
    root.mkdir(parents=True)
    (root / "stale.txt").write_text("left over from an interrupted run")
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        _write_index(root)
        return "ok"

    monkeypatch.setattr(IY, "_run", fake_run)
    with contextlib.suppress(Exception):          # downstream fake data is not the point
        IY._run_one_coacd(0.05, obj, work, "x")
    assert len(calls) == 1, "a cache directory without index.json must be rebuilt"
    assert not (root / "stale.txt").exists(), "the partial directory must be removed first"


def test_coacd_reuses_a_directory_that_has_an_index(tmp_path, monkeypatch):
    obj, work = _obj(tmp_path), tmp_path / "work"
    root = work / "coacd" / "x" / "t0.05"
    _write_index(root)
    calls = []
    monkeypatch.setattr(IY, "_run", lambda cmd, **kw: calls.append(cmd))
    with contextlib.suppress(Exception):
        IY._run_one_coacd(0.05, obj, work, "x")
    assert calls == [], "an indexed decomposition must not be recomputed"


def test_repair_refused_is_returned_as_an_attempt(tmp_path, monkeypatch):
    obj, work = _obj(tmp_path), tmp_path / "work"

    def fake_run(cmd, **kw):
        raise RuntimeError(REPAIR_MESSAGE)

    monkeypatch.setattr(IY, "_run", fake_run)
    attempt = IY._run_one_coacd(0.05, obj, work, "x")
    assert attempt["status"] == "REPAIR_REFUSED"
    assert attempt["part_count"] == 0
    assert attempt["parts"] == []
    assert attempt["gate"] is None
    assert attempt["rec"] is None
    assert attempt["under"] is None and attempt["over"] is None
    assert attempt["normalized_hausdorff"] is None
    assert "surface_gap_over_scale" in attempt["detail"]
    expected = hashlib.sha256(
        json.dumps(IY.coacd_args_for(0.05), sort_keys=True).encode()).hexdigest()
    assert attempt["params_sha"] == expected


def test_other_runtime_errors_still_propagate(tmp_path, monkeypatch):
    obj, work = _obj(tmp_path), tmp_path / "work"

    def fake_run(cmd, **kw):
        raise RuntimeError("boom")

    monkeypatch.setattr(IY, "_run", fake_run)
    with pytest.raises(RuntimeError, match="boom"):
        IY._run_one_coacd(0.05, obj, work, "x")


def test_main_records_an_archive_without_a_mesh_as_source_defect(tmp_path, monkeypatch, capsys):
    root_in = tmp_path / "in"
    root_in.mkdir()
    tgz = root_in / "999_probe_google_16k.tgz"
    payload = tmp_path / "readme.txt"
    payload.write_text("this archive has no textured.obj\n")
    with tarfile.open(tgz, "w:gz") as tf:
        tf.add(payload, arcname="readme.txt")

    out = tmp_path / "999.manifest.json"
    monkeypatch.setattr(sys, "argv", [
        "ingest_ycb.py", "--ycb-root", str(root_in), "--work", str(tmp_path / "work"),
        "--registry", str(tmp_path / "registry.json"), "--out", str(out)])
    IY.main()

    printed = capsys.readouterr().out
    assert "ingested 0 / 1;  failures: 0;  rejected: 1" in printed
    manifest = json.loads(out.read_text())
    notes = manifest["notes"]
    notes = json.loads(notes) if isinstance(notes, str) else notes
    assert notes["failures"] == []
    assert len(notes["rejections"]) == 1
    assert notes["rejections"][0]["reason_code"] == "SOURCE_DEFECT"
    assert notes["rejections"][0]["archive"] == tgz.name
    assert manifest["assets"] == {}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
