#!/usr/bin/env python3
"""Tests for the release assembler -- the producer that made contracts.py real.

Before this existed, `ReleaseManifest`, `SuccessRewardContract` and
`compose_action_spec` had no caller and could all have been deleted for free.

What these pin is the refusals. An assembler that happily emits a release with
empty sections is worse than none: "no assets" and "assets never collected"
serialise identically, and the reader cannot tell which they are holding.
"""
import json
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from _modpath import setup as _modpath_setup; _modpath_setup()
from contracts import ReleaseManifest  # noqa: E402

BASE = ["--control_freq_hz", "20", "--substeps", "25", "--chunk_len", "8",
        "--action_min=-1,-1,-1,-1,-1,-1", "--action_max=1,1,1,1,1,1",
        "--max_episode_steps", "528"]


def _corpus(tmp, *, with_spec=True, resolution=256, suite="libero_x"):
    os.makedirs(os.path.join(tmp, "data", suite), exist_ok=True)
    open(os.path.join(tmp, "data", suite, "task0.parquet"), "wb").write(b"payload")
    doc = {"schema_version": 1, "resolution": resolution,
           "build_record": {"suite": suite, "tasks": ["t0"], "backend": "mjwarp",
                            "frame_stride": 1, "action_source": "demo",
                            "gate_results": {}, "gate_config": {},
                            "backend_config": {"resolution": resolution},
                            "mixed_domain": False, "episode_domain": {}}}
    if with_spec:
        doc["observation_spec"] = {
            "main_camera": "agentview", "wrist_camera": "robot0_eye_in_hand",
            "image": {"hflip": True, "vflip": False, "height": resolution,
                      "width": resolution, "channels": 3, "dtype": "uint8"},
            "proprio_layout": ["a", "b", "c", "d", "e", "f", "g", "h"]}
    json.dump(doc, open(os.path.join(tmp, f"manifest_{suite}.json"), "w"))
    return tmp


def _run(tmp, *extra):
    out = os.path.join(tmp, "release.json")
    proc = subprocess.run(
        [sys.executable, os.path.join(HERE, "assemble_release.py"),
         "--corpus_root", tmp, "--name", "t", "--out", out, *BASE, *extra],
        capture_output=True, text=True)
    return proc, out


def test_unacknowledged_empty_assets_is_refused(tmp_path):
    proc, _ = _run(_corpus(str(tmp_path)), "--no_fixtures")
    assert proc.returncode != 0
    assert "serialise identically" in proc.stdout + proc.stderr


def test_unacknowledged_empty_fixtures_is_refused(tmp_path):
    proc, _ = _run(_corpus(str(tmp_path)), "--no_assets")
    assert proc.returncode != 0
    assert "no_fixtures" in proc.stdout + proc.stderr


def test_acknowledged_empty_sections_succeed(tmp_path):
    proc, out = _run(_corpus(str(tmp_path)), "--no_assets", "--no_fixtures")
    assert proc.returncode == 0, proc.stderr
    rel = ReleaseManifest.from_json(out)
    assert rel.assets == {} and rel.fixtures == {}
    assert rel.observation_spec_asserted is None      # it was read, not asserted


def test_builds_are_referenced_by_content_hash(tmp_path):
    tmp = _corpus(str(tmp_path))
    proc, out = _run(tmp, "--no_assets", "--no_fixtures")
    assert proc.returncode == 0, proc.stderr
    rel = ReleaseManifest.from_json(out)
    assert any(k.endswith("task0.parquet") for k in rel.builds)
    # every value is a hex digest, not a path
    for k, v in rel.builds.items():
        assert len(v) == 64 and all(c in "0123456789abcdef" for c in v), (k, v)


def test_a_changed_artifact_fails_verification(tmp_path):
    tmp = _corpus(str(tmp_path))
    proc, out = _run(tmp, "--no_assets", "--no_fixtures")
    assert proc.returncode == 0
    rel = ReleaseManifest.from_json(out)
    target = os.path.join(tmp, "data", "libero_x", "task0.parquet")
    open(target, "wb").write(b"replaced")
    with pytest.raises(ValueError, match="changed under the release"):
        rel.verify_references(
            lambda kind, name: target if name.endswith("task0.parquet")
            else os.path.join(tmp, "manifest_libero_x.json"))


def test_pre_contract_builds_need_an_explicit_assertion(tmp_path):
    proc, _ = _run(_corpus(str(tmp_path), with_spec=False),
                   "--no_assets", "--no_fixtures")
    assert proc.returncode != 0
    assert "predate contracts.py" in proc.stdout + proc.stderr


def test_assertion_without_a_reason_is_refused(tmp_path):
    """An unexplained assertion is indistinguishable from a guess."""
    proc, _ = _run(_corpus(str(tmp_path), with_spec=False),
                   "--no_assets", "--no_fixtures", "--assert_observation_spec")
    assert proc.returncode != 0
    assert "requires --assertion_reason" in proc.stdout + proc.stderr


def test_assertion_is_recorded_as_an_assertion(tmp_path):
    """"We recorded this" and "we believe this" must not serialise the same."""
    proc, out = _run(_corpus(str(tmp_path), with_spec=False),
                     "--no_assets", "--no_fixtures", "--assert_observation_spec",
                     "--assertion_reason", "audited every transform site")
    assert proc.returncode == 0, proc.stderr
    rel = ReleaseManifest.from_json(out)
    assert rel.observation_spec_asserted == "audited every transform site"


def test_builds_disagreeing_on_resolution_are_refused(tmp_path):
    tmp = str(tmp_path)
    _corpus(tmp, resolution=256, suite="libero_a")
    _corpus(tmp, resolution=128, suite="libero_b")
    proc, _ = _run(tmp, "--no_assets", "--no_fixtures")
    assert proc.returncode != 0
    assert "not one" in proc.stdout + proc.stderr


def test_code_provenance_survives_the_round_trip(tmp_path):
    """`commit` alone lies when the tree is dirty -- observed on the run machine,
    where it pointed at an unrelated HEAD while `module_sha256` matched the file
    that actually ran, byte for byte."""
    proc, out = _run(_corpus(str(tmp_path)), "--no_assets", "--no_fixtures")
    assert proc.returncode == 0
    rel = ReleaseManifest.from_json(out)
    assert len(rel.code.module_sha256) == 64
    assert isinstance(rel.code.dirty, bool)


if __name__ == "__main__":
    sys.exit(subprocess.call([sys.executable, "-m", "pytest", "-q", __file__]))
