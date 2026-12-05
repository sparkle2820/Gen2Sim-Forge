#!/usr/bin/env python3
"""The swap entry point end to end on a synthetic object: swap, check, restore.

What is pinned is the sequence the round converged on and the refusals around it:
``swap`` will not start on a tree that differs from the backup, one bad object is
recorded without stopping the batch, and ``restore`` returns the tree to identical.
Real MuJoCo and CoACD run, because the load check and the collision rebuild are
steps of the contract, not side details.  Needs ``OMP_NUM_THREADS=1``.
"""
from __future__ import annotations

import json
import os
import sys

import pytest

_p = os.path.abspath(__file__)
while os.path.basename(_p) != "pipeline" and _p != "/":
    _p = os.path.dirname(_p)
sys.path.insert(0, _p)
from _modpath import setup as _setup  # noqa: E402

_setup()

pytest.importorskip("trimesh")
pytest.importorskip("mujoco")
pytest.importorskip("coacd")
if os.environ.get("OMP_NUM_THREADS") != "1":
    pytest.skip("the swap runs CoACD, which needs OMP_NUM_THREADS=1", allow_module_level=True)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_asset_swap as GS  # noqa: E402
import libero_asset_backup as BK  # noqa: E402
from synthetic_libero_object import build_object, build_source  # noqa: E402


def _setup_tree(tmp_path):
    assets, backup = tmp_path / "assets", tmp_path / "backup"
    build_object(assets)
    BK.backup_once(assets, backup)
    obj, png = build_source(tmp_path)
    man = tmp_path / "manifest.json"
    man.write_text(json.dumps({"objects": {
        "toy_bottle": {"mesh": str(obj), "texture": str(png), "generator": "hunyuan3d-2.1"}}}))
    return assets, backup, man


def test_swap_then_restore(tmp_path):
    assets, backup, man = _setup_tree(tmp_path)
    run = tmp_path / "run"
    rc = GS.main(["swap", "--assets", str(assets), "--backup", str(backup), "--manifest", str(man),
                  "--run-dir", str(run), "--workers", "1"])
    rows = json.loads((run / "swap.json").read_text())
    assert rc == 0 and rows["toy_bottle"]["ok"] and rows["toy_bottle"]["loads"]
    m = rows["toy_bottle"]["mass"]["toy_bottle.xml"]
    assert abs(m["got"] / m["target"] - 1) < 1e-3
    assert rows["toy_bottle"]["visual"]["texture_slot_borrowed"] == "tex-label"
    assert GS.main(["status", "--assets", str(assets), "--backup", str(backup), "--manifest", str(man)]) == 1
    assert GS.main(["restore", "--assets", str(assets), "--backup", str(backup), "--manifest", str(man)]) == 0


def test_swap_refuses_a_dirty_tree(tmp_path):
    assets, backup, man = _setup_tree(tmp_path)
    (BK.object_dir(assets, "toy_bottle") / "collision_coacd").mkdir()
    rc = GS.main(["swap", "--assets", str(assets), "--backup", str(backup), "--manifest", str(man),
                  "--run-dir", str(tmp_path / "run")])
    assert rc == 2


def test_one_bad_object_does_not_stop_the_batch(tmp_path):
    assets, backup, man = _setup_tree(tmp_path)
    spec = json.loads(man.read_text())
    spec["objects"]["toy_bottle"]["generator"] = "unmeasured-generator"
    man.write_text(json.dumps(spec))
    rc = GS.main(["swap", "--assets", str(assets), "--backup", str(backup), "--manifest", str(man),
                  "--run-dir", str(tmp_path / "run"), "--workers", "1"])
    rows = json.loads((tmp_path / "run" / "swap.json").read_text())
    assert rc == 1 and not rows["toy_bottle"]["ok"] and "KeyError" in rows["toy_bottle"]["error"]
