#!/usr/bin/env python3
"""The sweep must refuse to extend a table that was built with other parameters.

Why this guard exists
---------------------
`sweep_mesh` resumes by threshold value alone:

    done = {r["threshold"] for r in rows}

Nothing checked what those rows were *computed with*. Run the same output
directory again with a different `--mcts-nodes`, and old and new rows land in
one table while the JSON header keeps only the last invocation's parameters --
so the table describes a configuration that never existed. Changing a default
(as the decimation measurement did) makes this fire without anyone passing a
flag at all.

These tests use a stub decomposer, so they need no CoACD and run in a second.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coacd_autofit import decompose, sweep  # noqa: E402


def _install_stub():
    """Replace CoACD with a deterministic stub: hull count falls with threshold."""
    def fake_run(mesh, threshold, **kw):
        n = max(1, int(round(1.0 / max(threshold, 1e-6) / 20)))
        box = trimesh.creation.box(extents=(0.05, 0.05, 0.05))
        return [(np.asarray(box.vertices), np.asarray(box.faces))] * n, 0.01
    original = decompose.run
    decompose.run = fake_run
    return original


def _mesh_file(tmp: Path) -> Path:
    p = tmp / "widget.obj"
    trimesh.creation.box(extents=(0.1, 0.1, 0.1)).export(p)
    return p


def test_same_params_resume_is_allowed(tmp: Path) -> None:
    mesh = _mesh_file(tmp)
    out = tmp / "same"
    sweep.sweep_mesh(mesh, out_dir=out, thresholds=[0.05], unit="m")
    sweep.sweep_mesh(mesh, out_dir=out, thresholds=[0.05, 0.10], unit="m")
    data = json.loads((out / "widget.json").read_text())
    assert {r["threshold"] for r in data["rows"]} == {0.05, 0.10}, data["rows"]
    assert data["decimate"] is True and data["max_ch_vertex"] == 64, (
        "the table must record the decomposition parameters, otherwise the guard "
        "has nothing to compare against")
    print("PASS test_same_params_resume_is_allowed")


def test_differing_params_are_refused(tmp: Path) -> None:
    mesh = _mesh_file(tmp)
    out = tmp / "diff"
    sweep.sweep_mesh(mesh, out_dir=out, thresholds=[0.05], unit="m")
    before = json.loads((out / "widget.json").read_text())

    try:
        sweep.sweep_mesh(mesh, out_dir=out, thresholds=[0.10], unit="m", max_ch_vertex=256)
    except SystemExit as exc:
        msg = str(exc)
        assert "max_ch_vertex" in msg, f"the message must name the differing key: {msg}"
        assert "64" in msg and "256" in msg, f"it must show both values: {msg}"
    else:
        raise AssertionError("mixing 64-vertex and 256-vertex rows must be refused")

    after = json.loads((out / "widget.json").read_text())
    assert after["rows"] == before["rows"], "a refused resume must not modify the table"
    print("PASS test_differing_params_are_refused")


def test_legacy_table_without_params_is_refused(tmp: Path) -> None:
    """A table written before the parameters were recorded cannot be proven
    compatible, so it must be refused rather than silently extended."""
    mesh = _mesh_file(tmp)
    out = tmp / "legacy"
    out.mkdir(parents=True)
    (out / "widget.json").write_text(json.dumps({
        "name": "widget", "bbox_diag_mm": 173.2, "unit": "m",
        "mcts_nodes": 40, "mcts_iterations": 250, "mcts_max_depth": 5, "fit_seed": 0,
        "rows": [{"threshold": 0.05, "n_parts": 1, "hausdorff_mm": 1.0,
                  "relative_unit": 0.006, "gap_max_mm": 1.0, "gap_p5_mm": 0.0,
                  "gap_p95_mm": 1.0, "bulge_max_mm": 1.0, "bulge_p5_mm": 0.0,
                  "bulge_p95_mm": 1.0, "gen_time_s": 0.01}],
    }, ensure_ascii=False))
    try:
        sweep.sweep_mesh(mesh, out_dir=out, thresholds=[0.10], unit="m")
    except SystemExit as exc:
        assert "旧表未记录" in str(exc), str(exc)
    else:
        raise AssertionError("a table with no recorded parameters must be refused")
    print("PASS test_legacy_table_without_params_is_refused")


def test_same_name_different_mesh_is_refused(tmp: Path) -> None:
    """Two different assets whose files share a stem must not share a table.

    LIBERO ships white_bowl/model.obj, red_bowl/model.obj and plate/model.obj.
    Sweeping them into one --out-dir writes all three to `model.json`, and a
    parameters-only guard waves that through: same params, different object,
    rows silently merged into one cross-object table.
    """
    a_dir, b_dir = tmp / "assetA", tmp / "assetB"
    a_dir.mkdir(); b_dir.mkdir()
    trimesh.creation.box(extents=(0.10, 0.10, 0.10)).export(a_dir / "model.obj")
    trimesh.creation.box(extents=(0.20, 0.05, 0.05)).export(b_dir / "model.obj")

    out = tmp / "shared"
    sweep.sweep_mesh(a_dir / "model.obj", out_dir=out, thresholds=[0.05], unit="m")
    before = json.loads((out / "model.json").read_text())

    try:
        sweep.sweep_mesh(b_dir / "model.obj", out_dir=out, thresholds=[0.10], unit="m")
    except SystemExit as exc:
        assert "source_sha256" in str(exc), f"must name the mesh hash: {exc}"
    else:
        raise AssertionError("two different meshes named model.obj must not share a table")

    after = json.loads((out / "model.json").read_text())
    assert after["rows"] == before["rows"], "a refused resume must not modify the table"
    print("PASS test_same_name_different_mesh_is_refused")


def main() -> int:
    original = _install_stub()
    try:
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            test_same_params_resume_is_allowed(tmp)
            test_differing_params_are_refused(tmp)
            test_legacy_table_without_params_is_refused(tmp)
            test_same_name_different_mesh_is_refused(tmp)
    finally:
        decompose.run = original
    print("all tests passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
