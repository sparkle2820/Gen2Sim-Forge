#!/usr/bin/env python3
"""Population and applicability red proofs for gate_libero_baseline."""
from pathlib import Path
import sys

import pytest
import trimesh

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import asset_gates as AG  # noqa: E402

# 八项门禁的权威名单。汇总必须对照它检查「有没有缺项」，
# 而不只是「跑过的那些有没有失败」。
ALL_GATES = ("watertight", "scale", "frame", "coacd",
             "collision", "mass", "friction", "render")
from gate_libero_baseline import (  # noqa: E402
    _signed_volume_if_closed,
    discover_registered_xmls,
)


def _fixture(tmp_path: Path) -> Path:
    package = tmp_path / "libero"
    assets = package / "assets"
    modules = package / "envs" / "objects"
    modules.mkdir(parents=True)
    for filename, group, body in (
        ("hope_objects.py", "stable_hope_objects", """
@register_object
class Present:
    def __init__(self, name="present", obj_name="present"):
        pass

class Helper:
    def __init__(self, name="helper", obj_name="component"):
        pass
"""),
        ("google_scanned_objects.py", "stable_scanned_objects", """
@register_object
class Missing:
    def __init__(self, name="missing", obj_name="missing"):
        pass
"""),
        ("turbosquid_objects.py", "turbosquid_objects", ""),
    ):
        (modules / filename).write_text(body)
        (assets / group).mkdir(parents=True, exist_ok=True)
    present = assets / "stable_hope_objects" / "present"
    present.mkdir()
    (present / "present.xml").write_text("<mujoco/>")
    # This is deliberately a real file. A directory glob would include it;
    # registry discovery must not silently promote a component into an asset.
    (present / "component.xml").write_text("<mujoco/>")
    return assets


def test_discovery_follows_registry_and_reports_missing(tmp_path):
    rows = discover_registered_xmls(str(_fixture(tmp_path)))
    assert [(r["object_name"], r["exists"]) for r in rows] == [
        ("present", True), ("missing", False)]
    assert all("component.xml" not in r["source_xml"] for r in rows)


def test_discovery_refuses_dynamic_obj_name(tmp_path):
    assets = _fixture(tmp_path)
    module = assets.parent / "envs" / "objects" / "hope_objects.py"
    module.write_text("""
@register_object
class Dynamic:
    def __init__(self, name="dynamic", obj_name=None):
        pass
""")
    with pytest.raises(ValueError, match="cannot guess"):
        discover_registered_xmls(str(assets))


def test_signed_volume_is_not_adjudicated_for_open_visual_mesh():
    closed = trimesh.creation.box(extents=(0.1, 0.2, 0.3))
    assert _signed_volume_if_closed(closed) > 0
    open_mesh = closed.copy()
    open_mesh.update_faces(range(len(open_mesh.faces) - 1))
    assert not open_mesh.is_watertight
    assert _signed_volume_if_closed(open_mesh) is None


def test_gate_suite_is_frozen_before_baseline_replay():
    manifest = AG.gate_suite_manifest()
    assert manifest["actual_semantic_sha256"] == manifest["expected_semantic_sha256"]


def test_summary_does_not_call_a_skipped_gate_a_pass():
    """有 gate 没跑时，汇总行不得报「全过」。

    实测代价：baseline 打印「基线自检: 36/36 全过」，而 `coacd` 与 `render` 根本
    没跑 —— summary 对**缺少这两项**的 dict 跑 `all(v["passed"] ...)`，空缺即真。
    正确读数是 8 项里过了 6 项。

    更糟的是被跳过的 `coacd` 恰恰是**唯一没有在 LIBERO 上标定**的那一项（阈值来自
    docs/06），所以按当时的跑法，step 2 没有回答它存在的意义所要回答的问题。

    这是同一形状的第九例，而且是从 `ingest_gso.py`/`ingest_ycb.py` 里那个
    `all(g.passed for g in v.gates.values())` 惯用法**传播**过来的 —— 那个位置被
    标记过、但当时选择不修。正确写法在 `ingest_contracts.py:532` 一直存在：
    `set(gates) == set(required) and all(...)`，先查集合完整性再查通过。
    """
    from gate_libero_baseline import classify_record

    full = {"name": "a", "gates": {g: {"passed": True} for g in ALL_GATES},
            "not_applicable": []}
    assert classify_record(full, ALL_GATES) == "ALL_PASS"

    skipped = {"name": "b",
               "gates": {g: {"passed": True} for g in ALL_GATES if g != "coacd"},
               "not_applicable": ["coacd"]}
    assert classify_record(skipped, ALL_GATES) == "PARTIAL", (
        "缺 gate 的记录被算成了通过 —— 这正是「36/36 全过」的来源")

    failed = {"name": "c",
              "gates": {**{g: {"passed": True} for g in ALL_GATES},
                        "mass": {"passed": False}},
              "not_applicable": []}
    assert classify_record(failed, ALL_GATES) == "FAIL"
