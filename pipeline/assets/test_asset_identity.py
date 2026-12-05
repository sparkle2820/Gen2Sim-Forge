#!/usr/bin/env python3
"""Behavioural RED/GREEN proofs for the unified asset identity seam.

All assertions observe :class:`asset_registry.IdentityLedger` through
``resolve``.  A refusal must be a verdict, not an exception or crash.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _modpath import setup as _modpath_setup; _modpath_setup()
import asset_registry as AR

CATALOGS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "catalogs"))
IDENTITY_FIXTURES = os.path.join(CATALOGS, "asset_identity_fixtures.json")
OVERLAY_CATALOG = os.path.join(CATALOGS, "overlay_sources.json")
DATA_CATALOG = os.path.join(CATALOGS, "data_sources.json")


def _ledger(tmp_path, name="identity.json"):
    return AR.IdentityLedger(str(tmp_path / name))


def _object(record_id, geometry_hash, *, source="ycb", benchmark="benchmark-a",
            canonical_object_id="003_cracker_box", source_object_id=None,
            upstream_lineage=None):
    return {
        "record_id": record_id,
        "kind": "OBJECT",
        "source": source,
        "benchmark": benchmark,
        "upstream_lineage": upstream_lineage or ["YCB"],
        "geometry_hash": geometry_hash,
        "object_id_namespace": "YCB",
        "canonical_object_id": canonical_object_id,
        "source_object_id": source_object_id or canonical_object_id,
    }


def test_benchmark_name_never_becomes_an_asset_family(tmp_path):
    ledger = _ledger(tmp_path)
    first = ledger.resolve(_object("a", "a" * 16, benchmark="same-benchmark"))
    second = ledger.resolve(_object(
        "b", "b" * 16, benchmark="same-benchmark",
        canonical_object_id="004_sugar_box"))
    alias = ledger.resolve(_object(
        "c", "a" * 16, benchmark="different-benchmark", source="dexycb",
        upstream_lineage=["YCB", "DexYCB"]))
    assert [first.status, second.status, alias.status] == [
        AR.DISTINCT, AR.DISTINCT, AR.SAME_FAMILY]
    assert first.family_key != second.family_key
    assert alias.family_key == first.family_key


def test_derived_artifact_requires_parent_and_keeps_parent_family(tmp_path):
    ledger = _ledger(tmp_path)
    root = ledger.resolve(_object("root", "a" * 16))
    missing = ledger.resolve({
        "record_id": "coacd-missing-parent", "kind": "DERIVED",
        "source": "pipeline", "derivation": "coacd",
        "artifact_hash": "c" * 16,
    })
    derived = ledger.resolve({
        "record_id": "coacd", "kind": "DERIVED", "source": "pipeline",
        "derivation": "coacd", "artifact_hash": "d" * 16,
        "derived_from": "geometry:" + "a" * 16,
    })
    assert root.status == AR.DISTINCT
    assert missing.status == AR.INCOMPLETE
    assert derived.status == AR.DERIVED
    assert derived.family_key == root.family_key


def test_all_declared_derivations_open_no_object_lineage(tmp_path):
    ledger = _ledger(tmp_path, "all-derivations.json")
    root = ledger.resolve(_object("root", "a" * 16))
    for index, derivation in enumerate(sorted(AR.DERIVATION_KINDS), start=1):
        verdict = ledger.resolve({
            "record_id": f"derived-{derivation}", "kind": "DERIVED",
            "source": "pipeline", "derivation": derivation,
            "artifact_hash": f"{index:016x}",
            "derived_from": root.family_key,
        })
        assert verdict.status == AR.DERIVED
        assert verdict.family_key == root.family_key
    assert ledger.summary()["geometry_families"] == 1
    assert ledger.summary()["derived_artifacts"] == 4


def test_same_canonical_object_id_with_different_geometry_refuses(tmp_path):
    ledger = _ledger(tmp_path)
    assert ledger.resolve(_object("first", "a" * 16)).status == AR.DISTINCT
    conflict = ledger.resolve(_object("conflict", "b" * 16, source="dexgraspnet"))
    assert conflict.status == AR.REFUSED
    assert "object id" in conflict.reason.lower()
    assert ledger.summary()["geometry_families"] == 1


def test_same_geometry_preserves_source_object_id_alias(tmp_path):
    ledger = _ledger(tmp_path)
    ledger.resolve(_object("ycb", "a" * 16, source_object_id="003_cracker_box"))
    verdict = ledger.resolve(_object(
        "dexycb", "a" * 16, source="dexycb", benchmark="DexYCB",
        source_object_id="master_chef_can_slot_03",
        upstream_lineage=["YCB", "DexYCB"]))
    assert verdict.status == AR.SAME_FAMILY
    aliases = ledger.object_aliases("geometry:" + "a" * 16)
    assert {item["source_object_id"] for item in aliases} == {
        "003_cracker_box", "master_chef_can_slot_03"}


def test_same_hash_different_canonical_id_requires_explicit_alias(tmp_path):
    ledger = _ledger(tmp_path, "canonical-alias.json")
    root = ledger.resolve(_object("root", "a" * 16))
    proposed = _object(
        "alias", "a" * 16, source="dexycb",
        canonical_object_id="003_cracker_box_legacy",
        source_object_id="legacy_slot_03",
        upstream_lineage=["YCB", "DexYCB"])
    refused = ledger.resolve(proposed)
    assert refused.status == AR.REFUSED
    assert "object_id_alias_of" in refused.reason

    proposed["record_id"] = "confirmed-alias"
    proposed["object_id_alias_of"] = "YCB:003_cracker_box"
    confirmed = ledger.resolve(proposed)
    assert confirmed.status == AR.SAME_FAMILY
    assert confirmed.family_key == root.family_key
    assert ledger.state["object_ids"]["YCB:003_cracker_box_legacy"] == root.family_key


def test_derived_fields_cannot_be_smuggled_through_object_kind(tmp_path):
    ledger = _ledger(tmp_path, "mislabelled-derived.json")
    verdict = ledger.resolve({
        **_object("fake-root", "b" * 16),
        "derivation": "coacd",
        "derived_from": "geometry:" + "a" * 16,
    })
    assert verdict.status == AR.REFUSED
    assert "require kind DERIVED" in verdict.reason
    assert ledger.summary()["geometry_families"] == 0


def test_repackager_cannot_be_a_lineage_root(tmp_path):
    ledger = _ledger(tmp_path)
    bad = ledger.resolve(_object(
        "bad-root", "a" * 16, source="omnigibson", benchmark="OmniGibson",
        upstream_lineage=["OmniGibson"]))
    good = ledger.resolve(_object(
        "good-root", "a" * 16, source="omnigibson", benchmark="OmniGibson",
        upstream_lineage=["ReplicaCAD", "OmniGibson"]))
    assert bad.status == AR.REFUSED
    assert good.status == AR.DISTINCT
    assert "re-package" in bad.reason.lower()


def test_real_episode_cannot_register_a_scene_without_reconstruction_and_license(tmp_path):
    ledger = _ledger(tmp_path)
    verdict = ledger.resolve({
        "record_id": "droid-episode-17", "kind": "REAL_DATA_SCENE",
        "source": "DROID", "location_id": "lab-a", "episode_id": "17",
    })
    assert verdict.status == AR.REFUSED
    assert "3d reconstruction" in verdict.reason.lower()
    assert ledger.summary()["scene_families"] == 0


def test_collision_and_visual_geometry_never_share_an_identity_namespace(tmp_path):
    ledger = _ledger(tmp_path)
    root = ledger.resolve(_object("visual", "a" * 16))
    collision = ledger.resolve({
        "record_id": "collision", "kind": "COLLISION", "source": "pipeline",
        "geometry_hash": "a" * 16, "collision_hash": "a" * 16,
    })
    duplicate = ledger.resolve({
        "record_id": "collision-copy", "kind": "COLLISION", "source": "libero",
        "geometry_hash": "a" * 16, "collision_hash": "a" * 16,
    })
    assert root.status == AR.DISTINCT
    assert collision.status == AR.DISTINCT
    assert duplicate.status == AR.SAME_FAMILY
    assert root.family_key == "geometry:" + "a" * 16
    assert collision.family_key == "collision:" + "a" * 16


def test_robot_key_includes_wrist_camera_pose(tmp_path):
    ledger = _ledger(tmp_path)
    base = {
        "kind": "ROBOT", "source": "robosuite", "robot": "panda",
        "gripper": "panda_gripper",
    }
    first = ledger.resolve({**base, "record_id": "r1",
                            "wrist_camera_pose": [0.1, 0, 0.05, 1, 0, 0, 0]})
    changed = ledger.resolve({**base, "record_id": "r2",
                              "wrist_camera_pose": [0.1, 0, 0.09, 1, 0, 0, 0]})
    duplicate = ledger.resolve({**base, "record_id": "r3",
                                "wrist_camera_pose": [0.1, 0, 0.05, 1, 0, 0, 0]})
    assert [first.status, changed.status, duplicate.status] == [
        AR.DISTINCT, AR.DISTINCT, AR.SAME_FAMILY]
    assert first.family_key != changed.family_key


def test_variant_and_overlay_do_not_mint_geometry_or_scene_families(tmp_path):
    ledger = _ledger(tmp_path)
    ledger.resolve(_object("object", "a" * 16))
    scene = ledger.resolve({
        "record_id": "scene", "kind": "SCENE", "source": "LIBERO",
        "scene_key": "b" * 16,
    })
    variant = ledger.resolve({
        "record_id": "variant", "kind": "VARIANT", "source": "LIBERO-plus",
        "geometry_hash": "a" * 16, "attributes": {"texture_sha256": "c" * 64},
    })
    overlay = ledger.resolve({
        "record_id": "overlay", "kind": "OVERLAY", "source": "PerAct",
        "scene_key": "b" * 16, "attributes": {"task": "open drawer", "seed": 7},
    })
    assert scene.status == AR.DISTINCT
    assert variant.status == AR.VARIANT
    assert overlay.status == AR.OVERLAY
    assert ledger.summary()["geometry_families"] == 1
    assert ledger.summary()["scene_families"] == 1


def test_malformed_record_is_error_and_absent_fields_are_incomplete(tmp_path):
    ledger = _ledger(tmp_path)
    assert ledger.resolve(["not", "a", "record"]).status == AR.ERROR
    assert ledger.resolve({"record_id": "missing", "kind": "OBJECT"}).status == AR.INCOMPLETE


def test_identity_schema_round_trips_and_refuses_unknown_versions(tmp_path):
    path = tmp_path / "roundtrip.json"
    ledger = AR.IdentityLedger(str(path))
    ledger.resolve(_object("object", "a" * 16))
    back = AR.IdentityLedger(str(path))
    assert back.summary()["geometry_families"] == 1
    assert back.resolve(_object("object", "a" * 16)).status == AR.DISTINCT

    bad = tmp_path / "bad-version.json"
    bad.write_text('{"schema_version": 99}', encoding="utf-8")
    try:
        AR.IdentityLedger(str(bad))
    except ValueError as exc:
        assert "schema_version" in str(exc)
    else:
        raise AssertionError("unknown schema version was accepted")


def test_cross_source_fixture_audit_has_no_expectation_mismatch(tmp_path):
    ledger = _ledger(tmp_path, "fixture-ledger.json")
    audit = AR.audit_identity_records(AR.load_identity_claims(IDENTITY_FIXTURES), ledger)
    assert audit["expectation_mismatches"] == []
    assert audit["input_records"] == 34
    assert audit["ledger_delta"] == {
        "records": 34,
        "geometry_families": 4,
        "object_ids": 2,
        "collision_families": 1,
        "derived_artifacts": 1,
        "scene_families": 3,
        "robot_families": 2,
        "variants": 1,
        "overlays": 4,
        "status_counts": {
            "DERIVED": 1, "DISTINCT": 10, "ERROR": 1, "INCOMPLETE": 2,
            "OVERLAY": 4, "REFUSED": 3, "SAME_FAMILY": 12, "VARIANT": 1,
        },
    }


def test_shipped_catalog_identity_audit_mints_no_geometry_or_scene(tmp_path):
    ledger = _ledger(tmp_path, "catalog-ledger.json")
    audit = AR.audit_source_catalog_identity(
        [OVERLAY_CATALOG, DATA_CATALOG], ledger)
    assert audit["catalog_component_records"] == 31
    assert audit["ledger_delta"]["geometry_families"] == 0
    assert audit["ledger_delta"]["collision_families"] == 0
    assert audit["ledger_delta"]["scene_families"] == 0
    assert audit["ledger_delta"]["overlays"] == 24
    assert audit["ledger_delta"]["variants"] == 1
    assert audit["ledger_delta"]["status_counts"] == {
        "DERIVED": 0, "DISTINCT": 0, "ERROR": 0, "INCOMPLETE": 6,
        "OVERLAY": 24, "REFUSED": 0, "SAME_FAMILY": 0, "VARIANT": 1,
    }


def test_local_mesh_audit_separates_collision_parts_from_visual_identity(tmp_path):
    obj = "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\n"
    visual = tmp_path / "cup.obj"
    collision = tmp_path / "cup_col.obj"
    visual.write_text(obj, encoding="utf-8")
    collision.write_text(obj, encoding="utf-8")
    audit = AR.audit_local_mesh_library([str(visual), str(collision)])
    assert audit["input_mesh_files"] == 2
    assert audit["visual_mesh_files"] == 1
    assert audit["collision_part_files"] == 1
    assert audit["visual_geometry_measurement"]["meshes"] == 1
    assert "COUNT_ONLY" in audit["collision_coverage"]


# ---------------------------------------------------------------------------
# Mutation proofs.  Every mutant is observed through resolve(); none calls a
# private method for its assertion.  True means the named defect reappeared.
# ---------------------------------------------------------------------------

def test_mutation_proof_benchmark_is_not_family(tmp_path, monkeypatch):
    monkeypatch.setattr(
        AR.IdentityLedger, "_geometry_family_key",
        staticmethod(lambda r: "geometry:benchmark:" + str(r.get("benchmark"))))
    ledger = _ledger(tmp_path, "mut-benchmark.json")
    one = _object("a", "a" * 16, benchmark="A", source="gso",
                  upstream_lineage=["Google Scanned Objects"])
    two = _object("b", "a" * 16, benchmark="B", source="gso",
                  upstream_lineage=["Google Scanned Objects"])
    for item in (one, two):
        item.pop("object_id_namespace")
        item.pop("canonical_object_id")
        item.pop("source_object_id")
    first = ledger.resolve(one)
    same_mesh = ledger.resolve(two)
    assert first.status == AR.DISTINCT and same_mesh.status == AR.DISTINCT
    assert first.family_key != same_mesh.family_key


def test_mutation_proof_derived_parent_guard(tmp_path, monkeypatch):
    ledger = _ledger(tmp_path, "mut-derived.json")
    ledger.resolve(_object("root", "a" * 16))

    def loose(_self, record):
        return AR.IdentityVerdict(
            str(record["record_id"]), AR.DERIVED,
            family_key="geometry:" + "a" * 16,
            reason="mutant accepted a parentless derivative")

    monkeypatch.setattr(AR.IdentityLedger, "_resolve_derived", loose)
    verdict = ledger.resolve({
        "record_id": "parentless", "kind": "DERIVED", "source": "pipeline",
        "derivation": "coacd", "artifact_hash": "b" * 16,
    })
    assert verdict.status == AR.DERIVED


def test_mutation_proof_object_id_hash_conflict(tmp_path, monkeypatch):
    monkeypatch.setattr(
        AR.IdentityLedger, "_canonical_id_key",
        staticmethod(lambda r: "YCB:" + str(r.get("canonical_object_id"))
                     + ":" + str(r.get("geometry_hash"))))
    ledger = _ledger(tmp_path, "mut-object-id.json")
    assert ledger.resolve(_object("first", "a" * 16)).status == AR.DISTINCT
    conflict = ledger.resolve(_object("conflict", "b" * 16, source="dexgraspnet"))
    assert conflict.status == AR.DISTINCT


def test_mutation_proof_source_object_alias_is_not_dropped(tmp_path, monkeypatch):
    monkeypatch.setattr(
        AR.IdentityLedger, "_record_object_alias",
        staticmethod(lambda _family, _record: None))
    ledger = _ledger(tmp_path, "mut-alias.json")
    ledger.resolve(_object("one", "a" * 16, source_object_id="ycb-003"))
    ledger.resolve(_object(
        "two", "a" * 16, source="dexycb", source_object_id="dex-slot-03",
        upstream_lineage=["YCB", "DexYCB"]))
    assert ledger.object_aliases("geometry:" + "a" * 16) == []


def test_mutation_proof_repackager_root_guard(tmp_path, monkeypatch):
    monkeypatch.setattr(
        AR.IdentityLedger, "_lineage_refusal", staticmethod(lambda _record: None))
    ledger = _ledger(tmp_path, "mut-root.json")
    verdict = ledger.resolve(_object(
        "root", "a" * 16, source="omnigibson", upstream_lineage=["OmniGibson"]))
    assert verdict.status == AR.DISTINCT


def test_mutation_proof_real_episode_scene_guard(tmp_path, monkeypatch):
    monkeypatch.setattr(
        AR.IdentityLedger, "_real_scene_refusal", staticmethod(lambda _record: None))
    ledger = _ledger(tmp_path, "mut-real-scene.json")
    verdict = ledger.resolve({
        "record_id": "episode", "kind": "REAL_DATA_SCENE", "source": "DROID",
        "scene_key": "a" * 16, "episode_id": "17",
    })
    assert verdict.status == AR.DISTINCT
    assert ledger.summary()["scene_families"] == 1


def test_mutation_proof_collision_visual_namespace(tmp_path, monkeypatch):
    monkeypatch.setattr(
        AR.IdentityLedger, "_collision_family_key",
        staticmethod(lambda r: "geometry:" + str(r["collision_hash"])))
    ledger = _ledger(tmp_path, "mut-collision.json")
    root = ledger.resolve(_object("visual", "a" * 16))
    collision = ledger.resolve({
        "record_id": "collision", "kind": "COLLISION", "source": "pipeline",
        "geometry_hash": "a" * 16, "collision_hash": "a" * 16,
    })
    assert root.family_key == collision.family_key


def test_mutation_proof_robot_wrist_camera_axis(tmp_path, monkeypatch):
    monkeypatch.setattr(
        AR.IdentityLedger, "_robot_key_from_record",
        staticmethod(lambda r: AR.robot_key(str(r["robot"]), str(r["gripper"]))))
    ledger = _ledger(tmp_path, "mut-robot.json")
    base = {"kind": "ROBOT", "source": "robosuite", "robot": "panda",
            "gripper": "panda_gripper"}
    first = ledger.resolve({**base, "record_id": "one",
                            "wrist_camera_pose": [0, 0, 0.05, 1, 0, 0, 0]})
    changed = ledger.resolve({**base, "record_id": "two",
                              "wrist_camera_pose": [0, 0, 0.09, 1, 0, 0, 0]})
    assert first.status == AR.DISTINCT and changed.status == AR.SAME_FAMILY
