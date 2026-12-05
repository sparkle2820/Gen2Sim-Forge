#!/usr/bin/env python3
"""Red proofs for OVERLAY/DATA source catalog admission.

The public seam is ``validate_source(record)``.  A source is not accepted from
the absence of a rejection: PASS requires positive evidence, explicit component
routing, and (for DATA) a usable alignment schema.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _modpath import setup as _modpath_setup; _modpath_setup()
import source_catalog as source_catalog_module
from source_catalog import (
    BLOCKED,
    PASS,
    REFUSED,
    load_catalog,
    validate_catalog,
    validate_source,
)


EVIDENCE = [{
    "url": "https://github.com/example/project",
    "accessed_utc": "2026-08-23",
    "revision": "a" * 40,
    "sha256": "b" * 64,
    "claim": "official source inventory",
}]

REPO_ROOT = Path(__file__).resolve().parents[2]
OVERLAY_CATALOG = REPO_ROOT / "pipeline" / "catalogs" / "overlay_sources.json"
DATA_CATALOG = REPO_ROOT / "pipeline" / "catalogs" / "data_sources.json"
EXPECTED_OVERLAY = {
    "libero-plus", "mimicgen", "peract", "peract2", "simpler",
    "openvla-oft-libero-eval", "rlinf-libero", "gaussian-splatting",
    "gsplat", "anysplat", "vid2scene",
}
EXPECTED_DATA = {
    "droid", "bridgedata-v2", "open-x-embodiment", "agibot-world",
    "rh20t", "aloha-lerobot", "umi-dexumi", "roboturk", "dexycb",
    "dexgraspnet", "graspnet-1billion",
}


def test_pass_without_primary_evidence_is_not_pass():
    record = {
        "source_id": "silent-source",
        "scope": "OVERLAY",
        "status": PASS,
        "official_evidence": [],
        "components": [{
            "name": "task-config",
            "layer": "OVERLAY",
            "status": PASS,
            "content_kinds": ["task_config"],
            "geometry_policy": "no_new_geometry",
            "base": "LIBERO",
        }],
    }
    verdict = validate_source(record)
    assert verdict.status != PASS, verdict
    assert any("official_evidence" in e for e in verdict.errors), verdict.errors


def test_geometry_cannot_be_disguised_as_overlay():
    record = {
        "source_id": "libero-plus-new-objects",
        "scope": "OVERLAY",
        "status": PASS,
        "official_evidence": EVIDENCE,
        "components": [{
            "name": "new_objects",
            "layer": "OVERLAY",
            "status": PASS,
            "content_kinds": ["physical_geometry"],
            "geometry_policy": "no_new_geometry",
            "base": "LIBERO",
        }],
    }
    verdict = validate_source(record)
    assert verdict.status == REFUSED, verdict
    assert any("physical_geometry" in e and "ROOT" in e for e in verdict.errors), verdict.errors


def test_data_without_action_alignment_contract_is_incomplete():
    record = {
        "source_id": "trajectory-with-images-only",
        "scope": "DATA",
        "status": PASS,
        "official_evidence": EVIDENCE,
        "components": [{
            "name": "demonstrations",
            "layer": "DATA",
            "status": PASS,
            "content_kinds": ["real_trajectory"],
            "geometry_policy": "no_sim_geometry",
            "data_contract": {
                "embodiment": ["Franka"],
                "robot_interface": "joint and Cartesian state",
                "camera_config": ["external", "wrist"],
                "modalities": ["rgb", "proprio"],
                "temporal_alignment": "timestamps",
                "provenance": "upstream episodes",
                "license_policy": "single",
            },
        }],
    }
    verdict = validate_source(record)
    assert verdict.status != PASS, verdict
    assert any("action_schema" in e for e in verdict.errors), verdict.errors


def test_unverifiable_evidence_cannot_support_pass():
    record = {
        "source_id": "pretty-url-only",
        "scope": "OVERLAY",
        "status": PASS,
        "official_evidence": [{
            "url": "https://github.com/example/project",
            "accessed_utc": "today",
            "revision": "main",
            "sha256": "not-a-content-hash",
            "claim": "trust me",
        }],
        "components": [{
            "name": "eval",
            "layer": "OVERLAY",
            "status": PASS,
            "content_kinds": ["evaluation_config"],
            "geometry_policy": "no_new_geometry",
            "base": "LIBERO",
        }],
    }
    verdict = validate_source(record)
    assert verdict.status != PASS, verdict
    assert any("sha256" in e for e in verdict.errors), verdict.errors


def test_blocked_without_unblock_action_is_incomplete_not_a_verdict():
    record = {
        "source_id": "manual-gate",
        "scope": "DATA",
        "status": BLOCKED,
        "official_evidence": EVIDENCE,
        "components": [],
        "blocker": "manual data terms acceptance required",
    }
    verdict = validate_source(record)
    assert verdict.status != BLOCKED, verdict
    assert any("unblock_action" in e for e in verdict.errors), verdict.errors


def test_source_pass_cannot_hide_a_blocked_scope_component():
    record = {
        "source_id": "split-source",
        "scope": "DATA",
        "status": PASS,
        "official_evidence": EVIDENCE,
        "components": [{
            "name": "episodes",
            "layer": "DATA",
            "counts_toward_scope": True,
            "status": BLOCKED,
            "blocker": "per-subset licences not selected",
            "unblock_action": "select subsets and pin their cards",
            "content_kinds": ["real_trajectory"],
            "geometry_policy": "no_sim_geometry",
            "data_contract": {
                "embodiment": ["multiple"],
                "robot_interface": "per subset",
                "camera_config": ["per subset"],
                "action_schema": "RLDS normalized per subset",
                "modalities": ["rgb", "proprio"],
                "temporal_alignment": "episode step",
                "provenance": "per-subset dataset card",
                "license_policy": "per_subset",
            },
        }],
    }
    verdict = validate_source(record)
    assert verdict.status != PASS, verdict
    assert any("scope component" in e for e in verdict.errors), verdict.errors


def test_gaussian_appearance_cannot_become_a_geometry_root():
    record = {
        "source_id": "splat-as-mesh",
        "scope": "OVERLAY",
        "status": PASS,
        "official_evidence": EVIDENCE,
        "components": [{
            "name": "radiance-field",
            "layer": "ROOT",
            "counts_toward_scope": True,
            "status": PASS,
            "content_kinds": ["gaussian_splat"],
            "geometry_policy": "requires_root_ingest",
        }],
    }
    verdict = validate_source(record)
    assert verdict.status == REFUSED, verdict
    assert any("APPEARANCE" in e and "MuJoCo" in e for e in verdict.errors), verdict.errors


def test_pass_component_cannot_use_unknown_content_license():
    record = {
        "source_id": "unknown-data-license",
        "scope": "DATA",
        "status": PASS,
        "official_evidence": EVIDENCE,
        "licenses": {"code": "MIT", "data": "UNKNOWN"},
        "components": [{
            "name": "episodes",
            "layer": "DATA",
            "counts_toward_scope": True,
            "status": PASS,
            "license_scope": "data",
            "content_kinds": ["real_trajectory"],
            "geometry_policy": "no_sim_geometry",
            "data_contract": {
                "embodiment": ["arm"],
                "robot_interface": "Cartesian",
                "camera_config": ["external"],
                "action_schema": "delta pose",
                "modalities": ["rgb"],
                "temporal_alignment": "timestamps",
                "provenance": "episodes",
                "license_policy": "single",
            },
        }],
    }
    verdict = validate_source(record)
    assert verdict.status != PASS, verdict
    assert any("UNKNOWN" in e and "license" in e for e in verdict.errors), verdict.errors


def test_complete_overlay_record_can_pass():
    record = {
        "source_id": "eval-only",
        "scope": "OVERLAY",
        "status": PASS,
        "official_evidence": EVIDENCE,
        "licenses": {"code": "MIT"},
        "components": [{
            "name": "libero-eval",
            "layer": "OVERLAY",
            "counts_toward_scope": True,
            "status": PASS,
            "license_scope": "code",
            "content_kinds": ["evaluation_config"],
            "geometry_policy": "no_new_geometry",
            "base": "LIBERO",
            "evidence_refs": [0],
        }],
    }
    verdict = validate_source(record)
    assert verdict.status == PASS and not verdict.errors, verdict


def test_component_evidence_reference_must_resolve():
    record = {
        "source_id": "dangling-evidence",
        "scope": "OVERLAY",
        "status": PASS,
        "official_evidence": EVIDENCE,
        "licenses": {"code": "MIT"},
        "components": [{
            "name": "task",
            "layer": "OVERLAY",
            "counts_toward_scope": True,
            "status": PASS,
            "license_scope": "code",
            "content_kinds": ["task_config"],
            "geometry_policy": "no_new_geometry",
            "base": "LIBERO",
            "evidence_refs": [3],
        }],
    }
    verdict = validate_source(record)
    assert verdict.status != PASS, verdict
    assert any("evidence_refs" in e for e in verdict.errors), verdict.errors


def test_overlay_without_existing_base_is_incomplete():
    record = {
        "source_id": "orphan-overlay",
        "scope": "OVERLAY",
        "status": PASS,
        "official_evidence": EVIDENCE,
        "licenses": {"code": "MIT"},
        "components": [{
            "name": "task",
            "layer": "OVERLAY",
            "counts_toward_scope": True,
            "status": PASS,
            "license_scope": "code",
            "content_kinds": ["task_config"],
            "geometry_policy": "no_new_geometry",
            "evidence_refs": [0],
        }],
    }
    verdict = validate_source(record)
    assert verdict.status != PASS, verdict
    assert any("base" in e for e in verdict.errors), verdict.errors


def test_shipped_catalogs_have_exact_requested_source_coverage():
    overlay = load_catalog(OVERLAY_CATALOG)
    data = load_catalog(DATA_CATALOG)
    assert {source["source_id"] for source in overlay["sources"]} == EXPECTED_OVERLAY
    assert {source["source_id"] for source in data["sources"]} == EXPECTED_DATA


def test_shipped_catalogs_are_structurally_adjudicated():
    overlay = validate_catalog(load_catalog(OVERLAY_CATALOG))
    data = validate_catalog(load_catalog(DATA_CATALOG))
    assert overlay.ok and overlay.status == PASS, overlay
    assert data.ok and data.status == BLOCKED, data
    assert dict(data.status_counts) == {
        "BLOCKED": 1, "ERROR": 0, "INCOMPLETE": 0, "PASS": 10,
        "REFUSED": 0,
    }


def test_catalog_rejects_duplicate_source_ids():
    source = {
        "source_id": "duplicate",
        "scope": "OVERLAY",
        "status": PASS,
        "official_evidence": EVIDENCE,
        "licenses": {"code": "MIT"},
        "components": [{
            "name": "eval",
            "layer": "OVERLAY",
            "counts_toward_scope": True,
            "status": PASS,
            "license_scope": "code",
            "content_kinds": ["evaluation_config"],
            "geometry_policy": "no_new_geometry",
            "base": "LIBERO",
            "evidence_refs": [0],
        }],
    }
    verdict = validate_catalog({
        "schema_version": 1,
        "catalog": "OVERLAY",
        "accessed_utc": "2026-08-23",
        "sources": [source, dict(source)],
    })
    assert not verdict.ok and verdict.status != PASS, verdict
    assert any("duplicate source_id" in error for error in verdict.errors)


def test_overlay_geometry_is_split_to_root_and_never_counted_as_overlay():
    overlay = load_catalog(OVERLAY_CATALOG)
    roots = []
    for source in overlay["sources"]:
        for component in source["components"]:
            if "physical_geometry" in component.get("content_kinds", []):
                roots.append((source["source_id"], component))
                assert component["layer"] == "ROOT", component
                assert component["status"] == BLOCKED, component
                assert component["counts_toward_scope"] is False, component
    assert {source_id for source_id, _ in roots} == {
        "libero-plus", "mimicgen", "simpler",
    }


def test_appearance_sources_cannot_claim_physical_geometry():
    overlay = load_catalog(OVERLAY_CATALOG)
    appearance_ids = {"gaussian-splatting", "gsplat", "anysplat", "vid2scene"}
    for source in overlay["sources"]:
        if source["source_id"] not in appearance_ids:
            continue
        assert all(component["layer"] == "APPEARANCE"
                   for component in source["components"]), source["source_id"]
        assert all("physical_geometry" not in component.get("content_kinds", [])
                   for component in source["components"]), source["source_id"]


def test_data_catalog_never_admits_simulation_geometry():
    data = load_catalog(DATA_CATALOG)
    for source in data["sources"]:
        for component in source["components"]:
            assert component["layer"] == "DATA", (source["source_id"], component)
            assert component["geometry_policy"] in {
                "no_sim_geometry", "reference_existing_geometry",
            }
    dexycb = next(s for s in data["sources"] if s["source_id"] == "dexycb")
    geometry_component = next(
        c for c in dexycb["components"]
        if c["geometry_policy"] == "reference_existing_geometry")
    assert geometry_component["geometry_lineage"][0] == "YCB"


def test_open_x_is_not_pass_until_subsets_are_selected():
    data = load_catalog(DATA_CATALOG)
    open_x = next(s for s in data["sources"]
                  if s["source_id"] == "open-x-embodiment")
    verdict = validate_source(open_x)
    assert verdict.status == BLOCKED and not verdict.errors, verdict
    assert "subset" in open_x["unblock_action"].lower()


def _valid_overlay_component(**updates):
    component = {
        "name": "eval",
        "layer": "OVERLAY",
        "counts_toward_scope": True,
        "status": PASS,
        "license_scope": "code",
        "content_kinds": ["evaluation_config"],
        "geometry_policy": "no_new_geometry",
        "base": "LIBERO",
        "evidence_refs": [0],
    }
    component.update(updates)
    return component


def _valid_data_component(**updates):
    component = {
        "name": "episodes",
        "layer": "DATA",
        "counts_toward_scope": True,
        "status": PASS,
        "license_scope": "data",
        "content_kinds": ["real_trajectory"],
        "geometry_policy": "no_sim_geometry",
        "evidence_refs": [0],
        "data_contract": {
            "embodiment": ["arm"],
            "robot_interface": "Cartesian",
            "camera_config": ["external"],
            "action_schema": "delta pose",
            "modalities": ["rgb"],
            "temporal_alignment": "timestamps",
            "provenance": "official episodes",
            "license_policy": "single",
        },
    }
    component.update(updates)
    return component


def test_mutation_proof_primary_evidence_gate():
    record = {
        "source_id": "bad-hash",
        "scope": "OVERLAY",
        "status": PASS,
        "official_evidence": [{**EVIDENCE[0], "sha256": "not-a-hash"}],
        "licenses": {"code": "MIT"},
        "components": [_valid_overlay_component()],
    }
    assert validate_source(record).status != PASS
    original = source_catalog_module._evidence_errors
    source_catalog_module._evidence_errors = lambda _record: []
    try:
        assert validate_source(record).status == PASS
    finally:
        source_catalog_module._evidence_errors = original


def test_mutation_proof_geometry_routing_gate():
    record = {
        "source_id": "mesh-in-overlay",
        "scope": "OVERLAY",
        "status": PASS,
        "official_evidence": EVIDENCE,
        "licenses": {"code": "MIT"},
        "components": [_valid_overlay_component(
            content_kinds=["physical_geometry"])],
    }
    assert validate_source(record).status == REFUSED
    original = source_catalog_module._routing_errors
    source_catalog_module._routing_errors = lambda _component, _index: ([], False)
    try:
        assert validate_source(record).status == PASS
    finally:
        source_catalog_module._routing_errors = original


def test_mutation_proof_data_alignment_gate():
    contract = dict(_valid_data_component()["data_contract"])
    contract.pop("action_schema")
    record = {
        "source_id": "image-only-data",
        "scope": "DATA",
        "status": PASS,
        "official_evidence": EVIDENCE,
        "licenses": {"data": "CC-BY-4.0"},
        "components": [_valid_data_component(data_contract=contract)],
    }
    assert validate_source(record).status != PASS
    original = source_catalog_module._data_contract_errors
    source_catalog_module._data_contract_errors = lambda _component, _index: []
    try:
        assert validate_source(record).status == PASS
    finally:
        source_catalog_module._data_contract_errors = original


if __name__ == "__main__":
    test_pass_without_primary_evidence_is_not_pass()
    test_geometry_cannot_be_disguised_as_overlay()
    test_data_without_action_alignment_contract_is_incomplete()
    test_unverifiable_evidence_cannot_support_pass()
    test_blocked_without_unblock_action_is_incomplete_not_a_verdict()
    test_source_pass_cannot_hide_a_blocked_scope_component()
    test_gaussian_appearance_cannot_become_a_geometry_root()
    test_pass_component_cannot_use_unknown_content_license()
    test_complete_overlay_record_can_pass()
    test_component_evidence_reference_must_resolve()
    test_overlay_without_existing_base_is_incomplete()
    test_shipped_catalogs_have_exact_requested_source_coverage()
    test_shipped_catalogs_are_structurally_adjudicated()
    test_catalog_rejects_duplicate_source_ids()
    test_overlay_geometry_is_split_to_root_and_never_counted_as_overlay()
    test_appearance_sources_cannot_claim_physical_geometry()
    test_data_catalog_never_admits_simulation_geometry()
    test_open_x_is_not_pass_until_subsets_are_selected()
    test_mutation_proof_primary_evidence_gate()
    test_mutation_proof_geometry_routing_gate()
    test_mutation_proof_data_alignment_gate()
    print("21 passed; 3 mutation proofs clean")
