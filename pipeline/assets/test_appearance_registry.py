#!/usr/bin/env python3
"""Typed registry integration for geometry-locked appearance manifests.

The registry owns identity and persistence; the manifest owns artifact, frame,
provenance, and QA validity.  These tests pin their public seam without allowing
appearance records to enter geometry lineage.
"""
from __future__ import annotations

import copy
import hashlib
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _modpath import setup as _modpath_setup; _modpath_setup()
import asset_registry as AR  # noqa: E402
import source_catalog as SC  # noqa: E402
from appearance_manifest import (  # noqa: E402
    APPEARANCE_MANIFEST_SCHEMA_VERSION,
    CAMERA_CONVENTION,
    AppearanceAssetManifest,
)


def _manifest(artifact_path, *, base_key="b" * 16, qa_status="PASS"):
    artifact_path.write_bytes(b"typed appearance artifact")
    reasons = [] if qa_status == "PASS" else ["visual gate did not pass"]
    return AppearanceAssetManifest.from_dict({
        "schema_version": APPEARANCE_MANIFEST_SCHEMA_VERSION,
        "base_key": base_key,
        "kind": "gaussian_splat",
        "artifact_uri": "artifact://mug.splat.ply",
        "artifact_sha256": hashlib.sha256(artifact_path.read_bytes()).hexdigest(),
        "producer": "gsplat",
        "producer_version": "1.5.3",
        "config_sha256": "c" * 64,
        "source": "paired_rgbd_capture",
        "license": "CC-BY-4.0",
        "redistribution": "allowed_with_attribution",
        "point_count": 1024,
        "sh_degree": 3,
        "storage_format": "ply",
        "length_unit": "m",
        "T_object_splat": [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        "camera_convention": CAMERA_CONVENTION,
        "training_view_manifest_sha256": "d" * 64,
        "qa_status": qa_status,
        "qa_reasons": reasons,
        "qa_report_sha256": "e" * 64,
    })


def _registry(path, geometry_key="b" * 16):
    registry = AR.AssetRegistry(str(path))
    registry.add(
        geometry_key,
        source="ycb",
        upstream_lineage=["YCB"],
        license="CC-BY-4.0",
    )
    return registry


def test_typed_manifest_round_trips_without_entering_geometry(tmp_path):
    """Register/save/load must preserve typed validity and geometry lineage exactly."""
    artifact = tmp_path / "mug.splat.ply"
    manifest = _manifest(artifact)
    registry = _registry(tmp_path / "registry.json")
    entries_before = copy.deepcopy(registry.entries)

    appearance_key = registry.register_appearance_manifest(
        manifest, resolve_artifact=lambda uri: artifact
    )

    assert appearance_key.startswith(AR.APPEARANCE_PREFIX)
    assert registry.get_appearance_manifest(appearance_key) == manifest
    assert registry.entries == entries_before
    registry.assert_no_appearance_in_geometry()

    registry.save()
    reloaded = AR.AssetRegistry(registry.path)
    assert reloaded.get_appearance_manifest(appearance_key) == manifest
    assert reloaded.entries == entries_before
    reloaded.assert_no_appearance_in_geometry()


def test_typed_registration_refuses_unknown_and_ambiguous_base_namespaces(tmp_path):
    """A base must identify exactly one geometry or scene, never neither or both."""
    artifact = tmp_path / "mug.splat.ply"
    registry = _registry(tmp_path / "registry.json")

    unknown = _manifest(artifact, base_key="f" * 16)
    with pytest.raises(ValueError, match="unknown base"):
        registry.register_appearance_manifest(unknown, resolve_artifact=lambda uri: artifact)

    registry.scenes["b" * 16] = {"fixtures": [], "source": "collision fixture"}
    ambiguous = _manifest(artifact)
    with pytest.raises(ValueError, match="ambiguous"):
        registry.register_appearance_manifest(ambiguous, resolve_artifact=lambda uri: artifact)
    assert not registry.appearance


def test_typed_registration_refuses_artifact_replaced_behind_the_uri(tmp_path):
    """A still-resolving path must not admit bytes different from the manifest."""
    artifact = tmp_path / "mug.splat.ply"
    manifest = _manifest(artifact)
    artifact.write_bytes(b"replacement")
    registry = _registry(tmp_path / "registry.json")

    with pytest.raises(ValueError, match="artifact_sha256"):
        registry.register_appearance_manifest(manifest, resolve_artifact=lambda uri: artifact)
    assert not registry.appearance


@pytest.mark.parametrize("qa_status", ["ERROR", "INCOMPLETE"])
def test_failed_qa_manifest_can_be_audited_but_not_used_by_runtime(tmp_path, qa_status):
    """Persistence keeps failure evidence; admission remains an explicit later gate."""
    artifact = tmp_path / f"{qa_status.lower()}.ply"
    manifest = _manifest(artifact, qa_status=qa_status)
    registry = _registry(tmp_path / "registry.json")

    key = registry.register_appearance_manifest(manifest, resolve_artifact=lambda uri: artifact)

    loaded = registry.get_appearance_manifest(key)
    assert loaded.qa_status == qa_status
    with pytest.raises(ValueError, match="not runtime-ready"):
        loaded.assert_runtime_ready(lambda uri: pytest.fail("non-PASS must fail before IO"))


def test_typed_read_refuses_manifest_tampering_and_legacy_untyped_records(tmp_path):
    """Disk parsing is not trust: typed content is rebuilt and its digest rechecked."""
    artifact = tmp_path / "mug.splat.ply"
    manifest = _manifest(artifact)
    registry = _registry(tmp_path / "registry.json")
    key = registry.register_appearance_manifest(manifest, resolve_artifact=lambda uri: artifact)
    registry.appearance[key]["manifest"]["source"] = "tampered"
    with pytest.raises(ValueError, match="manifest_sha256"):
        registry.get_appearance_manifest(key)

    legacy = AR.AssetRegistry(str(tmp_path / "legacy.json"))
    legacy.add("1" * 16, source="ycb", upstream_lineage=["YCB"], license="L")
    legacy_key = legacy.add_appearance("1" * 16, "gaussian_splat", source="gsplat")
    with pytest.raises(ValueError, match="INCOMPLETE"):
        legacy.get_appearance_manifest(legacy_key)


def test_typed_read_revalidates_base_namespace_and_recorded_base_type(tmp_path):
    """A valid-at-registration base can later disappear, collide, or be relabelled."""
    artifact = tmp_path / "mug.splat.ply"
    manifest = _manifest(artifact)

    missing = _registry(tmp_path / "missing.json")
    missing_key = missing.register_appearance_manifest(
        manifest, resolve_artifact=lambda uri: artifact
    )
    del missing.entries[manifest.base_key]
    with pytest.raises(ValueError, match="unknown base"):
        missing.get_appearance_manifest(missing_key)

    ambiguous = _registry(tmp_path / "ambiguous.json")
    ambiguous_key = ambiguous.register_appearance_manifest(
        manifest, resolve_artifact=lambda uri: artifact
    )
    ambiguous.scenes[manifest.base_key] = {"fixtures": [], "source": "collision"}
    with pytest.raises(ValueError, match="ambiguous"):
        ambiguous.get_appearance_manifest(ambiguous_key)

    wrong_type = _registry(tmp_path / "wrong_type.json")
    wrong_type_key = wrong_type.register_appearance_manifest(
        manifest, resolve_artifact=lambda uri: artifact
    )
    wrong_type.appearance[wrong_type_key]["base_is_geometry"] = False
    with pytest.raises(ValueError, match="base_is_geometry"):
        wrong_type.get_appearance_manifest(wrong_type_key)


def test_typed_registry_binds_the_key_to_the_requested_manifest_content(tmp_path):
    """A self-consistent record under the wrong key must not win via ``setdefault``."""
    artifact = tmp_path / "mug.splat.ply"
    requested = _manifest(artifact)
    registry = _registry(tmp_path / "registry.json")
    key = registry.register_appearance_manifest(
        requested, resolve_artifact=lambda uri: artifact
    )

    other_payload = requested.to_dict()
    other_payload["producer"] = "different-producer"
    other = AppearanceAssetManifest.from_dict(other_payload)
    registry.appearance[key]["manifest"] = other.to_dict()
    registry.appearance[key]["manifest_sha256"] = other.content_sha256()

    with pytest.raises(ValueError, match="requested manifest"):
        registry.register_appearance_manifest(requested, resolve_artifact=lambda uri: artifact)

    moved_key = "app:" + "0" * 16
    registry.appearance[moved_key] = registry.appearance.pop(key)
    with pytest.raises(ValueError, match="appearance key"):
        registry.get_appearance_manifest(moved_key)


def test_typed_manifest_can_attach_to_a_scene_without_minting_geometry(tmp_path):
    """Scene appearance uses the same manifest while registry derives base type."""
    artifact = tmp_path / "room.splat.ply"
    registry = AR.AssetRegistry(str(tmp_path / "registry.json"))
    scene_key = registry.register_scene(["counter", "sink"], [[0, 0, 0], [1, 0, 0]])
    manifest = _manifest(artifact, base_key=scene_key)

    key = registry.register_appearance_manifest(manifest, resolve_artifact=lambda uri: artifact)

    assert registry.appearance[key]["base_is_geometry"] is False
    assert not registry.entries
    assert registry.get_appearance_manifest(key) == manifest


def test_manifest_registry_and_source_catalog_share_one_appearance_vocabulary():
    """Drifting kind lists could route one artifact to two different identity layers."""
    assert frozenset(AR.APPEARANCE_KINDS) == SC.APPEARANCE_CONTENT_KINDS
