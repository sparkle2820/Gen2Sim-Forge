#!/usr/bin/env python3
"""Contracts for geometry-locked appearance asset manifests.

The manifest is the admission boundary between an appearance compiler and every
runtime consumer.  These tests deliberately exercise only its public mapping
interface: callers should not need to know how validation or canonicalisation is
implemented, and loading a JSON-shaped record must re-run every gate.
"""
from __future__ import annotations

import hashlib
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _modpath import setup as _modpath_setup; _modpath_setup()
from appearance_manifest import (  # noqa: E402
    APPEARANCE_KINDS,
    APPEARANCE_MANIFEST_SCHEMA_VERSION,
    CAMERA_CONVENTION,
    AppearanceAssetManifest,
)


def _valid_payload() -> dict:
    return {
        "schema_version": APPEARANCE_MANIFEST_SCHEMA_VERSION,
        "base_key": "b" * 16,
        "kind": "gaussian_splat",
        "artifact_uri": "artifacts/mug.splat.ply",
        "artifact_sha256": "a" * 64,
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
        "qa_status": "PASS",
        "qa_reasons": [],
        "qa_report_sha256": "e" * 64,
    }


def test_valid_manifest_round_trips_through_the_public_mapping_seam():
    """A compiler record must survive the exact JSON-shaped seam the runtime reads.

    This is the tracer bullet for P0.  It proves the proposed schema can express
    one admitted Gaussian-splat asset before any individual refusal rule is added.
    """
    payload = _valid_payload()

    manifest = AppearanceAssetManifest.from_dict(payload)

    assert manifest.base_key == payload["base_key"]
    assert manifest.qa_status == "PASS"
    assert manifest.to_dict() == payload


@pytest.mark.parametrize("missing_field", sorted(_valid_payload()))
def test_every_manifest_field_is_required_and_missing_fields_are_adjudicated(missing_field):
    """A partial artifact must be rejected as a schema verdict, not crash later.

    Every listed field is required even when its value may be ``None`` for a
    non-splat representation.  Explicit null and silent absence are different
    provenance claims, so a loader may not fill either from convention.
    """
    payload = _valid_payload()
    del payload[missing_field]

    with pytest.raises(ValueError, match=r"missing required fields.*" + missing_field):
        AppearanceAssetManifest.from_dict(payload)


def test_unknown_schema_version_is_refused_instead_of_guessed():
    """Field meanings may change across versions, so loaders must demand migration."""
    payload = _valid_payload()
    payload["schema_version"] += 1

    with pytest.raises(ValueError, match="schema_version"):
        AppearanceAssetManifest.from_dict(payload)


@pytest.mark.parametrize("lookalike", [True, 1.0])
def test_schema_version_requires_an_integer_not_an_equal_lookalike(lookalike):
    """JSON booleans and floats must not pass through Python's loose equality."""
    payload = _valid_payload()
    payload["schema_version"] = lookalike

    with pytest.raises(ValueError, match="schema_version"):
        AppearanceAssetManifest.from_dict(payload)


@pytest.mark.parametrize(
    "digest_field",
    [
        "artifact_sha256",
        "config_sha256",
        "training_view_manifest_sha256",
        "qa_report_sha256",
    ],
)
def test_every_content_reference_requires_a_canonical_sha256(digest_field):
    """A path or label is not immutable; every referenced artifact needs 64 hex."""
    payload = _valid_payload()
    payload[digest_field] = "NOT-A-CONTENT-DIGEST"

    with pytest.raises(ValueError, match=digest_field):
        AppearanceAssetManifest.from_dict(payload)


@pytest.mark.parametrize(
    "bad_transform",
    [
        pytest.param(
            [[-1.0, 0.0, 0.0, 0.0],
             [0.0, 1.0, 0.0, 0.0],
             [0.0, 0.0, 1.0, 0.0],
             [0.0, 0.0, 0.0, 1.0]],
            id="wrong-single-axis-flip",
        ),
        pytest.param(
            [[1.0, 0.0, 0.0, float("nan")],
             [0.0, 1.0, 0.0, 0.0],
             [0.0, 0.0, 1.0, 0.0],
             [0.0, 0.0, 0.0, 1.0]],
            id="nonfinite",
        ),
    ],
)
def test_manifest_refuses_non_SE3_object_to_splat_transforms(bad_transform):
    """Appearance alignment may rotate/translate, but never rescale or mirror physics."""
    payload = _valid_payload()
    payload["T_object_splat"] = bad_transform

    with pytest.raises(ValueError, match="T_object_splat"):
        AppearanceAssetManifest.from_dict(payload)


def test_unknown_fields_are_refused_instead_of_silently_ignored():
    """A misspelled provenance key must not coexist with a plausible default field."""
    payload = _valid_payload()
    payload["licence"] = payload["license"]

    with pytest.raises(ValueError, match=r"unknown fields.*licence"):
        AppearanceAssetManifest.from_dict(payload)


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        pytest.param("base_key", "", id="blank-base-key"),
        pytest.param("kind", "mesh", id="geometry-kind"),
        pytest.param("artifact_uri", "", id="blank-artifact-uri"),
        pytest.param("producer", "", id="blank-producer"),
        pytest.param("producer_version", "", id="blank-producer-version"),
        pytest.param("source", "", id="blank-source"),
        pytest.param("license", "UNDECLARED", id="undeclared-license"),
        pytest.param("redistribution", "", id="blank-redistribution"),
        pytest.param("storage_format", "", id="blank-storage-format"),
        pytest.param("length_unit", "cm", id="non-runtime-unit"),
        pytest.param("camera_convention", "opencv_w2c", id="unknown-camera-convention"),
        pytest.param("point_count", 0, id="empty-splat"),
        pytest.param("sh_degree", -1, id="negative-sh-degree"),
    ],
)
def test_manifest_refuses_ambiguous_or_unsupported_scalar_contracts(field, bad_value):
    """Identity, provenance, units, and representation cannot be inferred at runtime."""
    payload = _valid_payload()
    payload[field] = bad_value

    with pytest.raises(ValueError, match=field):
        AppearanceAssetManifest.from_dict(payload)

    assert "mesh" not in APPEARANCE_KINDS


@pytest.mark.parametrize("kind", sorted(set(APPEARANCE_KINDS) - {"gaussian_splat"}))
def test_non_splat_kinds_use_explicit_null_for_splat_only_fields(kind):
    """Null means not applicable; zero or copied GS metadata would be a false claim."""
    payload = _valid_payload()
    payload.update(kind=kind, point_count=None, sh_degree=None)
    assert AppearanceAssetManifest.from_dict(payload).kind == kind

    payload["point_count"] = 1
    with pytest.raises(ValueError, match="point_count"):
        AppearanceAssetManifest.from_dict(payload)


@pytest.mark.parametrize("qa_status", ["ERROR", "INCOMPLETE"])
def test_non_pass_manifests_remain_auditable_but_are_not_runtime_ready(qa_status):
    """Registry may retain a failed compiler verdict; rollout may consume only PASS."""
    payload = _valid_payload()
    payload["qa_status"] = qa_status
    payload["qa_reasons"] = ["occlusion_gate did not complete"]
    manifest = AppearanceAssetManifest.from_dict(payload)

    with pytest.raises(ValueError, match=r"runtime-ready.*" + qa_status):
        manifest.assert_runtime_ready(lambda uri: pytest.fail("ERROR must fail before IO"))


def test_pass_manifest_is_runtime_ready_only_while_artifact_bytes_match(tmp_path):
    """PASS is necessary but stale/replaced artifact bytes still fail at consumption."""
    artifact = tmp_path / "mug.splat.ply"
    artifact.write_bytes(b"runtime artifact")
    payload = _valid_payload()
    payload["artifact_sha256"] = hashlib.sha256(artifact.read_bytes()).hexdigest()
    manifest = AppearanceAssetManifest.from_dict(payload)

    manifest.assert_runtime_ready(lambda uri: artifact)
    artifact.write_bytes(b"artifact replaced after registration")

    with pytest.raises(ValueError, match="artifact_sha256"):
        manifest.assert_runtime_ready(lambda uri: artifact)


@pytest.mark.parametrize(
    ("qa_status", "qa_reasons"),
    [
        pytest.param("SKIPPED", [], id="unknown-status"),
        pytest.param("ERROR", [], id="error-without-reason"),
        pytest.param("INCOMPLETE", [], id="incomplete-without-reason"),
        pytest.param("PASS", ["geometry_gate failed"], id="pass-with-failure-reason"),
    ],
)
def test_qa_verdict_and_reasons_cannot_contradict_each_other(qa_status, qa_reasons):
    """A status without its diagnostic, or PASS carrying failure text, is unauditable."""
    payload = _valid_payload()
    payload["qa_status"] = qa_status
    payload["qa_reasons"] = qa_reasons

    with pytest.raises(ValueError, match="qa_"):
        AppearanceAssetManifest.from_dict(payload)


@pytest.mark.parametrize("qa_reasons", ["one prose string", [""]])
def test_qa_reasons_are_a_list_of_nonempty_machine_readable_reasons(qa_reasons):
    """A reason list must not silently become characters or carry empty placeholders."""
    payload = _valid_payload()
    payload["qa_status"] = "ERROR"
    payload["qa_reasons"] = qa_reasons

    with pytest.raises(ValueError, match="qa_reasons"):
        AppearanceAssetManifest.from_dict(payload)


def test_json_round_trip_revalidates_and_preserves_canonical_digest(tmp_path):
    """Writer and reader share one schema, and identity depends on canonical content."""
    path = tmp_path / "appearance.json"
    manifest = AppearanceAssetManifest.from_dict(_valid_payload())

    manifest.to_json(path)
    loaded = AppearanceAssetManifest.from_json(path)

    assert loaded == manifest
    assert loaded.content_sha256() == manifest.content_sha256()
    assert len(loaded.content_sha256()) == 64


def test_artifact_bytes_must_still_match_the_manifest_digest(tmp_path):
    """A URI may keep resolving after replacement; only bytes establish identity."""
    artifact = tmp_path / "mug.splat.ply"
    artifact.write_bytes(b"original splat bytes")
    payload = _valid_payload()
    payload["artifact_uri"] = "artifact://mug.splat.ply"
    payload["artifact_sha256"] = hashlib.sha256(artifact.read_bytes()).hexdigest()
    manifest = AppearanceAssetManifest.from_dict(payload)

    manifest.verify_artifact(lambda uri: artifact)
    artifact.write_bytes(b"replaced splat bytes")

    with pytest.raises(ValueError, match="artifact_sha256"):
        manifest.verify_artifact(lambda uri: artifact)
