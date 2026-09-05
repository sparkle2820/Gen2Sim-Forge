#!/usr/bin/env python3
"""Immutable identity and provenance record for one appearance artifact.

The manifest describes pixels attached to an already-registered physics asset or
scene.  It never creates geometry identity; :mod:`asset_registry` remains the
owner of that boundary.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Tuple

from appearance_transforms import as_rigid_transform


APPEARANCE_MANIFEST_SCHEMA_VERSION = 1
APPEARANCE_KINDS = (
    "gaussian_splat",
    "nerf",
    "generated_video",
    "texture_bake",
    "video_observation",
)
# MuJoCo/OpenGL camera frame: +X right, +Y up, view direction -Z.  Camera poses
# are camera-to-world (T_world_camera); translation is in metres.
CAMERA_CONVENTION = "mujoco_opengl_c2w"
QA_STATUSES = frozenset({"PASS", "ERROR", "INCOMPLETE"})
_DIGEST_FIELDS = (
    "artifact_sha256",
    "config_sha256",
    "training_view_manifest_sha256",
    "qa_report_sha256",
)


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    )


@dataclass(frozen=True)
class AppearanceAssetManifest:
    schema_version: int
    base_key: str
    kind: str
    artifact_uri: str
    artifact_sha256: str
    producer: str
    producer_version: str
    config_sha256: str
    source: str
    license: str
    redistribution: str
    point_count: Optional[int]
    sh_degree: Optional[int]
    storage_format: str
    length_unit: str
    T_object_splat: Tuple[Tuple[float, float, float, float], ...]
    camera_convention: str
    training_view_manifest_sha256: str
    qa_status: str
    qa_reasons: Tuple[str, ...]
    qa_report_sha256: str

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int \
                or self.schema_version != APPEARANCE_MANIFEST_SCHEMA_VERSION:
            raise ValueError(
                "appearance manifest schema_version must be "
                f"{APPEARANCE_MANIFEST_SCHEMA_VERSION}; got {self.schema_version!r}. "
                "Write a migration instead of guessing field meanings."
            )
        for name in _DIGEST_FIELDS:
            if not _is_sha256(getattr(self, name)):
                raise ValueError(f"{name} must be exactly 64 lowercase hexadecimal characters")
        if self.kind not in APPEARANCE_KINDS:
            raise ValueError(f"kind must be one of {list(APPEARANCE_KINDS)}; got {self.kind!r}")
        for name in (
            "base_key", "artifact_uri", "producer", "producer_version",
            "source", "redistribution", "storage_format",
        ):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ValueError(f"{name} must be a non-empty string")
        if not isinstance(self.license, str) or self.license.strip().upper() in {
            "", "UNKNOWN", "UNDECLARED"
        }:
            raise ValueError("license must explicitly cover the appearance artifact")
        if self.length_unit != "m":
            raise ValueError(
                f"length_unit must be 'm' at the runtime boundary; got {self.length_unit!r}"
            )
        if self.camera_convention != CAMERA_CONVENTION:
            raise ValueError(
                f"camera_convention must be {CAMERA_CONVENTION!r}; "
                f"got {self.camera_convention!r}"
            )
        if self.kind == "gaussian_splat":
            if isinstance(self.point_count, bool) or not isinstance(self.point_count, int) \
                    or self.point_count <= 0:
                raise ValueError("point_count must be a positive integer for gaussian_splat")
            if isinstance(self.sh_degree, bool) or not isinstance(self.sh_degree, int) \
                    or self.sh_degree < 0:
                raise ValueError("sh_degree must be a non-negative integer for gaussian_splat")
        elif self.point_count is not None or self.sh_degree is not None:
            raise ValueError(
                f"point_count and sh_degree must be explicit null for kind={self.kind!r}"
            )
        if not isinstance(self.qa_reasons, (list, tuple)) or any(
            not isinstance(reason, str) or not reason.strip() for reason in self.qa_reasons
        ):
            raise ValueError("qa_reasons must be a list of non-empty strings")
        object.__setattr__(self, "qa_reasons", tuple(self.qa_reasons))
        if self.qa_status not in QA_STATUSES:
            raise ValueError(f"qa_status must be one of {sorted(QA_STATUSES)}; got {self.qa_status!r}")
        if self.qa_status == "PASS" and self.qa_reasons:
            raise ValueError("qa_reasons must be empty when qa_status is PASS")
        if self.qa_status != "PASS" and not self.qa_reasons:
            raise ValueError(f"qa_reasons must explain qa_status={self.qa_status!r}")
        transform = as_rigid_transform(self.T_object_splat, name="T_object_splat")
        object.__setattr__(
            self,
            "T_object_splat",
            tuple(tuple(float(value) for value in row) for row in transform),
        )

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "AppearanceAssetManifest":
        if not isinstance(payload, Mapping):
            raise ValueError("appearance manifest must contain a mapping")
        required = {field.name for field in fields(cls)}
        missing = sorted(required - set(payload))
        if missing:
            raise ValueError(f"appearance manifest missing required fields: {missing}")
        unknown = sorted(set(payload) - required)
        if unknown:
            raise ValueError(f"appearance manifest has unknown fields: {unknown}")
        return cls(
            schema_version=payload["schema_version"],
            base_key=payload["base_key"],
            kind=payload["kind"],
            artifact_uri=payload["artifact_uri"],
            artifact_sha256=payload["artifact_sha256"],
            producer=payload["producer"],
            producer_version=payload["producer_version"],
            config_sha256=payload["config_sha256"],
            source=payload["source"],
            license=payload["license"],
            redistribution=payload["redistribution"],
            point_count=payload["point_count"],
            sh_degree=payload["sh_degree"],
            storage_format=payload["storage_format"],
            length_unit=payload["length_unit"],
            T_object_splat=tuple(tuple(float(x) for x in row)
                                 for row in payload["T_object_splat"]),
            camera_convention=payload["camera_convention"],
            training_view_manifest_sha256=payload["training_view_manifest_sha256"],
            qa_status=payload["qa_status"],
            qa_reasons=payload["qa_reasons"],
            qa_report_sha256=payload["qa_report_sha256"],
        )

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["T_object_splat"] = [list(row) for row in self.T_object_splat]
        payload["qa_reasons"] = list(self.qa_reasons)
        return payload

    def content_sha256(self) -> str:
        """Canonical identity of the complete manifest, independent of JSON layout."""
        encoded = json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def to_json(self, path: str | Path) -> None:
        """Atomically persist the same mapping consumed by :meth:`from_json`."""
        output_path = Path(path)
        temporary_path = output_path.with_name(output_path.name + ".tmp")
        with temporary_path.open("w", encoding="utf-8") as stream:
            json.dump(self.to_dict(), stream, indent=2, sort_keys=True, ensure_ascii=False)
            stream.write("\n")
        os.replace(temporary_path, output_path)

    @classmethod
    def from_json(cls, path: str | Path) -> "AppearanceAssetManifest":
        """Load JSON and re-run every mapping and dataclass invariant."""
        input_path = Path(path)
        try:
            with input_path.open("r", encoding="utf-8") as stream:
                payload = json.load(stream)
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"cannot load appearance manifest {input_path}: {exc}") from exc
        return cls.from_dict(payload)

    def verify_artifact(self, resolve_uri: Callable[[str], str | Path]) -> None:
        """Resolve the URI and require the current bytes to match ``artifact_sha256``."""
        artifact_path = Path(resolve_uri(self.artifact_uri))
        digest = hashlib.sha256()
        try:
            with artifact_path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1 << 20), b""):
                    digest.update(chunk)
        except OSError as exc:
            raise ValueError(
                f"cannot read appearance artifact {self.artifact_uri!r} at {artifact_path}: {exc}"
            ) from exc
        observed = digest.hexdigest()
        if observed != self.artifact_sha256:
            raise ValueError(
                f"artifact_sha256 mismatch for {self.artifact_uri!r}: "
                f"manifest={self.artifact_sha256}, observed={observed}"
            )

    def assert_runtime_ready(self, resolve_uri: Callable[[str], str | Path]) -> None:
        """Require an admitted verdict and re-check immutable bytes at consumption."""
        if self.qa_status != "PASS":
            raise ValueError(
                f"appearance manifest is not runtime-ready: qa_status={self.qa_status!r}; "
                f"reasons={list(self.qa_reasons)!r}"
            )
        self.verify_artifact(resolve_uri)
