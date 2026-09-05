#!/usr/bin/env python3
"""Atomic CPU-only recorder for paired native and appearance frames.

P0 intentionally records one synchronous main/wrist frame per expected world.
Each worker owns a separate bundle.  A hidden sibling staging directory is
published as a whole only after every indexed file and digest is verified.
"""
from __future__ import annotations

import ctypes
import errno
import hashlib
import json
import math
import os
import tempfile
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence, Tuple

import numpy as np

from appearance_renderer import (
    AppearanceInstancePose,
    CameraSpec,
    FrameStamp,
    PhysicsContact,
    PhysicsSnapshot,
    RenderedAppearance,
)


RECORDER_SCHEMA_VERSION = 1
RECORDER_STATUSES = frozenset({"COMPLETE", "ERROR", "INCOMPLETE"})
_CAMERA_ROLES = ("main", "wrist")
_NPZ_KEYS = frozenset({
    "metadata_json_utf8",
    "qpos",
    "qvel",
    "native_rgb_main",
    "native_rgb_wrist",
    "appearance_rgb_main",
    "appearance_rgb_wrist",
})


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    )


def _nonempty(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _nonnegative_int(name: str, value: Any) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer; got {value!r}")
    return value


def _positive_int(name: str, value: Any) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer; got {value!r}")
    return value


def _readonly_rgb(name: str, value: Any, expected_shape) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype != np.uint8 or array.shape != expected_shape:
        raise ValueError(
            f"{name} must have dtype uint8 and shape {expected_shape}; "
            f"got dtype={array.dtype}, shape={array.shape}"
        )
    owned = array.copy()
    owned.setflags(write=False)
    return owned


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def _require_exact_mapping(
    name: str, payload: Any, required: set[str]
) -> Mapping[str, Any]:
    if not isinstance(payload, Mapping):
        raise ValueError(f"{name} must be a mapping")
    missing = sorted(required - set(payload))
    unknown = sorted(set(payload) - required)
    if missing:
        raise ValueError(f"{name} missing required fields: {missing}")
    if unknown:
        raise ValueError(f"{name} has unknown fields: {unknown}")
    return payload


def _publish_directory_noreplace(source: Path, destination: Path) -> None:
    """Atomically publish a directory without replacing a racing destination."""
    libc = ctypes.CDLL(None, use_errno=True)
    renameat2 = getattr(libc, "renameat2", None)
    if renameat2 is None:
        raise RuntimeError(
            "atomic no-replace directory publication requires Linux renameat2"
        )
    renameat2.argtypes = (
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    )
    renameat2.restype = ctypes.c_int
    at_fdcwd = -100
    rename_noreplace = 1
    result = renameat2(
        at_fdcwd,
        os.fsencode(source),
        at_fdcwd,
        os.fsencode(destination),
        rename_noreplace,
    )
    if result == 0:
        return
    error_number = ctypes.get_errno()
    if error_number == errno.EEXIST:
        raise FileExistsError(
            error_number,
            os.strerror(error_number),
            str(destination),
        )
    raise OSError(error_number, os.strerror(error_number), str(destination))


def _advance_timeline(record: "PairedFrameRecord", proposed: dict[int, tuple]) -> None:
    """Validate and stage one world's next timestamp without mutating recorder state."""
    frame = record.snapshot.frame
    current = (
        frame.episode_index,
        frame.task_slot,
        frame.state_id,
        frame.control_step,
        frame.physics_substep,
        frame.sim_time_s,
    )
    previous = proposed.get(frame.world_index)
    if previous is not None:
        previous_episode, previous_task, previous_state, previous_control, \
            previous_substep, previous_time = previous
        if frame.episode_index < previous_episode:
            raise ValueError("episode_index moved backwards within one world")
        if frame.episode_index == previous_episode:
            if frame.task_slot != previous_task or frame.state_id != previous_state:
                raise ValueError("task_slot/state_id drifted within one episode")
            if (frame.control_step, frame.physics_substep) <= (
                previous_control, previous_substep
            ):
                raise ValueError("control_step/physics_substep did not strictly advance")
            if frame.sim_time_s <= previous_time:
                raise ValueError("sim_time_s did not strictly advance within one episode")
    proposed[frame.world_index] = current


@dataclass(frozen=True, eq=False)
class PairedCameraRecord:
    """One native/appearance camera pair bound to the same calibrated sample."""

    camera: CameraSpec
    native_rgb: np.ndarray
    appearance: RenderedAppearance

    def __post_init__(self) -> None:
        if not isinstance(self.camera, CameraSpec):
            raise TypeError("camera must be a CameraSpec")
        if not isinstance(self.appearance, RenderedAppearance):
            raise TypeError("appearance must be a RenderedAppearance")
        if self.camera.sample_age_s != 0.0:
            raise ValueError("P0 recorder requires synchronous camera sample_age_s == 0")
        if self.appearance.frame != self.camera.frame:
            raise ValueError("native camera and appearance frame stamps disagree")
        if self.appearance.camera != self.camera:
            raise ValueError("appearance camera calibration disagrees with native camera")
        expected_shape = (self.camera.height, self.camera.width, 3)
        object.__setattr__(
            self,
            "native_rgb",
            _readonly_rgb("native_rgb", self.native_rgb, expected_shape),
        )


@dataclass(frozen=True)
class PairedFrameRecord:
    """Minimal P0 paired capture for one worker-local world."""

    snapshot: PhysicsSnapshot
    cameras: Tuple[PairedCameraRecord, ...]
    physics_release_digest: str
    policy_digest: str

    def __post_init__(self) -> None:
        if not isinstance(self.snapshot, PhysicsSnapshot):
            raise TypeError("snapshot must be a PhysicsSnapshot")
        cameras = tuple(self.cameras)
        if any(not isinstance(camera, PairedCameraRecord) for camera in cameras):
            raise TypeError("cameras must contain only PairedCameraRecord values")
        roles = [camera.camera.camera_role for camera in cameras]
        if len(cameras) != 2 or set(roles) != set(_CAMERA_ROLES) or len(set(roles)) != 2:
            raise ValueError("P0 paired record requires exactly one main and one wrist camera")
        for camera in cameras:
            if camera.camera.frame != self.snapshot.frame:
                raise ValueError("snapshot and every camera must carry the exact same FrameStamp")
        backends = {camera.appearance.renderer_backend for camera in cameras}
        if len(backends) != 1:
            raise ValueError("main and wrist appearance renderer_backend values disagree")
        manifest_digests = {camera.appearance.manifest_sha256 for camera in cameras}
        if len(manifest_digests) != 1:
            raise ValueError("main and wrist appearance manifest digests disagree")
        object.__setattr__(
            self,
            "cameras",
            tuple(sorted(cameras, key=lambda camera: camera.camera.camera_role)),
        )
        for name in ("physics_release_digest", "policy_digest"):
            if not _is_sha256(getattr(self, name)):
                raise ValueError(
                    f"{name} must be exactly 64 lowercase hexadecimal characters"
                )

    @property
    def renderer_backend(self) -> str:
        return self.cameras[0].appearance.renderer_backend

    @property
    def appearance_manifest_digest(self) -> str:
        return self.cameras[0].appearance.manifest_sha256


@dataclass(frozen=True)
class BatchArtifact:
    capture_index: int
    relative_paths: Tuple[str, ...]
    sha256: Tuple[str, ...]
    frame_count: int

    def __post_init__(self) -> None:
        _nonnegative_int("capture_index", self.capture_index)
        paths = tuple(self.relative_paths)
        digests = tuple(self.sha256)
        if not paths or len(paths) != len(digests):
            raise ValueError("batch relative_paths and sha256 must be non-empty and aligned")
        if any(not isinstance(path, str) or not path for path in paths):
            raise ValueError("batch relative_paths must contain non-empty strings")
        if any(not _is_sha256(digest) for digest in digests):
            raise ValueError("batch sha256 values must be canonical SHA-256 digests")
        if type(self.frame_count) is not int or self.frame_count != len(paths):
            raise ValueError("batch frame_count must equal the number of relative_paths")
        object.__setattr__(self, "relative_paths", paths)
        object.__setattr__(self, "sha256", digests)


@dataclass(frozen=True)
class RecorderManifest:
    schema_version: int
    capture_status: str
    reasons: Tuple[str, ...]
    run_id: str
    worker_index: int
    world_indices: Tuple[int, ...]
    physics_substeps_per_control: int
    renderer_backend: str
    capture_count: int
    frame_count: int
    batches: Tuple[BatchArtifact, ...]

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int \
                or self.schema_version != RECORDER_SCHEMA_VERSION:
            raise ValueError(
                f"recorder schema_version must be {RECORDER_SCHEMA_VERSION}; "
                f"got {self.schema_version!r}"
            )
        if self.capture_status not in RECORDER_STATUSES:
            raise ValueError(
                f"capture_status must be one of {sorted(RECORDER_STATUSES)}; "
                f"got {self.capture_status!r}"
            )
        if not isinstance(self.reasons, (list, tuple)) or any(
            not isinstance(reason, str) or not reason.strip() for reason in self.reasons
        ):
            raise ValueError("reasons must be a list of non-empty strings")
        reasons = tuple(reason.strip() for reason in self.reasons)
        if self.capture_status == "COMPLETE" and reasons:
            raise ValueError("COMPLETE recorder manifest must have no reasons")
        if self.capture_status != "COMPLETE" and not reasons:
            raise ValueError(f"{self.capture_status} recorder manifest requires reasons")
        object.__setattr__(self, "reasons", reasons)
        object.__setattr__(self, "run_id", _nonempty("run_id", self.run_id))
        _nonnegative_int("worker_index", self.worker_index)
        worlds = tuple(self.world_indices)
        if not worlds or any(type(world) is not int or world < 0 for world in worlds):
            raise ValueError("world_indices must be non-empty non-negative integers")
        if len(worlds) != len(set(worlds)) or worlds != tuple(sorted(worlds)):
            raise ValueError("world_indices must be unique and sorted")
        object.__setattr__(self, "world_indices", worlds)
        _positive_int("physics_substeps_per_control", self.physics_substeps_per_control)
        object.__setattr__(
            self,
            "renderer_backend",
            _nonempty("renderer_backend", self.renderer_backend),
        )
        batches = tuple(self.batches)
        if any(not isinstance(batch, BatchArtifact) for batch in batches):
            raise TypeError("batches must contain only BatchArtifact values")
        if [batch.capture_index for batch in batches] != list(range(len(batches))):
            raise ValueError("batch capture_index values must be contiguous from zero")
        object.__setattr__(self, "batches", batches)
        if type(self.capture_count) is not int or self.capture_count != len(batches):
            raise ValueError("capture_count must equal len(batches)")
        expected_frames = sum(batch.frame_count for batch in batches)
        if type(self.frame_count) is not int or self.frame_count != expected_frames:
            raise ValueError("frame_count must equal the sum of batch frame counts")
        if self.capture_status == "COMPLETE" and not batches:
            raise ValueError("COMPLETE recorder manifest requires at least one batch")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "RecorderManifest":
        if not isinstance(payload, Mapping):
            raise ValueError("recorder manifest must contain a mapping")
        required = {
            "schema_version", "capture_status", "reasons", "run_id", "worker_index",
            "world_indices", "physics_substeps_per_control", "renderer_backend",
            "capture_count", "frame_count", "batches",
        }
        missing = sorted(required - set(payload))
        unknown = sorted(set(payload) - required)
        if missing:
            raise ValueError(f"recorder manifest missing required fields: {missing}")
        if unknown:
            raise ValueError(f"recorder manifest has unknown fields: {unknown}")
        try:
            batches = tuple(BatchArtifact(**batch) for batch in payload["batches"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid recorder batch manifest: {exc}") from exc
        return cls(
            schema_version=payload["schema_version"],
            capture_status=payload["capture_status"],
            reasons=payload["reasons"],
            run_id=payload["run_id"],
            worker_index=payload["worker_index"],
            world_indices=payload["world_indices"],
            physics_substeps_per_control=payload["physics_substeps_per_control"],
            renderer_backend=payload["renderer_backend"],
            capture_count=payload["capture_count"],
            frame_count=payload["frame_count"],
            batches=batches,
        )


def _record_metadata(record: PairedFrameRecord) -> dict:
    return {
        "snapshot": {
            "frame": asdict(record.snapshot.frame),
            "instance_poses": [asdict(pose) for pose in record.snapshot.instance_poses],
            "contacts": [asdict(contact) for contact in record.snapshot.contacts],
            "reward": record.snapshot.reward,
            "predicate_vector": list(record.snapshot.predicate_vector),
        },
        "cameras": [
            {
                "camera": asdict(camera.camera),
                "appearance": {
                    "renderer_backend": camera.appearance.renderer_backend,
                    "manifest_sha256": camera.appearance.manifest_sha256,
                },
            }
            for camera in record.cameras
        ],
        "physics_release_digest": record.physics_release_digest,
        "policy_digest": record.policy_digest,
    }


def _camera_from_dict(payload: Mapping[str, Any]) -> CameraSpec:
    if not isinstance(payload, Mapping):
        raise ValueError("camera metadata must be a mapping")
    camera_payload = dict(payload)
    try:
        camera_payload["frame"] = FrameStamp(**camera_payload["frame"])
        return CameraSpec(**camera_payload)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid camera metadata: {exc}") from exc


def _record_from_npz(path: Path) -> PairedFrameRecord:
    try:
        with np.load(path, allow_pickle=False) as archive:
            keys = frozenset(archive.files)
            if keys != _NPZ_KEYS:
                raise ValueError(
                    f"paired frame keys mismatch: missing={sorted(_NPZ_KEYS - keys)}, "
                    f"unknown={sorted(keys - _NPZ_KEYS)}"
                )
            metadata_array = np.asarray(archive["metadata_json_utf8"])
            if metadata_array.dtype != np.uint8:
                raise ValueError(
                    "metadata_json_utf8 must have dtype uint8; "
                    f"got {metadata_array.dtype}"
                )
            if metadata_array.ndim != 1:
                raise ValueError(
                    "metadata_json_utf8 must be one-dimensional; "
                    f"got shape={metadata_array.shape}"
                )
            metadata_bytes = metadata_array.tobytes()
            metadata = json.loads(metadata_bytes.decode("utf-8"))
            arrays = {name: np.asarray(archive[name]).copy() for name in _NPZ_KEYS
                      if name != "metadata_json_utf8"}
            for vector_name in ("qpos", "qvel"):
                vector = arrays[vector_name]
                if vector.dtype != np.float64:
                    raise ValueError(
                        f"{vector_name} must have dtype float64; got {vector.dtype}"
                    )
                if vector.ndim != 1:
                    raise ValueError(
                        f"{vector_name} must be one-dimensional; got shape={vector.shape}"
                    )
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"cannot load paired frame {path}: {exc}") from exc
    if not isinstance(metadata, Mapping):
        raise ValueError(f"paired frame metadata in {path} must be a mapping")
    try:
        metadata = _require_exact_mapping(
            "paired frame metadata",
            metadata,
            {
                "snapshot", "cameras", "physics_release_digest", "policy_digest",
            },
        )
        snapshot_payload = _require_exact_mapping(
            "snapshot metadata",
            metadata["snapshot"],
            {"frame", "instance_poses", "contacts", "reward", "predicate_vector"},
        )
        frame = FrameStamp(**snapshot_payload["frame"])
        snapshot = PhysicsSnapshot(
            frame=frame,
            qpos=arrays["qpos"],
            qvel=arrays["qvel"],
            instance_poses=tuple(
                AppearanceInstancePose(**pose)
                for pose in snapshot_payload["instance_poses"]
            ),
            contacts=tuple(
                PhysicsContact(**contact) for contact in snapshot_payload["contacts"]
            ),
            reward=snapshot_payload["reward"],
            predicate_vector=snapshot_payload["predicate_vector"],
        )
        cameras = []
        if not isinstance(metadata["cameras"], (list, tuple)):
            raise ValueError("camera metadata must be a list")
        for camera_metadata in metadata["cameras"]:
            camera_metadata = _require_exact_mapping(
                "camera pair metadata", camera_metadata, {"camera", "appearance"}
            )
            camera = _camera_from_dict(camera_metadata["camera"])
            role = camera.camera_role
            appearance_metadata = _require_exact_mapping(
                "appearance metadata",
                camera_metadata["appearance"],
                {"renderer_backend", "manifest_sha256"},
            )
            appearance = RenderedAppearance(
                frame=camera.frame,
                camera=camera,
                renderer_backend=appearance_metadata["renderer_backend"],
                manifest_sha256=appearance_metadata["manifest_sha256"],
                rgb=arrays[f"appearance_rgb_{role}"],
            )
            cameras.append(PairedCameraRecord(
                camera=camera,
                native_rgb=arrays[f"native_rgb_{role}"],
                appearance=appearance,
            ))
        return PairedFrameRecord(
            snapshot=snapshot,
            cameras=tuple(cameras),
            physics_release_digest=metadata["physics_release_digest"],
            policy_digest=metadata["policy_digest"],
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid paired frame metadata in {path}: {exc}") from exc


class PairedRolloutRecorder:
    """Single-writer recorder that atomically publishes one worker bundle."""

    def __init__(
        self,
        output_dir: str | Path,
        *,
        run_id: str,
        worker_index: int,
        expected_world_indices: Sequence[int],
        physics_substeps_per_control: int,
        expected_renderer_backend: str = "cpu_fake",
    ) -> None:
        self.output_dir = Path(output_dir)
        if not self.output_dir.name:
            raise ValueError("output_dir must name a bundle directory")
        if self.output_dir.exists():
            raise FileExistsError(self.output_dir)
        self.run_id = _nonempty("run_id", run_id)
        self.worker_index = _nonnegative_int("worker_index", worker_index)
        worlds = tuple(expected_world_indices)
        if not worlds or any(type(world) is not int or world < 0 for world in worlds):
            raise ValueError("expected_world_indices must be non-empty non-negative integers")
        if len(worlds) != len(set(worlds)):
            raise ValueError("expected_world_indices must be unique")
        self.expected_world_indices = tuple(sorted(worlds))
        self.physics_substeps_per_control = _positive_int(
            "physics_substeps_per_control", physics_substeps_per_control
        )
        self.expected_renderer_backend = _nonempty(
            "expected_renderer_backend", expected_renderer_backend
        )
        self.output_dir.parent.mkdir(parents=True, exist_ok=True)
        self._staging = Path(tempfile.mkdtemp(
            prefix=f".{self.output_dir.name}.tmp-",
            dir=self.output_dir.parent,
        ))
        self._frames_dir = self._staging / "frames"
        self._frames_dir.mkdir()
        self._batches: list[BatchArtifact] = []
        self._next_capture_index = 0
        self._timeline: dict[int, tuple] = {}
        self._run_digests: tuple[str, str] | None = None
        self._published = False
        self._write_error: str | None = None

    def _assert_open(self) -> None:
        if self._published:
            raise RuntimeError("recorder bundle is already published")
        if self._write_error is not None:
            raise RuntimeError(f"recorder is in ERROR after a write failure: {self._write_error}")

    def _validate_timeline(self, record: PairedFrameRecord, proposed: dict) -> None:
        _advance_timeline(record, proposed)

    def _validate_batch(
        self, capture_index: int, records: Sequence[PairedFrameRecord]
    ) -> tuple[Tuple[PairedFrameRecord, ...], dict, tuple[str, str]]:
        self._assert_open()
        if type(capture_index) is not int or capture_index != self._next_capture_index:
            raise ValueError(
                f"capture_index must be contiguous: expected {self._next_capture_index}, "
                f"got {capture_index!r}"
            )
        records = tuple(records)
        if any(not isinstance(record, PairedFrameRecord) for record in records):
            raise TypeError("records must contain only PairedFrameRecord values")
        worlds = [record.snapshot.frame.world_index for record in records]
        if len(worlds) != len(set(worlds)):
            raise ValueError("record_batch contains duplicate world_index values")
        if set(worlds) != set(self.expected_world_indices):
            raise ValueError(
                f"record_batch world set mismatch: expected={self.expected_world_indices}, "
                f"got={tuple(sorted(worlds))}"
            )
        proposed_timeline = dict(self._timeline)
        proposed_run_digests = self._run_digests
        sample_boundaries = {
            (record.snapshot.frame.sample_phase, record.snapshot.frame.physics_substep)
            for record in records
        }
        if len(sample_boundaries) != 1:
            raise ValueError(
                "record_batch must use one sample boundary for every sibling world; "
                f"got={sorted(sample_boundaries)!r}"
            )
        for record in records:
            if record.snapshot.frame.physics_substep >= self.physics_substeps_per_control:
                raise ValueError(
                    "physics_substep must be smaller than "
                    f"physics_substeps_per_control={self.physics_substeps_per_control}; "
                    f"got {record.snapshot.frame.physics_substep}"
                )
            if record.renderer_backend != self.expected_renderer_backend:
                raise ValueError(
                    f"renderer_backend mismatch: expected={self.expected_renderer_backend!r}, "
                    f"got={record.renderer_backend!r}"
                )
            record_digests = (record.physics_release_digest, record.policy_digest)
            if proposed_run_digests is None:
                proposed_run_digests = record_digests
            else:
                for name, expected, observed in zip(
                    ("physics_release_digest", "policy_digest"),
                    proposed_run_digests,
                    record_digests,
                ):
                    if observed != expected:
                        raise ValueError(
                            f"{name} changed within one recorder bundle: "
                            f"expected={expected}, got={observed}"
                        )
            self._validate_timeline(record, proposed_timeline)
        assert proposed_run_digests is not None
        return (
            tuple(sorted(records, key=lambda record: record.snapshot.frame.world_index)),
            proposed_timeline,
            proposed_run_digests,
        )

    def record_batch(
        self,
        *,
        capture_index: int,
        records: Sequence[PairedFrameRecord],
    ) -> None:
        records, proposed_timeline, proposed_run_digests = self._validate_batch(
            capture_index, records
        )
        temporary_paths = []
        final_paths = []
        try:
            for record in records:
                world_index = record.snapshot.frame.world_index
                filename = f"c{capture_index:08d}_w{world_index:06d}.npz"
                final_path = self._frames_dir / filename
                temporary_path = self._frames_dir / f".{filename}.tmp-{uuid.uuid4().hex}"
                if final_path.exists():
                    raise FileExistsError(final_path)
                temporary_paths.append(temporary_path)
                final_paths.append(final_path)
                metadata = np.frombuffer(
                    _canonical_json_bytes(_record_metadata(record)), dtype=np.uint8
                )
                cameras = {camera.camera.camera_role: camera for camera in record.cameras}
                with temporary_path.open("wb") as stream:
                    np.savez_compressed(
                        stream,
                        metadata_json_utf8=metadata,
                        qpos=np.asarray(record.snapshot.qpos, dtype=np.float64),
                        qvel=np.asarray(record.snapshot.qvel, dtype=np.float64),
                        native_rgb_main=cameras["main"].native_rgb,
                        native_rgb_wrist=cameras["wrist"].native_rgb,
                        appearance_rgb_main=cameras["main"].appearance.rgb,
                        appearance_rgb_wrist=cameras["wrist"].appearance.rgb,
                    )
            for temporary_path, final_path in zip(temporary_paths, final_paths):
                os.replace(temporary_path, final_path)

            relative_paths = tuple(str(path.relative_to(self._staging)) for path in final_paths)
            digests = tuple(_sha256_file(path) for path in final_paths)
            batch_artifact = BatchArtifact(
                capture_index=capture_index,
                relative_paths=relative_paths,
                sha256=digests,
                frame_count=len(final_paths),
            )
        except (OSError, ValueError) as exc:
            self._write_error = str(exc)
            cleanup_errors = []
            for path in temporary_paths + final_paths:
                try:
                    if path.exists() or path.is_symlink():
                        path.unlink()
                except OSError as cleanup_exc:
                    cleanup_errors.append(f"{path}: {cleanup_exc}")
            if cleanup_errors:
                self._write_error += "; rollback failed: " + "; ".join(cleanup_errors)
            raise

        self._batches.append(batch_artifact)
        self._timeline = proposed_timeline
        self._run_digests = proposed_run_digests
        self._next_capture_index += 1

    def _manifest(self, status: str, reasons: Sequence[str]) -> RecorderManifest:
        return RecorderManifest(
            schema_version=RECORDER_SCHEMA_VERSION,
            capture_status=status,
            reasons=tuple(reasons),
            run_id=self.run_id,
            worker_index=self.worker_index,
            world_indices=self.expected_world_indices,
            physics_substeps_per_control=self.physics_substeps_per_control,
            renderer_backend=self.expected_renderer_backend,
            capture_count=len(self._batches),
            frame_count=sum(batch.frame_count for batch in self._batches),
            batches=tuple(self._batches),
        )

    def _publish(self, status: str, reasons: Sequence[str]) -> Path:
        if self._published:
            raise RuntimeError("recorder bundle is already published")
        if self.output_dir.exists():
            raise FileExistsError(self.output_dir)
        manifest = self._manifest(status, reasons)
        _verify_indexed_files(self._staging, manifest)
        manifest_path = self._staging / "manifest.json"
        temporary_manifest = self._staging / ".manifest.json.tmp"
        with temporary_manifest.open("w", encoding="utf-8") as stream:
            json.dump(manifest.to_dict(), stream, indent=2, sort_keys=True)
            stream.write("\n")
        os.replace(temporary_manifest, manifest_path)
        _publish_directory_noreplace(self._staging, self.output_dir)
        self._published = True
        return self.output_dir / "manifest.json"

    def finalize(self) -> Path:
        self._assert_open()
        return self._publish("COMPLETE", ())

    def publish_failure(self, *, status: str, reasons: Sequence[str]) -> Path:
        if status not in {"ERROR", "INCOMPLETE"}:
            raise ValueError("failure status must be ERROR or INCOMPLETE")
        if self._published:
            raise RuntimeError("recorder bundle is already published")
        return self._publish(status, reasons)


def _safe_bundle_path(root: Path, relative_path: str) -> Path:
    if not isinstance(relative_path, str) or not relative_path:
        raise ValueError("recorder relative path must be a non-empty string")
    relative = Path(relative_path)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"unsafe recorder relative path {relative_path!r}")
    resolved_root = root.resolve()
    resolved = (root / relative).resolve()
    try:
        resolved.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError(f"recorder path escapes bundle: {relative_path!r}")
    if (root / relative).is_symlink():
        raise ValueError(f"recorder path escapes bundle through a symlink: {relative_path!r}")
    return resolved


def _verify_indexed_files(root: Path, manifest: RecorderManifest) -> None:
    expected_paths = set()
    for batch in manifest.batches:
        for relative_path, expected_digest in zip(batch.relative_paths, batch.sha256):
            if relative_path in expected_paths:
                raise ValueError(f"recorder frame indexed more than once: {relative_path}")
            path = _safe_bundle_path(root, relative_path)
            if not path.is_file():
                raise ValueError(f"recorder frame missing: {relative_path}")
            observed = _sha256_file(path)
            if observed != expected_digest:
                raise ValueError(
                    f"recorder frame sha256 mismatch for {relative_path}: "
                    f"manifest={expected_digest}, observed={observed}"
                )
            expected_paths.add(relative_path)
    frames_link = root / "frames"
    if frames_link.is_symlink():
        raise ValueError("recorder path escapes bundle through symlinked frames directory")
    frames_dir = _safe_bundle_path(root, "frames")
    if not frames_dir.is_dir():
        raise ValueError("recorder bundle must contain a frames directory")
    observed_paths = {
        str(path.relative_to(root.resolve())) for path in frames_dir.iterdir()
    }
    if observed_paths != expected_paths:
        raise ValueError(
            f"recorder frame index mismatch: missing={sorted(expected_paths - observed_paths)}, "
            f"unindexed={sorted(observed_paths - expected_paths)}"
        )


def _verify_record_contracts(root: Path, manifest: RecorderManifest) -> None:
    """Reconstruct every frame and re-check identity rather than trusting hashes."""
    timeline: dict[int, tuple] = {}
    run_digests: tuple[str, str] | None = None
    for batch in manifest.batches:
        if batch.frame_count != len(manifest.world_indices):
            raise ValueError(
                f"capture {batch.capture_index} frame_count does not match declared world set"
            )
        records = tuple(
            _record_from_npz(_safe_bundle_path(root, relative_path))
            for relative_path in batch.relative_paths
        )
        sample_boundaries = {
            (record.snapshot.frame.sample_phase, record.snapshot.frame.physics_substep)
            for record in records
        }
        if len(sample_boundaries) != 1:
            raise ValueError(
                f"capture {batch.capture_index} has mixed sample boundary values: "
                f"{sorted(sample_boundaries)!r}"
            )
        observed_worlds = tuple(
            record.snapshot.frame.world_index for record in records
        )
        if observed_worlds != manifest.world_indices:
            raise ValueError(
                f"capture {batch.capture_index} world identity mismatch: "
                f"expected={manifest.world_indices}, got={observed_worlds}"
            )
        for relative_path, record in zip(batch.relative_paths, records):
            frame = record.snapshot.frame
            expected_relative_path = (
                f"frames/c{batch.capture_index:08d}_w{frame.world_index:06d}.npz"
            )
            if relative_path != expected_relative_path:
                raise ValueError(
                    f"frame path/identity mismatch: expected={expected_relative_path!r}, "
                    f"got={relative_path!r}"
                )
            if frame.physics_substep >= manifest.physics_substeps_per_control:
                raise ValueError(
                    "physics_substep must be smaller than "
                    f"physics_substeps_per_control={manifest.physics_substeps_per_control}; "
                    f"got {frame.physics_substep}"
                )
            if record.renderer_backend != manifest.renderer_backend:
                raise ValueError(
                    f"renderer_backend mismatch: manifest={manifest.renderer_backend!r}, "
                    f"frame={record.renderer_backend!r}"
                )
            record_digests = (record.physics_release_digest, record.policy_digest)
            if run_digests is None:
                run_digests = record_digests
            else:
                for name, expected, observed in zip(
                    ("physics_release_digest", "policy_digest"),
                    run_digests,
                    record_digests,
                ):
                    if observed != expected:
                        raise ValueError(
                            f"{name} changed within one recorder bundle: "
                            f"expected={expected}, got={observed}"
                        )
            _advance_timeline(record, timeline)


def load_recorder_manifest(
    output_dir: str | Path,
    *,
    require_complete: bool = True,
) -> RecorderManifest:
    root = Path(output_dir)
    manifest_link = root / "manifest.json"
    if manifest_link.is_symlink():
        raise ValueError("recorder manifest must not be a symlink")
    manifest_path = _safe_bundle_path(root, "manifest.json")
    try:
        with manifest_path.open("r", encoding="utf-8") as stream:
            payload = json.load(stream)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot load recorder manifest {manifest_path}: {exc}") from exc
    manifest = RecorderManifest.from_dict(payload)
    _verify_indexed_files(root, manifest)
    _verify_record_contracts(root, manifest)
    if require_complete and manifest.capture_status != "COMPLETE":
        raise ValueError(
            f"recorder bundle is not COMPLETE: status={manifest.capture_status!r}, "
            f"reasons={list(manifest.reasons)!r}"
        )
    return manifest


def iter_paired_frames(
    output_dir: str | Path,
    *,
    require_complete: bool = True,
) -> Iterator[PairedFrameRecord]:
    root = Path(output_dir)
    manifest = load_recorder_manifest(root, require_complete=require_complete)
    for batch in manifest.batches:
        for relative_path in batch.relative_paths:
            yield _record_from_npz(_safe_bundle_path(root, relative_path))
