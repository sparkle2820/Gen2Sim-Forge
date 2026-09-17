#!/usr/bin/env python3
"""CPU-only paired recorder contracts for explicit world/time attribution.

P0 records a minimal, synchronous main/wrist capture.  It does not claim the
full P3 rollout schema, policy success, appearance quality, or GPU integration.
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _modpath import setup as _modpath_setup; _modpath_setup()
from appearance_manifest import (  # noqa: E402
    APPEARANCE_MANIFEST_SCHEMA_VERSION,
    CAMERA_CONVENTION,
    AppearanceAssetManifest,
)
from appearance_recorder import (  # noqa: E402
    AppearanceLayer,
    PairedCameraRecord,
    PairedFrameRecord,
    PairedRolloutRecorder,
    iter_paired_frames,
    load_recorder_manifest,
)
import appearance_recorder as recorder_module  # noqa: E402
from appearance_renderer import (  # noqa: E402
    AppearanceInstancePose,
    CameraSpec,
    CpuFakeAppearanceRenderer,
    FrameStamp,
    PhysicsContact,
    PhysicsSnapshot,
    RASTER_CONVENTION,
    RenderedAppearance,
)


def _appearance_manifest(artifact_path) -> AppearanceAssetManifest:
    artifact_path.write_bytes(b"recorder fake artifact")
    return AppearanceAssetManifest.from_dict({
        "schema_version": APPEARANCE_MANIFEST_SCHEMA_VERSION,
        "base_key": "b" * 16,
        "kind": "gaussian_splat",
        "artifact_uri": "artifact://mug.splat.ply",
        "artifact_sha256": hashlib.sha256(artifact_path.read_bytes()).hexdigest(),
        "producer": "gsplat",
        "producer_version": "1.5.3",
        "config_sha256": "c" * 64,
        "source": "paired_rgbd_capture",
        "license": "CC-BY-4.0",
        "redistribution": "allowed_with_attribution",
        "point_count": 128,
        "sh_degree": 3,
        "storage_format": "ply",
        "length_unit": "m",
        "T_object_splat": np.eye(4).tolist(),
        "camera_convention": CAMERA_CONVENTION,
        "training_view_manifest_sha256": "d" * 64,
        "qa_status": "PASS",
        "qa_reasons": [],
        "qa_report_sha256": "e" * 64,
    })


def _stamp(world_index: int, *, control_step: int = 0) -> FrameStamp:
    return FrameStamp(
        world_index=world_index,
        task_slot=world_index + 10,
        state_id=f"libero_goal/{world_index}/init/4",
        episode_index=0,
        control_step=control_step,
        physics_substep=24,
        sim_time_s=0.05 * (control_step + 1),
        sample_phase="post_physics_substep",
    )


def _snapshot(frame: FrameStamp, base_key: str) -> PhysicsSnapshot:
    return PhysicsSnapshot(
        frame=frame,
        qpos=(frame.world_index + 0.1, 0.2),
        qvel=(0.0,),
        instance_poses=(
            AppearanceInstancePose(
                f"mug/{frame.world_index}", base_key, np.eye(4)
            ),
        ),
        contacts=(PhysicsContact(1, 2, -0.001),),
        reward=0.0,
        predicate_vector=(False,),
    )


def _camera(frame: FrameStamp, role: str) -> CameraSpec:
    return CameraSpec(
        frame=frame,
        camera_role=role,
        camera_name="agentview" if role == "main" else "robot0_eye_in_hand",
        width=5,
        height=4,
        vertical_fov_degrees=45.0,
        near_m=0.01,
        far_m=10.0,
        T_world_camera=np.eye(4),
        camera_convention=CAMERA_CONVENTION,
        raster_convention=RASTER_CONVENTION,
        sample_age_s=0.0,
    )


def _paired_record(world_index, manifest, renderer, *, frame=None):
    frame = _stamp(world_index) if frame is None else frame
    snapshot = _snapshot(frame, manifest.base_key)
    camera_records = []
    native_inputs = []
    for camera_offset, role in enumerate(("wrist", "main")):
        camera = _camera(frame, role)
        native = np.full(
            (camera.height, camera.width, 3),
            20 * world_index + camera_offset,
            dtype=np.uint8,
        )
        native_inputs.append(native)
        appearance = renderer.render(snapshot, camera, manifest)
        # One layer, so every test below still measures what it was written to
        # measure; the composite is the layer over the native frame, which is
        # what a single-asset capture's composite actually is.
        composite = np.maximum(native, appearance.rgb)
        camera_records.append(PairedCameraRecord(
            camera=camera,
            native_rgb=native,
            appearance_layers=(AppearanceLayer(key=manifest.base_key,
                                               appearance=appearance),),
            composite_rgb=composite,
        ))
    return (
        PairedFrameRecord(
            snapshot=snapshot,
            cameras=tuple(camera_records),
            physics_release_digest="f" * 64,
            policy_digest="9" * 64,
        ),
        native_inputs,
    )


def _rewrite_frame_metadata_and_rehash(output_dir: Path, frame_path: Path, mutate) -> None:
    """Model an attacker who can rewrite both a frame and its recorded digest."""
    with np.load(frame_path, allow_pickle=False) as archive:
        arrays = {name: np.asarray(archive[name]).copy() for name in archive.files}
    metadata = json.loads(arrays["metadata_json_utf8"].tobytes().decode("utf-8"))
    mutate(metadata)
    arrays["metadata_json_utf8"] = np.frombuffer(
        json.dumps(
            metadata,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8"),
        dtype=np.uint8,
    )
    with frame_path.open("wb") as stream:
        np.savez_compressed(stream, **arrays)

    manifest_path = output_dir / "manifest.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    relative_path = str(frame_path.relative_to(output_dir))
    replacement_digest = hashlib.sha256(frame_path.read_bytes()).hexdigest()
    for batch in payload["batches"]:
        for index, candidate in enumerate(batch["relative_paths"]):
            if candidate == relative_path:
                batch["sha256"][index] = replacement_digest
    manifest_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _rewrite_frame_arrays_and_rehash(output_dir: Path, frame_path: Path, mutate) -> None:
    """Rewrite one NPZ array and keep the outer byte-index internally consistent."""
    with np.load(frame_path, allow_pickle=False) as archive:
        arrays = {name: np.asarray(archive[name]).copy() for name in archive.files}
    mutate(arrays)
    with frame_path.open("wb") as stream:
        np.savez_compressed(stream, **arrays)

    manifest_path = output_dir / "manifest.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    relative_path = str(frame_path.relative_to(output_dir))
    replacement_digest = hashlib.sha256(frame_path.read_bytes()).hexdigest()
    for batch in payload["batches"]:
        for index, candidate in enumerate(batch["relative_paths"]):
            if candidate == relative_path:
                batch["sha256"][index] = replacement_digest
    manifest_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def test_two_world_batch_round_trips_by_identity_and_publishes_atomically(tmp_path):
    """Input order cannot become attribution, and incomplete staging stays hidden."""
    artifact = tmp_path / "mug.splat.ply"
    manifest = _appearance_manifest(artifact)
    renderer = CpuFakeAppearanceRenderer(lambda uri: artifact)
    world_0, native_0 = _paired_record(0, manifest, renderer)
    world_1, native_1 = _paired_record(1, manifest, renderer)
    output_dir = tmp_path / "capture-worker-3"
    recorder = PairedRolloutRecorder(
        output_dir,
        run_id="p0-local-red-green",
        worker_index=3,
        expected_world_indices=(0, 1),
        physics_substeps_per_control=25,
        expected_renderer_backend="cpu_fake",
    )

    recorder.record_batch(capture_index=0, records=(world_1, world_0))
    assert not output_dir.exists()
    for native in native_0 + native_1:
        native[:] = 255

    manifest_path = recorder.finalize()
    assert manifest_path == output_dir / "manifest.json"
    loaded_manifest = load_recorder_manifest(output_dir)
    loaded_frames = list(iter_paired_frames(output_dir))

    assert loaded_manifest.capture_status == "COMPLETE"
    assert loaded_manifest.worker_index == 3
    assert loaded_manifest.world_indices == (0, 1)
    assert loaded_manifest.capture_count == 1
    assert loaded_manifest.frame_count == 2
    assert [record.snapshot.frame.world_index for record in loaded_frames] == [0, 1]
    assert [camera.camera.camera_role for camera in loaded_frames[0].cameras] == [
        "main", "wrist"
    ]
    assert all(
        camera.appearance.frame == record.snapshot.frame
        for record in loaded_frames
        for camera in record.cameras
    )
    assert not np.any(loaded_frames[0].cameras[0].native_rgb == 255)
    assert loaded_frames[0].snapshot.instance_poses == world_0.snapshot.instance_poses
    assert loaded_frames[0].snapshot.contacts == world_0.snapshot.contacts
    assert loaded_frames[0].snapshot.reward == world_0.snapshot.reward
    assert loaded_frames[0].snapshot.predicate_vector == world_0.snapshot.predicate_vector
    assert loaded_frames[0].physics_release_digest == "f" * 64
    assert loaded_frames[0].policy_digest == "9" * 64


@pytest.mark.parametrize("invalid_worlds", [(0,), (0, 0), (0, 2)])
def test_batch_requires_each_expected_world_exactly_once_without_advancing_on_error(
    tmp_path, invalid_worlds
):
    """Missing, duplicate, or unknown worlds cannot be repaired from input position."""
    artifact = tmp_path / "mug.splat.ply"
    manifest = _appearance_manifest(artifact)
    renderer = CpuFakeAppearanceRenderer(lambda uri: artifact)
    records = {
        world: _paired_record(world, manifest, renderer)[0]
        for world in set(invalid_worlds) | {0, 1, 2}
    }
    output_dir = tmp_path / "capture"
    recorder = PairedRolloutRecorder(
        output_dir,
        run_id="world-set-test",
        worker_index=0,
        expected_world_indices=(0, 1),
        physics_substeps_per_control=25,
    )

    with pytest.raises(ValueError, match="world"):
        recorder.record_batch(
            capture_index=0,
            records=tuple(records[world] for world in invalid_worlds),
        )
    assert not output_dir.exists()

    recorder.record_batch(
        capture_index=0,
        records=(records[1], records[0]),
    )
    recorder.finalize()
    assert load_recorder_manifest(output_dir).frame_count == 2


def test_camera_pair_rejects_cross_world_or_cross_time_appearance():
    """Call order cannot pair native camera t with appearance camera t+1."""
    native_camera = _camera(_stamp(0), "main")
    wrong_frame = _stamp(1)
    wrong_camera = _camera(wrong_frame, "main")
    wrong_appearance = RenderedAppearance(
        frame=wrong_frame,
        camera=wrong_camera,
        renderer_backend="cpu_fake",
        manifest_sha256="a" * 64,
        rgb=np.zeros((4, 5, 3), dtype=np.uint8),
    )

    with pytest.raises(ValueError, match="frame stamps"):
        PairedCameraRecord(
            camera=native_camera,
            native_rgb=np.zeros((4, 5, 3), dtype=np.uint8),
            appearance_layers=(AppearanceLayer(key="A01", appearance=wrong_appearance),),
            composite_rgb=np.zeros((4, 5, 3), dtype=np.uint8),
        )


@pytest.mark.parametrize(
    ("change", "message"),
    [
        pytest.param({"control_step": 0}, "strictly advance", id="same-step"),
        pytest.param(
            {"control_step": 1, "sim_time_s": 0.04},
            "sim_time_s",
            id="time-backwards",
        ),
        pytest.param(
            {"control_step": 1, "sim_time_s": 0.10, "state_id": "drifted"},
            "state_id",
            id="state-drift",
        ),
    ],
)
def test_timeline_rejects_noncausal_or_drifting_frame_without_consuming_capture_index(
    tmp_path, change, message
):
    """A rejected capture leaves the same explicit capture index available for retry."""
    artifact = tmp_path / "mug.splat.ply"
    manifest = _appearance_manifest(artifact)
    renderer = CpuFakeAppearanceRenderer(lambda uri: artifact)
    recorder = PairedRolloutRecorder(
        tmp_path / "capture",
        run_id="timeline-test",
        worker_index=0,
        expected_world_indices=(0, 1),
        physics_substeps_per_control=25,
    )
    first = tuple(_paired_record(world, manifest, renderer)[0] for world in (0, 1))
    recorder.record_batch(capture_index=0, records=first)

    invalid = []
    for world in (0, 1):
        frame = replace(_stamp(world), **change)
        invalid.append(_paired_record(world, manifest, renderer, frame=frame)[0])
    with pytest.raises(ValueError, match=message):
        recorder.record_batch(capture_index=1, records=invalid)

    valid = []
    for world in (0, 1):
        frame = replace(_stamp(world), control_step=1, sim_time_s=0.10)
        valid.append(_paired_record(world, manifest, renderer, frame=frame)[0])
    recorder.record_batch(capture_index=1, records=valid)
    recorder.finalize()
    assert load_recorder_manifest(tmp_path / "capture").capture_count == 2


def test_failure_bundle_is_auditable_but_default_reader_refuses_it(tmp_path):
    """INCOMPLETE is a published diagnostic state, never a synonym for success."""
    output_dir = tmp_path / "incomplete"
    recorder = PairedRolloutRecorder(
        output_dir,
        run_id="failure-test",
        worker_index=2,
        expected_world_indices=(0,),
        physics_substeps_per_control=25,
    )

    recorder.publish_failure(
        status="INCOMPLETE",
        reasons=("camera capture stopped before the first complete batch",),
    )

    with pytest.raises(ValueError, match="not COMPLETE"):
        load_recorder_manifest(output_dir)
    diagnostic = load_recorder_manifest(output_dir, require_complete=False)
    assert diagnostic.capture_status == "INCOMPLETE"
    assert diagnostic.frame_count == 0
    assert list(iter_paired_frames(output_dir, require_complete=False)) == []


def test_complete_reader_refuses_frame_bytes_changed_after_publish(tmp_path):
    """A present filename is insufficient when the recorded bytes changed."""
    artifact = tmp_path / "mug.splat.ply"
    manifest = _appearance_manifest(artifact)
    renderer = CpuFakeAppearanceRenderer(lambda uri: artifact)
    output_dir = tmp_path / "capture"
    recorder = PairedRolloutRecorder(
        output_dir,
        run_id="tamper-test",
        worker_index=0,
        expected_world_indices=(0,),
        physics_substeps_per_control=25,
    )
    record = _paired_record(0, manifest, renderer)[0]
    recorder.record_batch(capture_index=0, records=(record,))
    recorder.finalize()
    frame_path = next((output_dir / "frames").glob("*.npz"))
    frame_path.write_bytes(frame_path.read_bytes() + b"tampered")

    with pytest.raises(ValueError, match="sha256"):
        load_recorder_manifest(output_dir)


def test_default_reader_revalidates_world_identity_after_valid_rehash(tmp_path):
    """A matching hash cannot make internally consistent wrong-world data admissible."""
    artifact = tmp_path / "mug.splat.ply"
    manifest = _appearance_manifest(artifact)
    renderer = CpuFakeAppearanceRenderer(lambda uri: artifact)
    output_dir = tmp_path / "capture"
    recorder = PairedRolloutRecorder(
        output_dir,
        run_id="semantic-tamper-test",
        worker_index=0,
        expected_world_indices=(0, 1),
        physics_substeps_per_control=25,
    )
    recorder.record_batch(
        capture_index=0,
        records=tuple(_paired_record(world, manifest, renderer)[0] for world in (0, 1)),
    )
    recorder.finalize()
    world_0_path = output_dir / "frames" / "c00000000_w000000.npz"

    def duplicate_world_one(metadata):
        metadata["snapshot"]["frame"]["world_index"] = 1
        for camera in metadata["cameras"]:
            camera["camera"]["frame"]["world_index"] = 1

    _rewrite_frame_metadata_and_rehash(output_dir, world_0_path, duplicate_world_one)

    with pytest.raises(ValueError, match="world|identity"):
        load_recorder_manifest(output_dir)


def test_reader_refuses_frame_path_that_escapes_through_symlinked_directory(tmp_path):
    """An indexed relative path must stay below the physical bundle root."""
    artifact = tmp_path / "mug.splat.ply"
    manifest = _appearance_manifest(artifact)
    renderer = CpuFakeAppearanceRenderer(lambda uri: artifact)
    output_dir = tmp_path / "capture"
    recorder = PairedRolloutRecorder(
        output_dir,
        run_id="symlink-test",
        worker_index=0,
        expected_world_indices=(0,),
        physics_substeps_per_control=25,
    )
    recorder.record_batch(
        capture_index=0,
        records=(_paired_record(0, manifest, renderer)[0],),
    )
    recorder.finalize()
    escaped_frames = tmp_path / "escaped-frames"
    shutil.move(str(output_dir / "frames"), escaped_frames)
    (output_dir / "frames").symlink_to(escaped_frames, target_is_directory=True)

    with pytest.raises(ValueError, match="escapes bundle"):
        load_recorder_manifest(output_dir)


def test_recorder_refuses_physics_substep_outside_declared_control_interval(tmp_path):
    """The stored substep unit must agree with the worker's declared 25-substep contract."""
    artifact = tmp_path / "mug.splat.ply"
    manifest = _appearance_manifest(artifact)
    renderer = CpuFakeAppearanceRenderer(lambda uri: artifact)
    recorder = PairedRolloutRecorder(
        tmp_path / "capture",
        run_id="substep-bound-test",
        worker_index=0,
        expected_world_indices=(0,),
        physics_substeps_per_control=25,
    )
    invalid_frame = replace(_stamp(0), physics_substep=25)
    invalid_record = _paired_record(0, manifest, renderer, frame=invalid_frame)[0]

    with pytest.raises(ValueError, match="physics_substep"):
        recorder.record_batch(capture_index=0, records=(invalid_record,))


def test_failed_batch_rolls_back_before_publishing_error_bundle(tmp_path, monkeypatch):
    """A partial per-world rename cannot poison the auditable ERROR publication."""
    artifact = tmp_path / "mug.splat.ply"
    manifest = _appearance_manifest(artifact)
    renderer = CpuFakeAppearanceRenderer(lambda uri: artifact)
    output_dir = tmp_path / "capture"
    recorder = PairedRolloutRecorder(
        output_dir,
        run_id="write-failure-test",
        worker_index=0,
        expected_world_indices=(0, 1),
        physics_substeps_per_control=25,
    )
    records = tuple(_paired_record(world, manifest, renderer)[0] for world in (0, 1))
    real_replace = recorder_module.os.replace
    npz_replaces = 0

    def fail_second_frame_replace(source, destination):
        nonlocal npz_replaces
        if str(destination).endswith(".npz"):
            npz_replaces += 1
            if npz_replaces == 2:
                raise OSError("injected second-frame publish failure")
        return real_replace(source, destination)

    monkeypatch.setattr(recorder_module.os, "replace", fail_second_frame_replace)
    with pytest.raises(OSError, match="injected"):
        recorder.record_batch(capture_index=0, records=records)
    monkeypatch.setattr(recorder_module.os, "replace", real_replace)

    recorder.publish_failure(status="ERROR", reasons=("injected write failure",))
    diagnostic = load_recorder_manifest(output_dir, require_complete=False)
    assert diagnostic.capture_status == "ERROR"
    assert diagnostic.capture_count == 0
    assert diagnostic.frame_count == 0


@pytest.mark.parametrize("digest_field", ["physics_release_digest", "policy_digest"])
def test_writer_refuses_mixed_run_level_release_digests(tmp_path, digest_field):
    """One worker bundle cannot silently mix physics releases or policy checkpoints."""
    artifact = tmp_path / "mug.splat.ply"
    manifest = _appearance_manifest(artifact)
    renderer = CpuFakeAppearanceRenderer(lambda uri: artifact)
    recorder = PairedRolloutRecorder(
        tmp_path / "capture",
        run_id="release-consistency-test",
        worker_index=0,
        expected_world_indices=(0, 1),
        physics_substeps_per_control=25,
    )
    world_0 = _paired_record(0, manifest, renderer)[0]
    world_1 = replace(
        _paired_record(1, manifest, renderer)[0],
        **{digest_field: "8" * 64},
    )

    with pytest.raises(ValueError, match=digest_field):
        recorder.record_batch(capture_index=0, records=(world_0, world_1))


def test_default_reader_revalidates_release_digest_consistency_after_rehash(tmp_path):
    """Rehashing cannot turn a mixed-checkpoint capture into one coherent run."""
    artifact = tmp_path / "mug.splat.ply"
    manifest = _appearance_manifest(artifact)
    renderer = CpuFakeAppearanceRenderer(lambda uri: artifact)
    output_dir = tmp_path / "capture"
    recorder = PairedRolloutRecorder(
        output_dir,
        run_id="release-tamper-test",
        worker_index=0,
        expected_world_indices=(0, 1),
        physics_substeps_per_control=25,
    )
    recorder.record_batch(
        capture_index=0,
        records=tuple(_paired_record(world, manifest, renderer)[0] for world in (0, 1)),
    )
    recorder.finalize()
    world_1_path = output_dir / "frames" / "c00000000_w000001.npz"
    _rewrite_frame_metadata_and_rehash(
        output_dir,
        world_1_path,
        lambda metadata: metadata.__setitem__("policy_digest", "8" * 64),
    )

    with pytest.raises(ValueError, match="policy_digest"):
        load_recorder_manifest(output_dir)


def test_writer_requires_one_sample_boundary_for_every_world_in_a_batch(tmp_path):
    """A vector capture cannot mix pre- and post-physics samples across sibling worlds."""
    artifact = tmp_path / "mug.splat.ply"
    manifest = _appearance_manifest(artifact)
    renderer = CpuFakeAppearanceRenderer(lambda uri: artifact)
    recorder = PairedRolloutRecorder(
        tmp_path / "capture",
        run_id="batch-boundary-test",
        worker_index=0,
        expected_world_indices=(0, 1),
        physics_substeps_per_control=25,
    )
    world_0 = _paired_record(0, manifest, renderer)[0]
    pre_step_frame = replace(_stamp(1), sample_phase="pre_physics_substep")
    world_1 = _paired_record(1, manifest, renderer, frame=pre_step_frame)[0]

    with pytest.raises(ValueError, match="sample boundary"):
        recorder.record_batch(capture_index=0, records=(world_0, world_1))


def test_reader_revalidates_batch_sample_boundary_after_rehash(tmp_path):
    """A forged digest cannot hide a sibling-world phase mismatch."""
    artifact = tmp_path / "mug.splat.ply"
    manifest = _appearance_manifest(artifact)
    renderer = CpuFakeAppearanceRenderer(lambda uri: artifact)
    output_dir = tmp_path / "capture"
    recorder = PairedRolloutRecorder(
        output_dir,
        run_id="boundary-tamper-test",
        worker_index=0,
        expected_world_indices=(0, 1),
        physics_substeps_per_control=25,
    )
    recorder.record_batch(
        capture_index=0,
        records=tuple(_paired_record(world, manifest, renderer)[0] for world in (0, 1)),
    )
    recorder.finalize()
    world_1_path = output_dir / "frames" / "c00000000_w000001.npz"

    def change_phase(metadata):
        metadata["snapshot"]["frame"]["sample_phase"] = "pre_physics_substep"
        for camera in metadata["cameras"]:
            camera["camera"]["frame"]["sample_phase"] = "pre_physics_substep"

    _rewrite_frame_metadata_and_rehash(output_dir, world_1_path, change_phase)

    with pytest.raises(ValueError, match="sample boundary"):
        load_recorder_manifest(output_dir)


def test_reader_refuses_unknown_per_frame_metadata_after_valid_rehash(tmp_path):
    """Unknown recorder fields fail closed instead of becoming ignored pseudo-evidence."""
    artifact = tmp_path / "mug.splat.ply"
    manifest = _appearance_manifest(artifact)
    renderer = CpuFakeAppearanceRenderer(lambda uri: artifact)
    output_dir = tmp_path / "capture"
    recorder = PairedRolloutRecorder(
        output_dir,
        run_id="unknown-metadata-test",
        worker_index=0,
        expected_world_indices=(0,),
        physics_substeps_per_control=25,
    )
    recorder.record_batch(
        capture_index=0,
        records=(_paired_record(0, manifest, renderer)[0],),
    )
    recorder.finalize()
    frame_path = output_dir / "frames" / "c00000000_w000000.npz"
    _rewrite_frame_metadata_and_rehash(
        output_dir,
        frame_path,
        lambda metadata: metadata.__setitem__("ignored_world_identity", 99),
    )

    with pytest.raises(ValueError, match="unknown.*metadata|metadata.*unknown"):
        load_recorder_manifest(output_dir)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        pytest.param(
            lambda arrays: arrays.__setitem__(
                "metadata_json_utf8", arrays["metadata_json_utf8"].astype(np.int16)
            ),
            "metadata_json_utf8.*uint8",
            id="metadata-dtype",
        ),
        pytest.param(
            lambda arrays: arrays.__setitem__(
                "metadata_json_utf8", arrays["metadata_json_utf8"].reshape(1, -1)
            ),
            "metadata_json_utf8.*one-dimensional",
            id="metadata-rank",
        ),
        pytest.param(
            lambda arrays: arrays.__setitem__("qpos", arrays["qpos"].astype(np.int32)),
            "qpos.*float64",
            id="qpos-dtype",
        ),
        pytest.param(
            lambda arrays: arrays.__setitem__("qvel", arrays["qvel"].reshape(1, -1)),
            "qvel.*one-dimensional",
            id="qvel-rank",
        ),
    ],
)
def test_reader_refuses_noncanonical_npz_array_schema_after_valid_rehash(
    tmp_path, mutate, message
):
    """The hash authenticates bytes; the reader must still understand their exact schema."""
    artifact = tmp_path / "mug.splat.ply"
    manifest = _appearance_manifest(artifact)
    renderer = CpuFakeAppearanceRenderer(lambda uri: artifact)
    output_dir = tmp_path / "capture"
    recorder = PairedRolloutRecorder(
        output_dir,
        run_id="npz-schema-test",
        worker_index=0,
        expected_world_indices=(0,),
        physics_substeps_per_control=25,
    )
    recorder.record_batch(
        capture_index=0,
        records=(_paired_record(0, manifest, renderer)[0],),
    )
    recorder.finalize()
    frame_path = output_dir / "frames" / "c00000000_w000000.npz"
    _rewrite_frame_arrays_and_rehash(output_dir, frame_path, mutate)

    with pytest.raises(ValueError, match=message):
        load_recorder_manifest(output_dir)


def test_reader_refuses_manifest_symlink_even_when_target_bytes_are_valid(tmp_path):
    """A published bundle is self-contained; its authority file cannot live elsewhere."""
    artifact = tmp_path / "mug.splat.ply"
    manifest = _appearance_manifest(artifact)
    renderer = CpuFakeAppearanceRenderer(lambda uri: artifact)
    output_dir = tmp_path / "capture"
    recorder = PairedRolloutRecorder(
        output_dir,
        run_id="manifest-symlink-test",
        worker_index=0,
        expected_world_indices=(0,),
        physics_substeps_per_control=25,
    )
    recorder.record_batch(
        capture_index=0,
        records=(_paired_record(0, manifest, renderer)[0],),
    )
    recorder.finalize()
    external_manifest = tmp_path / "external-manifest.json"
    shutil.move(str(output_dir / "manifest.json"), external_manifest)
    (output_dir / "manifest.json").symlink_to(external_manifest)

    with pytest.raises(ValueError, match="manifest.*symlink"):
        load_recorder_manifest(output_dir)


def test_atomic_publish_never_replaces_racing_empty_destination(tmp_path, monkeypatch):
    """No-overwrite remains true if a destination appears after the first exists check."""
    artifact = tmp_path / "mug.splat.ply"
    manifest = _appearance_manifest(artifact)
    renderer = CpuFakeAppearanceRenderer(lambda uri: artifact)
    output_dir = tmp_path / "capture"
    recorder = PairedRolloutRecorder(
        output_dir,
        run_id="publish-race-test",
        worker_index=0,
        expected_world_indices=(0,),
        physics_substeps_per_control=25,
    )
    recorder.record_batch(
        capture_index=0,
        records=(_paired_record(0, manifest, renderer)[0],),
    )
    real_replace = recorder_module.os.replace
    racing_inode = None

    def create_destination_after_manifest_publish(source, destination):
        nonlocal racing_inode
        result = real_replace(source, destination)
        if Path(destination).name == "manifest.json":
            output_dir.mkdir()
            racing_inode = output_dir.stat().st_ino
        return result

    monkeypatch.setattr(recorder_module.os, "replace", create_destination_after_manifest_publish)
    with pytest.raises(FileExistsError):
        recorder.finalize()

    assert racing_inode is not None
    assert output_dir.is_dir()
    assert output_dir.stat().st_ino == racing_inode
    assert list(output_dir.iterdir()) == []
