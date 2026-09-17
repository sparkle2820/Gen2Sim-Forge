#!/usr/bin/env python3
"""A capture of a scene where more than one asset has a rendering face.

This is the gap `w2g-20260914T020000Z-ba35294-real-scene/decision.md` section 5
recorded and could not close: schema 1 gave each camera one
``RenderedAppearance`` and one ``manifest_sha256``, so a two-asset scene did
not fit, and W2g recorded the grasp target's layer while leaving the composite
out rather than labelling a composite with one asset's digest.

What these tests hold to:

  * several layers per camera, each named and each carrying its own digest;
  * the composite the policy consumed is recorded too, and is refused on write
    when it is missing -- the layers are the inputs, not the frame;
  * both cameras of a record describe the same scene, in the same compositing
    order, with the same digest per asset;
  * ``appearance`` and ``appearance_manifest_digest``, which meant something
    when a camera had one layer, refuse to answer instead of guessing;
  * schema 1 bundles still read back, with what schema 1 actually knew and no
    more.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _modpath import setup as _modpath_setup  # noqa: E402

_modpath_setup()

from appearance_recorder import (  # noqa: E402
    RECORDER_SCHEMA_VERSION,
    V1_LAYER_KEY,
    AppearanceLayer,
    PairedCameraRecord,
    PairedFrameRecord,
    PairedRolloutRecorder,
    iter_paired_frames,
    load_recorder_manifest,
)
from appearance_renderer import (  # noqa: E402
    CAMERA_CONVENTION,
    RASTER_CONVENTION,
    AppearanceInstancePose,
    CameraSpec,
    FrameStamp,
    PhysicsSnapshot,
    RenderedAppearance,
)
NEWLINE = chr(10)
H, W = 4, 5
TWO = {"A04": "a" * 64, "A07": "b" * 64}


def _stamp(world_index: int = 0, control_step: int = 0) -> FrameStamp:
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


def _camera(frame: FrameStamp, role: str) -> CameraSpec:
    return CameraSpec(
        frame=frame, camera_role=role,
        camera_name="agentview" if role == "main" else "robot0_eye_in_hand",
        width=W, height=H, vertical_fov_degrees=45.0, near_m=0.01, far_m=10.0,
        T_world_camera=np.eye(4), camera_convention=CAMERA_CONVENTION,
        raster_convention=RASTER_CONVENTION, sample_age_s=0.0)


def _snapshot(frame: FrameStamp, keys) -> PhysicsSnapshot:
    return PhysicsSnapshot(
        frame=frame,
        qpos=(frame.world_index + 0.1, 0.2),
        qvel=(0.0,),
        instance_poses=tuple(
            AppearanceInstancePose(f"{key}/{frame.world_index}", key, np.eye(4))
            for key in keys),
        contacts=(),
        reward=0.0,
        predicate_vector=(False,),
    )


def _layer(camera: CameraSpec, key: str, fill: int) -> AppearanceLayer:
    return AppearanceLayer(
        key=key,
        appearance=RenderedAppearance(
            frame=camera.frame, camera=camera, renderer_backend="cpu_fake",
            manifest_sha256=TWO[key],
            rgb=np.full((H, W, 3), fill, dtype=np.uint8)))


def _camera_record(frame, role, keys=("A04", "A07"), composite=True, offset=0):
    camera = _camera(frame, role)
    layers = tuple(_layer(camera, key, 10 * i + offset) for i, key in enumerate(keys))
    native = np.full((H, W, 3), 200 + offset, dtype=np.uint8)
    comp = np.maximum.reduce([native] + [layer.appearance.rgb for layer in layers])
    return PairedCameraRecord(
        camera=camera, native_rgb=native, appearance_layers=layers,
        composite_rgb=comp if composite else None)


def _record(world_index=0, keys=("A04", "A07"), composite=True) -> PairedFrameRecord:
    frame = _stamp(world_index)
    return PairedFrameRecord(
        snapshot=_snapshot(frame, keys),
        cameras=(_camera_record(frame, "main", keys, composite, 0),
                 _camera_record(frame, "wrist", keys, composite, 1)),
        physics_release_digest="f" * 64, policy_digest="9" * 64)


# --------------------------------------------------------------- structure --
def test_a_camera_carries_one_layer_per_asset_each_with_its_own_digest():
    record = _record()
    for camera in record.cameras:
        assert camera.layer_keys == ("A04", "A07")
    assert record.appearance_manifest_digests == TWO
    assert record.layer_keys == ("A04", "A07")


def test_the_single_layer_accessors_refuse_instead_of_picking_one():
    """Every caller of these was written when a camera had one appearance;
    handing back the first layer would let that code keep running while
    describing the wrong asset."""
    record = _record()
    with pytest.raises(ValueError, match="A04, A07"):
        record.cameras[0].appearance
    with pytest.raises(ValueError, match="appearance_manifest_digests"):
        record.appearance_manifest_digest


def test_one_layer_still_answers_the_single_layer_accessors():
    record = _record(keys=("A04",))
    assert record.appearance_manifest_digest == TWO["A04"]
    assert record.cameras[0].appearance.manifest_sha256 == TWO["A04"]


def test_a_camera_needs_at_least_one_layer():
    frame = _stamp()
    with pytest.raises(ValueError, match="at least one appearance layer"):
        PairedCameraRecord(camera=_camera(frame, "main"),
                           native_rgb=np.zeros((H, W, 3), dtype=np.uint8),
                           appearance_layers=(),
                           composite_rgb=np.zeros((H, W, 3), dtype=np.uint8))


def test_layer_keys_must_be_distinct():
    frame = _stamp()
    camera = _camera(frame, "main")
    with pytest.raises(ValueError, match="distinct"):
        PairedCameraRecord(
            camera=camera, native_rgb=np.zeros((H, W, 3), dtype=np.uint8),
            appearance_layers=(_layer(camera, "A04", 1), _layer(camera, "A04", 2)),
            composite_rgb=np.zeros((H, W, 3), dtype=np.uint8))


# ------------------------------------------------- the two cameras agree ----
def test_cameras_carrying_different_assets_are_refused():
    frame = _stamp()
    with pytest.raises(ValueError, match="different appearance layers"):
        PairedFrameRecord(
            snapshot=_snapshot(frame, ("A04", "A07")),
            cameras=(_camera_record(frame, "main", ("A04", "A07")),
                     _camera_record(frame, "wrist", ("A04",))),
            physics_release_digest="f" * 64, policy_digest="9" * 64)


def test_the_compositing_order_is_part_of_what_must_agree():
    """Order decides what occludes what, so two cameras compositing the same
    assets in different orders are not describing one scene."""
    frame = _stamp()
    with pytest.raises(ValueError, match="different appearance layers"):
        PairedFrameRecord(
            snapshot=_snapshot(frame, ("A04", "A07")),
            cameras=(_camera_record(frame, "main", ("A04", "A07")),
                     _camera_record(frame, "wrist", ("A07", "A04"))),
            physics_release_digest="f" * 64, policy_digest="9" * 64)


def test_one_asset_with_two_digests_across_cameras_is_refused():
    frame = _stamp()
    main = _camera_record(frame, "main")
    wrist_camera = _camera(frame, "wrist")
    tampered = AppearanceLayer(
        key="A07",
        appearance=RenderedAppearance(
            frame=wrist_camera.frame, camera=wrist_camera,
            renderer_backend="cpu_fake", manifest_sha256="c" * 64,
            rgb=np.zeros((H, W, 3), dtype=np.uint8)))
    wrist = PairedCameraRecord(
        camera=wrist_camera, native_rgb=np.zeros((H, W, 3), dtype=np.uint8),
        appearance_layers=(_layer(wrist_camera, "A04", 0), tampered),
        composite_rgb=np.zeros((H, W, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="different manifest digests"):
        PairedFrameRecord(snapshot=_snapshot(frame, ("A04", "A07")),
                          cameras=(main, wrist),
                          physics_release_digest="f" * 64, policy_digest="9" * 64)


def test_a_backend_that_differs_between_layers_is_refused():
    frame = _stamp()
    camera = _camera(frame, "main")
    other = AppearanceLayer(
        key="A07",
        appearance=RenderedAppearance(
            frame=frame, camera=camera, renderer_backend="gsplat_cuda",
            manifest_sha256=TWO["A07"], rgb=np.zeros((H, W, 3), dtype=np.uint8)))
    main = PairedCameraRecord(
        camera=camera, native_rgb=np.zeros((H, W, 3), dtype=np.uint8),
        appearance_layers=(_layer(camera, "A04", 0), other),
        composite_rgb=np.zeros((H, W, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="renderer_backend"):
        PairedFrameRecord(snapshot=_snapshot(frame, ("A04", "A07")),
                          cameras=(main, _camera_record(frame, "wrist")),
                          physics_release_digest="f" * 64, policy_digest="9" * 64)


# --------------------------------------------------------- round trip ------
def _write(tmp_path, record) -> Path:
    out = tmp_path / "capture"
    recorder = PairedRolloutRecorder(
        output_dir=out, run_id="layers", worker_index=0,
        expected_world_indices=(0,), physics_substeps_per_control=25)
    recorder.record_batch(capture_index=0, records=(record,))
    recorder.finalize()
    return out


def test_a_two_layer_capture_round_trips_with_every_layer_and_the_composite(tmp_path):
    written = _record()
    out = _write(tmp_path, written)
    manifest = load_recorder_manifest(out)
    frames = list(iter_paired_frames(out))
    assert manifest.schema_version == RECORDER_SCHEMA_VERSION
    assert len(frames) == 1
    back = frames[0]
    assert back.layer_keys == ("A04", "A07")
    assert back.appearance_manifest_digests == TWO
    for camera_back, camera_written in zip(back.cameras, written.cameras):
        assert camera_back.composite_rgb is not None
        np.testing.assert_array_equal(camera_back.composite_rgb,
                                      camera_written.composite_rgb)
        for layer_back, layer_written in zip(camera_back.appearance_layers,
                                             camera_written.appearance_layers):
            assert layer_back.key == layer_written.key
            np.testing.assert_array_equal(layer_back.appearance.rgb,
                                          layer_written.appearance.rgb)


def test_the_composite_is_not_one_of_the_layers(tmp_path):
    """The whole point: the frame the policy consumed is recorded as itself,
    not represented by whichever layer happened to be written."""
    out = _write(tmp_path, _record())
    frames = list(iter_paired_frames(out))
    camera = frames[0].cameras[0]
    for layer in camera.appearance_layers:
        assert not np.array_equal(camera.composite_rgb, layer.appearance.rgb)


def test_writing_without_a_composite_is_refused(tmp_path):
    with pytest.raises(ValueError, match="composite_rgb"):
        _write(tmp_path, _record(composite=False))


def _rehash(out: Path, frame_path: Path) -> dict:
    """Keep the bundle's byte index consistent after editing a frame, so the
    test exercises the schema check and not the digest check."""
    manifest_path = out / "manifest.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    relative = str(frame_path.relative_to(out))
    digest = hashlib.sha256(frame_path.read_bytes()).hexdigest()
    for batch in payload["batches"]:
        for index, candidate in enumerate(batch["relative_paths"]):
            if candidate == relative:
                batch["sha256"][index] = digest
    _write_manifest(manifest_path, payload)
    return payload


def _write_manifest(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + NEWLINE,
                    encoding="utf-8")


def test_a_frame_with_an_extra_array_is_refused(tmp_path):
    out = _write(tmp_path, _record())
    frame_path = next((out / "frames").glob("*.npz"))
    with np.load(frame_path, allow_pickle=False) as archive:
        arrays = {name: np.asarray(archive[name]).copy() for name in archive.files}
    arrays["appearance_rgb_main_l2"] = np.zeros((H, W, 3), dtype=np.uint8)
    with frame_path.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    _rehash(out, frame_path)
    with pytest.raises(ValueError, match="keys mismatch"):
        list(iter_paired_frames(out))


# ------------------------------------------------------------ schema 1 -----
def test_a_schema_1_bundle_reads_back_as_one_unnamed_layer_without_a_composite(tmp_path):
    """Archived captures stay readable, and say only what schema 1 knew: one
    layer, no asset key of its own, and no composite -- because schema 1 did not
    record one and inventing it from the layer would fabricate the one thing the
    policy actually saw."""
    out = _write(tmp_path, _record(keys=("A04",)))
    frame_path = next((out / "frames").glob("*.npz"))
    with np.load(frame_path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    metadata = json.loads(bytes(arrays["metadata_json_utf8"]).decode("utf-8"))
    del metadata["schema_version"]
    for camera in metadata["cameras"]:
        layer = camera.pop("appearance_layers")[0]
        camera.pop("has_composite")
        camera["appearance"] = {"renderer_backend": layer["renderer_backend"],
                                "manifest_sha256": layer["manifest_sha256"]}
    v1 = {name: value for name, value in arrays.items()
          if not name.startswith("composite_rgb_")}
    for role in ("main", "wrist"):
        v1[f"appearance_rgb_{role}"] = v1.pop(f"appearance_rgb_{role}_l0")
    v1["metadata_json_utf8"] = np.frombuffer(
        json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode("utf-8"),
        dtype=np.uint8)
    with frame_path.open("wb") as stream:
        np.savez_compressed(stream, **v1)
    payload = _rehash(out, frame_path)
    payload["schema_version"] = 1
    _write_manifest(out / "manifest.json", payload)

    manifest = load_recorder_manifest(out)
    frames = list(iter_paired_frames(out))
    assert manifest.schema_version == 1
    back = frames[0]
    assert back.layer_keys == (V1_LAYER_KEY,)
    assert back.appearance_manifest_digest == TWO["A04"]
    for camera in back.cameras:
        assert camera.composite_rgb is None
