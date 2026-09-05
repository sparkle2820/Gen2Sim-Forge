#!/usr/bin/env python3
"""Public contract tests for appearance rendering without a GPU backend.

The fake is deliberately observable and deterministic, but it is not a Gaussian
splat renderer.  Its only job is to pin identity, time, camera, artifact, and
physics-isolation semantics before any backend can allocate a device.
"""
from __future__ import annotations

import copy
from dataclasses import replace
import hashlib
import os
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
from appearance_renderer import (  # noqa: E402
    AppearanceRenderer,
    AppearanceInstancePose,
    CameraSpec,
    CpuFakeAppearanceRenderer,
    FrameStamp,
    PhysicsContact,
    PhysicsSnapshot,
    RASTER_CONVENTION,
    RenderedAppearance,
)


def _manifest(artifact_path, *, qa_status: str = "PASS") -> AppearanceAssetManifest:
    artifact_path.write_bytes(b"fake renderer artifact")
    reasons = [] if qa_status == "PASS" else ["appearance gate did not pass"]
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
        "point_count": 1024,
        "sh_degree": 3,
        "storage_format": "ply",
        "length_unit": "m",
        "T_object_splat": np.eye(4).tolist(),
        "camera_convention": CAMERA_CONVENTION,
        "training_view_manifest_sha256": "d" * 64,
        "qa_status": qa_status,
        "qa_reasons": reasons,
        "qa_report_sha256": "e" * 64,
    })


def _stamp() -> FrameStamp:
    return FrameStamp(
        world_index=3,
        task_slot=7,
        state_id="libero_goal/0/init/11",
        episode_index=2,
        control_step=5,
        physics_substep=4,
        sim_time_s=0.258,
        sample_phase="post_physics_substep",
    )


def _snapshot(frame: FrameStamp) -> PhysicsSnapshot:
    return PhysicsSnapshot(
        frame=frame,
        qpos=(0.1, 0.2, 0.3),
        qvel=(-0.1, 0.0),
        instance_poses=(
            AppearanceInstancePose("mug_instance_0", "b" * 16, np.eye(4)),
        ),
        contacts=(PhysicsContact(4, 9, -0.001, 2.5),),
        reward=0.25,
        predicate_vector=(False, True),
    )


def _camera(frame: FrameStamp, *, role: str = "main") -> CameraSpec:
    return CameraSpec(
        frame=frame,
        camera_role=role,
        camera_name="agentview" if role == "main" else "robot0_eye_in_hand",
        width=8,
        height=6,
        vertical_fov_degrees=45.0,
        near_m=0.01,
        far_m=10.0,
        T_world_camera=np.eye(4),
        camera_convention=CAMERA_CONVENTION,
        raster_convention=RASTER_CONVENTION,
        sample_age_s=0.0,
    )


def test_cpu_fake_renderer_is_a_typed_identity_preserving_physics_isolation_probe(tmp_path):
    """The first P0 tracer crosses the full interface without exposing a live env.

    Inputs use mutable NumPy arrays on purpose.  Construction must detach and
    freeze them, render must leave every physics field unchanged, and the output
    must preserve the exact frame/camera/artifact identities.
    """
    artifact = tmp_path / "mug.splat.ply"
    manifest = _manifest(artifact)
    qpos = np.array([0.1, 0.2, 0.3], dtype=np.float64)
    qvel = np.array([-0.1, 0.0], dtype=np.float64)
    snapshot = PhysicsSnapshot(
        frame=_stamp(),
        qpos=qpos,
        qvel=qvel,
        instance_poses=(
            AppearanceInstancePose("mug_instance_0", manifest.base_key, np.eye(4)),
        ),
        contacts=(PhysicsContact(4, 9, -0.001, 2.5),),
        reward=0.25,
        predicate_vector=(False, True),
    )
    camera = _camera(_stamp())
    before = copy.deepcopy(snapshot)
    renderer = CpuFakeAppearanceRenderer(lambda uri: artifact)

    assert isinstance(renderer, AppearanceRenderer)
    rendered = renderer.render(snapshot, camera, manifest)

    assert snapshot == before
    assert snapshot.qpos == (0.1, 0.2, 0.3)
    assert snapshot.qvel == (-0.1, 0.0)
    assert rendered.frame == snapshot.frame
    assert rendered.camera == camera
    assert rendered.renderer_backend == "cpu_fake"
    assert rendered.manifest_sha256 == manifest.content_sha256()
    assert rendered.rgb.shape == (6, 8, 3)
    assert rendered.rgb.dtype == np.uint8
    assert not rendered.rgb.flags.writeable
    assert int(rendered.rgb[0, 1, 0]) == int(rendered.rgb[0, 0, 0]) + 1
    assert int(rendered.rgb[1, 0, 1]) == int(rendered.rgb[0, 0, 1]) + 1

    qpos[:] = 99.0
    qvel[:] = 99.0
    assert snapshot.qpos == (0.1, 0.2, 0.3)
    assert snapshot.qvel == (-0.1, 0.0)


def test_frame_stamp_refuses_the_ambiguous_bare_post_step_phase():
    """A bare step cannot distinguish control time from a physics substep."""
    with pytest.raises(ValueError, match="sample_phase"):
        FrameStamp(
            world_index=0,
            task_slot=0,
            state_id="state/0",
            episode_index=0,
            control_step=0,
            physics_substep=0,
            sim_time_s=0.0,
            sample_phase="post_step",
        )


def test_rendered_appearance_rejects_rgb_shape_that_disagrees_with_camera():
    """Identity-bearing output must retain enough camera data to verify its raster."""
    camera = _camera(_stamp())
    with pytest.raises(ValueError, match="camera.*shape"):
        RenderedAppearance(
            frame=_stamp(),
            camera=camera,
            renderer_backend="cpu_fake",
            manifest_sha256="a" * 64,
            rgb=np.zeros((1, 1, 3), dtype=np.uint8),
        )


def test_fake_pixels_distinguish_full_frame_identity_and_keep_old_output_owned(tmp_path):
    """Task/episode/time mixups and backend-buffer aliasing must be visible to tests."""
    artifact = tmp_path / "mug.splat.ply"
    manifest = _manifest(artifact)
    renderer = CpuFakeAppearanceRenderer(lambda uri: artifact)
    first_stamp = _stamp()
    second_stamp = replace(first_stamp, task_slot=8)

    first = renderer.render(_snapshot(first_stamp), _camera(first_stamp), manifest)
    first_bytes = first.rgb.tobytes()
    second = renderer.render(_snapshot(second_stamp), _camera(second_stamp), manifest)

    assert first_bytes != second.rgb.tobytes()
    assert first.rgb.tobytes() == first_bytes


@pytest.mark.parametrize("qpos", [(True,), ("1.0",)])
def test_physics_snapshot_refuses_boolean_or_string_lookalikes(qpos):
    """JSON-like lookalikes must not silently become physical coordinates."""
    with pytest.raises(ValueError, match="qpos"):
        PhysicsSnapshot(
            frame=_stamp(),
            qpos=qpos,
            qvel=(0.0,),
            instance_poses=(),
            contacts=(),
            reward=0.0,
            predicate_vector=(),
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        pytest.param("world_index", 4, id="world"),
        pytest.param("task_slot", 8, id="task"),
        pytest.param("state_id", "other/state", id="state"),
        pytest.param("episode_index", 3, id="episode"),
        pytest.param("control_step", 6, id="control"),
        pytest.param("physics_substep", 5, id="substep"),
        pytest.param("sim_time_s", 0.260, id="time"),
        pytest.param("sample_phase", "pre_physics_substep", id="phase"),
    ],
)
def test_renderer_refuses_camera_from_any_different_frame_identity(tmp_path, field, value):
    """No amount of positional batch alignment can repair a mismatched sample."""
    artifact = tmp_path / "mug.splat.ply"
    manifest = _manifest(artifact)
    snapshot = _snapshot(_stamp())
    wrong_camera = _camera(replace(_stamp(), **{field: value}))
    renderer = CpuFakeAppearanceRenderer(lambda uri: artifact)

    with pytest.raises(ValueError, match="exact same sample"):
        renderer.render(snapshot, wrong_camera, manifest)


def test_main_and_wrist_share_the_contract_but_keep_role_and_camera_identity(tmp_path):
    """Both VLA cameras use one convention without collapsing their actual names."""
    artifact = tmp_path / "mug.splat.ply"
    manifest = _manifest(artifact)
    snapshot = _snapshot(_stamp())
    renderer = CpuFakeAppearanceRenderer(lambda uri: artifact)

    main = renderer.render(snapshot, _camera(_stamp(), role="main"), manifest)
    wrist = renderer.render(snapshot, _camera(_stamp(), role="wrist"), manifest)

    assert main.camera.camera_role == "main"
    assert main.camera.camera_name == "agentview"
    assert wrist.camera.camera_role == "wrist"
    assert wrist.camera.camera_name == "robot0_eye_in_hand"
    assert main.rgb.tobytes() != wrist.rgb.tobytes()


@pytest.mark.parametrize("qa_status", ["ERROR", "INCOMPLETE"])
def test_fake_refuses_non_pass_before_artifact_io(tmp_path, qa_status):
    """A retained failure record is auditable but never renderable."""
    artifact = tmp_path / f"{qa_status.lower()}.ply"
    manifest = _manifest(artifact, qa_status=qa_status)
    renderer = CpuFakeAppearanceRenderer(
        lambda uri: pytest.fail("non-PASS must be rejected before artifact IO")
    )

    with pytest.raises(ValueError, match=qa_status):
        renderer.render(_snapshot(_stamp()), _camera(_stamp()), manifest)


def test_fake_refuses_artifact_replaced_after_manifest_creation(tmp_path):
    """The fake exercises the same consumption-time byte gate as a real backend."""
    artifact = tmp_path / "mug.splat.ply"
    manifest = _manifest(artifact)
    artifact.write_bytes(b"replacement bytes")
    renderer = CpuFakeAppearanceRenderer(lambda uri: artifact)

    with pytest.raises(ValueError, match="artifact_sha256"):
        renderer.render(_snapshot(_stamp()), _camera(_stamp()), manifest)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        pytest.param("camera_role", "overhead", "camera_role", id="unknown-role"),
        pytest.param("camera_name", "", "camera_name", id="blank-name"),
        pytest.param("width", True, "width", id="boolean-width"),
        pytest.param("height", 0, "height", id="zero-height"),
        pytest.param("vertical_fov_degrees", "45", "vertical_fov", id="string-fov"),
        pytest.param("vertical_fov_degrees", 180.0, "vertical_fov", id="invalid-fov"),
        pytest.param("near_m", 0.0, "camera clipping", id="zero-near"),
        pytest.param("far_m", 0.005, "camera clipping", id="far-before-near"),
        pytest.param("camera_convention", "opencv_c2w", "camera_convention", id="axes"),
        pytest.param("raster_convention", "bottom_left_hwc_uint8", "raster", id="raster"),
        pytest.param("sample_age_s", -0.1, "sample_age", id="negative-age"),
        pytest.param("sample_age_s", 1.0, "sample_age", id="age-after-time"),
    ],
)
def test_camera_spec_refuses_ambiguous_or_nonphysical_values(field, value, message):
    """Camera calibration and sampling age are fail-closed renderer inputs."""
    with pytest.raises(ValueError, match=message):
        replace(_camera(_stamp()), **{field: value})


@pytest.mark.parametrize(
    "bad_transform",
    [
        pytest.param(np.diag([2.0, 1.0, 1.0, 1.0]), id="scale"),
        pytest.param(np.diag([-1.0, 1.0, 1.0, 1.0]), id="reflection"),
    ],
)
def test_camera_spec_refuses_nonrigid_or_reflected_pose(bad_transform):
    """A renderer may transform appearance, but never rescale or mirror physics."""
    with pytest.raises(ValueError, match="T_world_camera"):
        replace(_camera(_stamp()), T_world_camera=bad_transform)


def test_mujoco_opengl_camera_basis_has_literal_right_up_and_view_axes():
    """A proper double-axis flip is still SE(3), so literal axes pin wrong-flip behavior."""
    camera = _camera(_stamp())
    T_world_camera = np.asarray(camera.T_world_camera)

    world_right = T_world_camera @ np.array([1.0, 0.0, 0.0, 0.0])
    world_up = T_world_camera @ np.array([0.0, 1.0, 0.0, 0.0])
    world_view = T_world_camera @ np.array([0.0, 0.0, -1.0, 0.0])

    np.testing.assert_array_equal(world_right, [1.0, 0.0, 0.0, 0.0])
    np.testing.assert_array_equal(world_up, [0.0, 1.0, 0.0, 0.0])
    np.testing.assert_array_equal(world_view, [0.0, 0.0, -1.0, 0.0])


@pytest.mark.parametrize(
    ("field", "value"),
    [
        pytest.param("world_index", True, id="boolean-world"),
        pytest.param("task_slot", -1, id="negative-task"),
        pytest.param("state_id", "", id="blank-state"),
        pytest.param("sim_time_s", "0.1", id="string-time"),
        pytest.param("sim_time_s", float("nan"), id="nonfinite-time"),
        pytest.param("sample_phase", "post_control_step", id="unfrozen-phase"),
    ],
)
def test_frame_stamp_refuses_unscoped_or_nonfinite_identity(field, value):
    """World/time identity is data, not a best-effort label filled after rendering."""
    with pytest.raises(ValueError, match=field):
        replace(_stamp(), **{field: value})


def test_instance_binding_and_contact_contracts_fail_closed():
    """Instance/base identity and detached contact facts cannot be inferred later."""
    with pytest.raises(ValueError, match="instance_key"):
        AppearanceInstancePose("", "b" * 16, np.eye(4))
    with pytest.raises(ValueError, match="T_world_base"):
        AppearanceInstancePose("mug/0", "b" * 16, np.diag([-1.0, 1.0, 1.0, 1.0]))
    with pytest.raises(ValueError, match="geom_a"):
        PhysicsContact(True, 1, 0.0)
    with pytest.raises(ValueError, match="normal_force"):
        PhysicsContact(0, 1, 0.0, -1.0)

    pose = AppearanceInstancePose("mug/0", "b" * 16, np.eye(4))
    with pytest.raises(ValueError, match="unique instance_key"):
        PhysicsSnapshot(
            frame=_stamp(),
            qpos=(0.0,),
            qvel=(0.0,),
            instance_poses=(pose, pose),
            contacts=(),
            reward=0.0,
            predicate_vector=(),
        )


def test_rendered_appearance_owns_input_pixels():
    """A backend buffer reused for the next frame must not mutate prior evidence."""
    pixels = np.zeros((6, 8, 3), dtype=np.uint8)
    rendered = RenderedAppearance(
        frame=_stamp(),
        camera=_camera(_stamp()),
        renderer_backend="cpu_fake",
        manifest_sha256="a" * 64,
        rgb=pixels,
    )

    pixels[:] = 255
    assert not np.any(rendered.rgb)
    assert not rendered.rgb.flags.writeable


@pytest.mark.parametrize(
    "instance_poses",
    [
        pytest.param((), id="missing-instance"),
        pytest.param(
            (AppearanceInstancePose("other/0", "f" * 16, np.eye(4)),),
            id="wrong-base",
        ),
    ],
)
def test_renderer_requires_manifest_base_to_exist_in_the_exact_physics_snapshot(
    tmp_path, instance_poses
):
    """A manifest cannot render against an unrelated or absent physics instance."""
    artifact = tmp_path / "mug.splat.ply"
    manifest = _manifest(artifact)
    snapshot = replace(_snapshot(_stamp()), instance_poses=instance_poses)
    renderer = CpuFakeAppearanceRenderer(
        lambda uri: pytest.fail("base binding must fail before artifact IO")
    )

    with pytest.raises(ValueError, match="base_key"):
        renderer.render(snapshot, _camera(_stamp()), manifest)
