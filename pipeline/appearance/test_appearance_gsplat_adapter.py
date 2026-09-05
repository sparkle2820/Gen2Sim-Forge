#!/usr/bin/env python3
"""CPU oracle tests for the one MuJoCo/OpenGL -> gsplat camera boundary.

These tests do not import torch or launch CUDA.  They pin the double-axis flip,
world-to-camera direction, pixel-center intrinsics, and owned-array contract that
the later GPU renderer must consume unchanged.
"""
from __future__ import annotations

from dataclasses import replace
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _modpath import setup as _modpath_setup; _modpath_setup()
from appearance_gsplat_adapter import (  # noqa: E402
    GSPLAT_CAMERA_CONVENTION,
    PROJECTION_EXPLICIT_INTRINSICS,
    PROJECTION_MUJOCO_FOVY,
    camera_spec_to_gsplat,
)
from appearance_manifest import CAMERA_CONVENTION  # noqa: E402
from appearance_renderer import CameraSpec, FrameStamp, RASTER_CONVENTION  # noqa: E402


def _stamp() -> FrameStamp:
    return FrameStamp(
        world_index=0,
        task_slot=3,
        state_id="libero_object/3/init/0",
        episode_index=0,
        control_step=0,
        physics_substep=24,
        sim_time_s=0.05,
        sample_phase="post_physics_substep",
    )


def _camera(T_world_camera=None, **changes) -> CameraSpec:
    camera = CameraSpec(
        frame=_stamp(),
        camera_role="main",
        camera_name="agentview",
        width=8,
        height=6,
        vertical_fov_degrees=90.0,
        near_m=0.01,
        far_m=10.0,
        T_world_camera=np.eye(4) if T_world_camera is None else T_world_camera,
        camera_convention=CAMERA_CONVENTION,
        raster_convention=RASTER_CONVENTION,
        sample_age_s=0.0,
    )
    return replace(camera, **changes) if changes else camera


def test_identity_mujoco_camera_maps_literal_axes_into_gsplat_opencv_camera():
    """Right stays right, world up becomes image up, and OpenGL -Z becomes +Z."""
    converted = camera_spec_to_gsplat(
        _camera(), projection_source=PROJECTION_MUJOCO_FOVY
    )

    assert converted.camera_convention == GSPLAT_CAMERA_CONVENTION
    np.testing.assert_array_equal(
        converted.viewmat_world_to_camera,
        np.diag([1.0, -1.0, -1.0, 1.0]),
    )
    np.testing.assert_array_equal(
        converted.viewmat_world_to_camera @ np.array([1.0, 0.0, -2.0, 1.0]),
        [1.0, 0.0, 2.0, 1.0],
    )
    np.testing.assert_array_equal(
        converted.viewmat_world_to_camera @ np.array([0.0, 1.0, -2.0, 1.0]),
        [0.0, -1.0, 2.0, 1.0],
    )
    assert np.linalg.det(converted.viewmat_world_to_camera[:3, :3]) == 1.0


def test_camera_conversion_round_trips_a_nontrivial_world_pose():
    """The adapter uses F @ inverse(c2w), not a guessed transpose or sign."""
    T_world_camera = np.array([
        [0.0, -1.0, 0.0, 1.0],
        [1.0, 0.0, 0.0, 2.0],
        [0.0, 0.0, 1.0, 3.0],
        [0.0, 0.0, 0.0, 1.0],
    ])

    converted = camera_spec_to_gsplat(
        _camera(T_world_camera), projection_source=PROJECTION_MUJOCO_FOVY
    )
    recovered = (
        np.linalg.inv(converted.viewmat_world_to_camera)
        @ np.diag([1.0, -1.0, -1.0, 1.0])
    )

    np.testing.assert_allclose(recovered, T_world_camera, atol=1e-12, rtol=0.0)


def test_vertical_fov_becomes_square_pixel_intrinsics_with_centered_principal_point():
    """For an 8x6 90-degree vertical FOV, fx=fy=3 and (cx,cy)=(4,3)."""
    converted = camera_spec_to_gsplat(
        _camera(), projection_source=PROJECTION_MUJOCO_FOVY
    )

    np.testing.assert_allclose(
        converted.K,
        [[3.0, 0.0, 4.0], [0.0, 3.0, 3.0], [0.0, 0.0, 1.0]],
        atol=1e-12,
        rtol=0.0,
    )
    assert converted.width == 8
    assert converted.height == 6
    assert converted.near_m == 0.01
    assert converted.far_m == 10.0


def test_projection_source_is_mandatory_instead_of_silently_assuming_fovy():
    """A caller must state whether MuJoCo fovy or explicit intrinsics are authoritative."""
    with pytest.raises(TypeError, match="projection_source"):
        camera_spec_to_gsplat(_camera())


def test_explicit_pixel_intrinsics_are_preserved_instead_of_recomputed_from_fovy():
    """An anisotropic, off-centre camera must retain its authoritative pixel K."""
    explicit_K = np.array([
        [100.0, 0.0, 3.25],
        [0.0, 120.0, 2.75],
        [0.0, 0.0, 1.0],
    ])

    converted = camera_spec_to_gsplat(
        _camera(),
        projection_source=PROJECTION_EXPLICIT_INTRINSICS,
        explicit_K=explicit_K,
    )

    assert converted.projection_source == PROJECTION_EXPLICIT_INTRINSICS
    np.testing.assert_array_equal(converted.K, explicit_K)
    assert converted.K.flags.owndata
    assert not converted.K.flags.writeable


def test_adapter_preserves_source_identity_and_owns_numeric_outputs():
    """GPU batching may copy these arrays but cannot lose which exact camera they describe."""
    camera_matrix = np.eye(4)
    camera = _camera(camera_matrix, sample_age_s=0.025)
    converted = camera_spec_to_gsplat(
        camera, projection_source=PROJECTION_MUJOCO_FOVY
    )
    before_viewmat = converted.viewmat_world_to_camera.copy()
    before_K = converted.K.copy()

    camera_matrix[:3, 3] = 99.0

    assert converted.frame == _stamp()
    assert converted.camera_role == "main"
    assert converted.camera_name == "agentview"
    assert converted.sample_age_s == 0.025
    assert converted.raster_convention == RASTER_CONVENTION
    assert converted.projection_source == PROJECTION_MUJOCO_FOVY
    np.testing.assert_array_equal(converted.viewmat_world_to_camera, before_viewmat)
    np.testing.assert_array_equal(converted.K, before_K)
    assert not converted.viewmat_world_to_camera.flags.writeable
    assert not converted.K.flags.writeable


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"camera_role": ""}, "camera_role"),
        ({"camera_name": "  "}, "camera_name"),
        ({"width": 0}, "width"),
        ({"height": True}, "height"),
        ({"near_m": "0.01"}, "near_m"),
        ({"near_m": 2.0, "far_m": 1.0}, "camera clipping"),
        ({"sample_age_s": "0.0"}, "sample_age_s"),
        ({"sample_age_s": 0.1}, "sample_age_s"),
    ],
)
def test_public_gsplat_camera_value_rejects_invalid_identity_and_calibration(changes, message):
    """Direct construction cannot bypass the invariants guaranteed by the factory."""
    converted = camera_spec_to_gsplat(
        _camera(), projection_source=PROJECTION_MUJOCO_FOVY
    )

    with pytest.raises(ValueError, match=message):
        replace(converted, **changes)


@pytest.mark.parametrize("field", ["K", "viewmat_world_to_camera"])
def test_public_gsplat_camera_value_rejects_boolean_matrix_lookalikes(field):
    """Boolean calibration arrays must not become plausible floats through NumPy coercion."""
    converted = camera_spec_to_gsplat(
        _camera(), projection_source=PROJECTION_MUJOCO_FOVY
    )

    with pytest.raises(ValueError, match=field):
        replace(converted, **{field: np.eye(3 if field == "K" else 4, dtype=bool)})


@pytest.mark.parametrize("field", ["K", "viewmat_world_to_camera"])
def test_public_gsplat_camera_value_rejects_booleans_hidden_in_mixed_numeric_lists(field):
    """NumPy dtype promotion must not erase boolean provenance before validation."""
    converted = camera_spec_to_gsplat(
        _camera(), projection_source=PROJECTION_MUJOCO_FOVY
    )
    size = 3 if field == "K" else 4
    lookalike = [[True if row == col else 0 for col in range(size)] for row in range(size)]
    if field == "K":
        lookalike[0][2] = 4
        lookalike[1][2] = 3

    with pytest.raises(ValueError, match=field):
        replace(converted, **{field: lookalike})


@pytest.mark.parametrize("field", ["K", "viewmat_world_to_camera"])
def test_public_gsplat_camera_value_rejects_complex_matrices_instead_of_losing_imaginary_parts(field):
    """Complex calibration is invalid even when its real projection looks canonical."""
    converted = camera_spec_to_gsplat(
        _camera(), projection_source=PROJECTION_MUJOCO_FOVY
    )
    lookalike = getattr(converted, field).astype(np.complex128)
    lookalike[0, 0] += 3j

    with pytest.raises(ValueError, match=field):
        replace(converted, **{field: lookalike})


def test_public_gsplat_camera_value_rejects_complex_scalar_instead_of_losing_imaginary_part():
    """A complex clipping distance cannot be accepted through float coercion."""
    converted = camera_spec_to_gsplat(
        _camera(), projection_source=PROJECTION_MUJOCO_FOVY
    )

    with pytest.raises(ValueError, match="near_m"):
        replace(converted, near_m=np.complex128(0.01 + 3j))


@pytest.mark.parametrize("field", ["K", "viewmat_world_to_camera"])
@pytest.mark.parametrize("dtype", ["datetime64[D]", "timedelta64[D]"])
def test_public_gsplat_camera_value_rejects_temporal_dtypes_that_cast_to_float(field, dtype):
    """Calendar and duration integers are not camera calibration measurements."""
    converted = camera_spec_to_gsplat(
        _camera(), projection_source=PROJECTION_MUJOCO_FOVY
    )
    lookalike = getattr(converted, field).astype(np.int64).astype(dtype)

    with pytest.raises(ValueError, match=field):
        replace(converted, **{field: lookalike})


@pytest.mark.parametrize("field", ["K", "viewmat_world_to_camera"])
def test_public_gsplat_camera_value_rejects_masked_calibration_instead_of_dropping_mask(field):
    """Missing matrix entries cannot become their hidden backing values through coercion."""
    converted = camera_spec_to_gsplat(
        _camera(), projection_source=PROJECTION_MUJOCO_FOVY
    )
    lookalike = np.ma.array(
        getattr(converted, field),
        mask=np.ones_like(getattr(converted, field), dtype=bool),
    )

    with pytest.raises(ValueError, match=field):
        replace(converted, **{field: lookalike})


@pytest.mark.parametrize("value", [np.datetime64("1970-01-01"), np.timedelta64(1, "D")])
def test_public_gsplat_camera_value_rejects_nonreal_temporal_scalars(value):
    """Temporal scalar dtypes are never valid clipping distances."""
    converted = camera_spec_to_gsplat(
        _camera(), projection_source=PROJECTION_MUJOCO_FOVY
    )

    with pytest.raises(ValueError, match="near_m"):
        replace(converted, near_m=value)


@pytest.mark.parametrize(
    ("field", "backing_value"),
    [("near_m", 0.01), ("far_m", 10.0), ("sample_age_s", 0.0)],
)
def test_public_gsplat_camera_value_rejects_masked_scalars_instead_of_using_backing_value(
    field, backing_value
):
    """A hidden scalar is missing calibration, even when its backing value looks valid."""
    converted = camera_spec_to_gsplat(
        _camera(), projection_source=PROJECTION_MUJOCO_FOVY
    )

    with pytest.raises(ValueError, match=field):
        replace(converted, **{field: np.ma.array(backing_value, mask=True)})
