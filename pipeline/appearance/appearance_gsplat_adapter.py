#!/usr/bin/env python3
"""Pure NumPy camera boundary for a future gsplat appearance backend.

MuJoCo/OpenGL exposes camera-to-world poses with +X right, +Y up and view
direction -Z.  gsplat 1.5.3 consumes OpenCV-style world-to-camera matrices with
+X right, +Y down and view direction +Z.  The double-axis flip lives here and
nowhere else; this module imports neither torch nor gsplat and launches no GPU work.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Optional, Tuple

import numpy as np

from appearance_renderer import CAMERA_ROLES, CameraSpec, FrameStamp, RASTER_CONVENTION
from appearance_transforms import as_rigid_transform, invert_rigid_transform


GSPLAT_CAMERA_CONVENTION = "opencv_w2c"
PROJECTION_MUJOCO_FOVY = "mujoco_fovy"
PROJECTION_EXPLICIT_INTRINSICS = "explicit_intrinsics"
_PROJECTION_SOURCES = frozenset({
    PROJECTION_MUJOCO_FOVY,
    PROJECTION_EXPLICIT_INTRINSICS,
})
_T_OPENCV_OPENGL = np.diag([1.0, -1.0, -1.0, 1.0])


def _owned_readonly(value, *, shape: Tuple[int, int], name: str) -> np.ndarray:
    if np.ma.isMaskedArray(value):
        raise ValueError(f"{name} must not contain masked calibration entries")
    try:
        object_view = np.asarray(value, dtype=object)
        raw = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric array with shape {shape}") from exc
    forbidden_scalars = (bool, np.bool_, complex, np.complexfloating, str, bytes, bytearray)
    if raw.dtype.kind not in {"i", "u", "f"} or any(
        isinstance(item, forbidden_scalars) for item in object_view.flat
    ):
        raise ValueError(
            f"{name} must contain real numbers, not boolean/string/complex lookalikes"
        )
    array = np.asarray(raw, dtype=np.float64).copy()
    if array.shape != shape or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite array with shape {shape}")
    array.setflags(write=False)
    return array


def _pinhole_intrinsics(value: Any) -> np.ndarray:
    intrinsics = _owned_readonly(value, shape=(3, 3), name="K")
    if intrinsics[0, 0] <= 0.0 or intrinsics[1, 1] <= 0.0:
        raise ValueError("K must contain positive focal lengths")
    if not np.allclose(
        intrinsics,
        [
            [intrinsics[0, 0], 0.0, intrinsics[0, 2]],
            [0.0, intrinsics[1, 1], intrinsics[1, 2]],
            [0.0, 0.0, 1.0],
        ],
        atol=1e-12,
        rtol=0.0,
    ):
        raise ValueError("K must be a canonical zero-skew 3x3 pinhole matrix")
    return intrinsics


def _finite_float(name: str, value: Any) -> float:
    if np.ma.isMaskedArray(value):
        raise ValueError(f"{name} must not be a masked scalar")
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite real number") from exc
    if raw.shape != () or raw.dtype.kind not in {"i", "u", "f"}:
        raise ValueError(f"{name} must be a finite real number")
    try:
        numeric = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite real number") from exc
    if not math.isfinite(numeric):
        raise ValueError(f"{name} must be a finite real number")
    return numeric


@dataclass(frozen=True, eq=False)
class GsplatCameraInput:
    """One identity-bearing gsplat pinhole camera, still resident on the CPU."""

    frame: FrameStamp
    camera_role: str
    camera_name: str
    width: int
    height: int
    near_m: float
    far_m: float
    camera_convention: str
    raster_convention: str
    projection_source: str
    sample_age_s: float
    viewmat_world_to_camera: np.ndarray
    K: np.ndarray

    def __post_init__(self) -> None:
        if not isinstance(self.frame, FrameStamp):
            raise TypeError("frame must be a FrameStamp")
        if self.camera_role not in CAMERA_ROLES:
            raise ValueError(
                f"camera_role must be one of {sorted(CAMERA_ROLES)}; got {self.camera_role!r}"
            )
        if not isinstance(self.camera_name, str) or not self.camera_name.strip():
            raise ValueError("camera_name must be a non-empty MuJoCo camera name")
        object.__setattr__(self, "camera_name", self.camera_name.strip())
        for name in ("width", "height"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer; got {value!r}")
        near_m = _finite_float("near_m", self.near_m)
        far_m = _finite_float("far_m", self.far_m)
        if near_m <= 0.0 or far_m <= near_m:
            raise ValueError("camera clipping must satisfy 0 < near_m < far_m")
        object.__setattr__(self, "near_m", near_m)
        object.__setattr__(self, "far_m", far_m)
        sample_age_s = _finite_float("sample_age_s", self.sample_age_s)
        if sample_age_s < 0.0 or sample_age_s > self.frame.sim_time_s:
            raise ValueError(
                "sample_age_s must be non-negative and cannot exceed the frame's sim_time_s"
            )
        object.__setattr__(self, "sample_age_s", sample_age_s)
        if self.camera_convention != GSPLAT_CAMERA_CONVENTION:
            raise ValueError(
                f"camera_convention must be {GSPLAT_CAMERA_CONVENTION!r}"
            )
        if self.raster_convention != RASTER_CONVENTION:
            raise ValueError(f"raster_convention must be {RASTER_CONVENTION!r}")
        if self.projection_source not in _PROJECTION_SOURCES:
            raise ValueError(
                f"projection_source must be one of {sorted(_PROJECTION_SOURCES)}"
            )
        object.__setattr__(
            self,
            "viewmat_world_to_camera",
            as_rigid_transform(
                _owned_readonly(
                    self.viewmat_world_to_camera,
                    shape=(4, 4),
                    name="viewmat_world_to_camera",
                ),
                name="viewmat_world_to_camera",
            ),
        )
        object.__setattr__(self, "K", _pinhole_intrinsics(self.K))


def camera_spec_to_gsplat(
    camera: CameraSpec,
    *,
    projection_source: str,
    explicit_K: Optional[Any] = None,
) -> GsplatCameraInput:
    """Convert one validated MuJoCo/OpenGL c2w camera without guessing its projection."""
    if not isinstance(camera, CameraSpec):
        raise TypeError("camera must be a CameraSpec")
    if projection_source not in _PROJECTION_SOURCES:
        raise ValueError(
            f"projection_source must be one of {sorted(_PROJECTION_SOURCES)}"
        )

    T_camera_world_opengl = invert_rigid_transform(
        camera.T_world_camera,
        name="T_world_camera",
        result_name="T_camera_world_opengl",
    )
    viewmat = as_rigid_transform(
        _T_OPENCV_OPENGL @ T_camera_world_opengl,
        name="T_camera_world_opencv",
    )
    if projection_source == PROJECTION_MUJOCO_FOVY:
        if explicit_K is not None:
            raise ValueError("explicit_K is forbidden when projection_source='mujoco_fovy'")
        focal = 0.5 * camera.height / math.tan(
            math.radians(camera.vertical_fov_degrees) * 0.5
        )
        K = np.array([
            [focal, 0.0, camera.width * 0.5],
            [0.0, focal, camera.height * 0.5],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
    else:
        if explicit_K is None:
            raise ValueError(
                "explicit_K is required when projection_source='explicit_intrinsics'"
            )
        K = _pinhole_intrinsics(explicit_K)
    return GsplatCameraInput(
        frame=camera.frame,
        camera_role=camera.camera_role,
        camera_name=camera.camera_name,
        width=camera.width,
        height=camera.height,
        near_m=camera.near_m,
        far_m=camera.far_m,
        camera_convention=GSPLAT_CAMERA_CONVENTION,
        raster_convention=camera.raster_convention,
        projection_source=projection_source,
        sample_age_s=camera.sample_age_s,
        viewmat_world_to_camera=viewmat,
        K=K,
    )
