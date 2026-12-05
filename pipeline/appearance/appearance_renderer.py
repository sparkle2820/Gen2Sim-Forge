#!/usr/bin/env python3
"""Backend-neutral appearance rendering contract and CPU-only fake.

The renderer receives detached values, never a simulator or environment.  That
structural boundary makes ``step``/``reset`` unavailable and keeps MuJoCo/MJWarp
authoritative for physics, reward, predicates, depth, and contacts.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Optional, Protocol, Tuple, runtime_checkable

import numpy as np

from appearance_manifest import CAMERA_CONVENTION, AppearanceAssetManifest
from appearance_transforms import as_rigid_transform


CAMERA_ROLES = frozenset({"main", "wrist"})
RASTER_CONVENTION = "top_left_hwc_uint8"
SAMPLE_PHASES = frozenset({
    "post_reset",
    "pre_physics_substep",
    "post_physics_substep",
})


def _nonnegative_int(name: str, value: int) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer; got {value!r}")
    return value


def _finite_float(name: str, value: float) -> float:
    if isinstance(value, (bool, np.bool_, str)):
        raise ValueError(f"{name} must be a finite number, not {type(value).__name__}")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite; got {value!r}")
    return number


def _finite_tuple(name: str, values) -> Tuple[float, ...]:
    try:
        raw = tuple(values)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite numeric sequence") from exc
    if any(isinstance(value, (bool, np.bool_, str)) for value in raw):
        raise ValueError(f"{name} must contain numbers, not boolean/string lookalikes")
    try:
        result = tuple(float(value) for value in raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite numeric sequence") from exc
    if not result or not all(math.isfinite(value) for value in result):
        raise ValueError(f"{name} must be a non-empty finite numeric sequence")
    return result


def _rigid_tuple(name: str, value) -> Tuple[Tuple[float, float, float, float], ...]:
    matrix = as_rigid_transform(value, name=name)
    return tuple(tuple(float(element) for element in row) for row in matrix)


@dataclass(frozen=True)
class FrameStamp:
    """Identity and sampling time shared by state, camera, render, and recorder."""

    world_index: int
    task_slot: int
    state_id: str
    episode_index: int
    control_step: int
    physics_substep: int
    sim_time_s: float
    sample_phase: str

    def __post_init__(self) -> None:
        for name in (
            "world_index", "task_slot", "episode_index", "control_step", "physics_substep"
        ):
            _nonnegative_int(name, getattr(self, name))
        if not isinstance(self.state_id, str) or not self.state_id.strip():
            raise ValueError("state_id must be a non-empty caller-supplied string")
        object.__setattr__(self, "state_id", self.state_id.strip())
        sim_time_s = _finite_float("sim_time_s", self.sim_time_s)
        if sim_time_s < 0.0:
            raise ValueError("sim_time_s must be non-negative")
        object.__setattr__(self, "sim_time_s", sim_time_s)
        if self.sample_phase not in SAMPLE_PHASES:
            raise ValueError(
                f"sample_phase must be one of {sorted(SAMPLE_PHASES)}; "
                f"got {self.sample_phase!r}"
            )


@dataclass(frozen=True)
class AppearanceInstancePose:
    """Bind one scene instance and physics base to its world pose."""

    instance_key: str
    base_key: str
    T_world_base: Tuple[Tuple[float, float, float, float], ...]

    def __post_init__(self) -> None:
        for name in ("instance_key", "base_key"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
            object.__setattr__(self, name, value.strip())
        object.__setattr__(
            self,
            "T_world_base",
            _rigid_tuple(f"T_world_base[{self.instance_key}]", self.T_world_base),
        )


@dataclass(frozen=True)
class PhysicsContact:
    """Detached contact fact; penetration distance may be negative."""

    geom_a: int
    geom_b: int
    distance_m: float
    normal_force_n: Optional[float] = None

    def __post_init__(self) -> None:
        _nonnegative_int("geom_a", self.geom_a)
        _nonnegative_int("geom_b", self.geom_b)
        object.__setattr__(self, "distance_m", _finite_float("distance_m", self.distance_m))
        if self.normal_force_n is not None:
            force = _finite_float("normal_force_n", self.normal_force_n)
            if force < 0.0:
                raise ValueError("normal_force_n must be non-negative")
            object.__setattr__(self, "normal_force_n", force)


@dataclass(frozen=True)
class PhysicsSnapshot:
    """Detached immutable physics facts available to an appearance backend."""

    frame: FrameStamp
    qpos: Tuple[float, ...]
    qvel: Tuple[float, ...]
    instance_poses: Tuple[AppearanceInstancePose, ...]
    contacts: Tuple[PhysicsContact, ...]
    reward: float
    predicate_vector: Tuple[bool, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.frame, FrameStamp):
            raise TypeError("frame must be a FrameStamp")
        object.__setattr__(self, "qpos", _finite_tuple("qpos", self.qpos))
        object.__setattr__(self, "qvel", _finite_tuple("qvel", self.qvel))
        instance_poses = tuple(self.instance_poses)
        if any(not isinstance(pose, AppearanceInstancePose) for pose in instance_poses):
            raise TypeError(
                "instance_poses must contain only AppearanceInstancePose values"
            )
        instance_keys = [pose.instance_key for pose in instance_poses]
        if len(instance_keys) != len(set(instance_keys)):
            raise ValueError("instance_poses must use unique instance_key values")
        object.__setattr__(self, "instance_poses", instance_poses)
        contacts = tuple(self.contacts)
        if any(not isinstance(contact, PhysicsContact) for contact in contacts):
            raise TypeError("contacts must contain only PhysicsContact values")
        object.__setattr__(self, "contacts", contacts)
        object.__setattr__(self, "reward", _finite_float("reward", self.reward))
        predicates = tuple(self.predicate_vector)
        if any(not isinstance(value, (bool, np.bool_)) for value in predicates):
            raise ValueError("predicate_vector must contain only boolean values")
        object.__setattr__(self, "predicate_vector", tuple(bool(value) for value in predicates))


@dataclass(frozen=True)
class CameraSpec:
    """One calibrated MuJoCo/OpenGL camera sample at an exact physics frame."""

    frame: FrameStamp
    camera_role: str
    camera_name: str
    width: int
    height: int
    vertical_fov_degrees: float
    near_m: float
    far_m: float
    T_world_camera: Tuple[Tuple[float, float, float, float], ...]
    camera_convention: str
    raster_convention: str
    sample_age_s: float = 0.0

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
        fov = _finite_float("vertical_fov_degrees", self.vertical_fov_degrees)
        if not 0.0 < fov < 180.0:
            raise ValueError("vertical_fov_degrees must be strictly between 0 and 180")
        object.__setattr__(self, "vertical_fov_degrees", fov)
        near_m = _finite_float("near_m", self.near_m)
        far_m = _finite_float("far_m", self.far_m)
        if near_m <= 0.0 or far_m <= near_m:
            raise ValueError("camera clipping must satisfy 0 < near_m < far_m")
        object.__setattr__(self, "near_m", near_m)
        object.__setattr__(self, "far_m", far_m)
        object.__setattr__(
            self, "T_world_camera", _rigid_tuple("T_world_camera", self.T_world_camera)
        )
        if self.camera_convention != CAMERA_CONVENTION:
            raise ValueError(
                f"camera_convention must be {CAMERA_CONVENTION!r}; "
                f"got {self.camera_convention!r}"
            )
        if self.raster_convention != RASTER_CONVENTION:
            raise ValueError(
                f"raster_convention must be {RASTER_CONVENTION!r}; "
                f"got {self.raster_convention!r}"
            )
        sample_age_s = _finite_float("sample_age_s", self.sample_age_s)
        if sample_age_s < 0.0:
            raise ValueError("sample_age_s must be non-negative")
        if sample_age_s > self.frame.sim_time_s:
            raise ValueError("sample_age_s cannot exceed the frame's sim_time_s")
        object.__setattr__(self, "sample_age_s", sample_age_s)


@dataclass(frozen=True, eq=False)
class RenderedAppearance:
    """Identity-bearing RGB result; the owned arrays are read-only.

    ``depth_m`` and ``alpha`` are optional because not every backend produces
    them and a caller that does not need them should not be forced to fabricate
    them.  Compositing DOES need them: without depth there is no way to decide
    whether the asset is in front of the robot arm or behind it, and a composite
    that guesses would put an object through a gripper without complaining.

    Conventions, stated because both are places a silent error hides:
      ``depth_m``  metres along the camera's view axis, with 0 meaning "no
                   surface here" -- the same convention the conditioning
                   renderer writes, so the two can be compared directly;
      ``alpha``    coverage in [0, 1]; depth is only meaningful where a surface
                   actually is, so alpha is what says where that is.
    """

    frame: FrameStamp
    camera: CameraSpec
    renderer_backend: str
    manifest_sha256: str
    rgb: np.ndarray
    depth_m: Optional[np.ndarray] = None
    alpha: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        if not isinstance(self.frame, FrameStamp):
            raise TypeError("frame must be a FrameStamp")
        if not isinstance(self.camera, CameraSpec):
            raise TypeError("camera must be a CameraSpec")
        if self.camera.frame != self.frame:
            raise ValueError("rendered camera and frame identities disagree")
        if not isinstance(self.renderer_backend, str) or not self.renderer_backend.strip():
            raise ValueError("renderer_backend must be a non-empty string")
        object.__setattr__(self, "renderer_backend", self.renderer_backend.strip())
        if not isinstance(self.manifest_sha256, str) or len(self.manifest_sha256) != 64 \
                or any(char not in "0123456789abcdef" for char in self.manifest_sha256):
            raise ValueError("manifest_sha256 must be exactly 64 lowercase hexadecimal characters")
        image = np.asarray(self.rgb)
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError("rgb must have dtype uint8 and shape [height, width, 3]")
        expected_shape = (self.camera.height, self.camera.width, 3)
        if image.shape != expected_shape:
            raise ValueError(
                f"camera and rgb shape disagree: expected {expected_shape}, got {image.shape}"
            )
        image = image.copy()
        image.setflags(write=False)
        object.__setattr__(self, "rgb", image)
        plane = (self.camera.height, self.camera.width)
        for name, low, high in (("depth_m", 0.0, None), ("alpha", 0.0, 1.0)):
            value = getattr(self, name)
            if value is None:
                continue
            array = np.asarray(value, dtype=np.float32)
            if array.shape != plane:
                raise ValueError(
                    f"camera and {name} shape disagree: expected {plane}, "
                    f"got {array.shape}"
                )
            if not np.all(np.isfinite(array)):
                raise ValueError(f"{name} must contain only finite values")
            if np.any(array < low) or (high is not None and np.any(array > high)):
                bound = f"[{low}, {high}]" if high is not None else f">= {low}"
                raise ValueError(f"{name} must lie {bound}")
            array = array.copy()
            array.setflags(write=False)
            object.__setattr__(self, name, array)


@runtime_checkable
class AppearanceRenderer(Protocol):
    """Pure appearance interface; implementations never receive a live simulator."""

    def render(
        self,
        physics_snapshot: PhysicsSnapshot,
        camera_spec: CameraSpec,
        appearance_manifest: AppearanceAssetManifest,
    ) -> RenderedAppearance:
        ...


class CpuFakeAppearanceRenderer:
    """Deterministic contract probe; explicitly not a GS or fidelity renderer."""

    def __init__(self, resolve_artifact: Callable[[str], str | Path]):
        self._resolve_artifact = resolve_artifact

    def render(
        self,
        physics_snapshot: PhysicsSnapshot,
        camera_spec: CameraSpec,
        appearance_manifest: AppearanceAssetManifest,
    ) -> RenderedAppearance:
        if not isinstance(physics_snapshot, PhysicsSnapshot):
            raise TypeError("physics_snapshot must be a PhysicsSnapshot")
        if not isinstance(camera_spec, CameraSpec):
            raise TypeError("camera_spec must be a CameraSpec")
        if not isinstance(appearance_manifest, AppearanceAssetManifest):
            raise TypeError("appearance_manifest must be an AppearanceAssetManifest")
        if physics_snapshot.frame != camera_spec.frame:
            raise ValueError(
                "physics_snapshot.frame and camera_spec.frame must identify the exact same sample"
            )
        if appearance_manifest.camera_convention != camera_spec.camera_convention:
            raise ValueError("appearance manifest and camera convention disagree")
        if not any(
            pose.base_key == appearance_manifest.base_key
            for pose in physics_snapshot.instance_poses
        ):
            raise ValueError(
                f"appearance manifest base_key={appearance_manifest.base_key!r} "
                "has no matching instance in the physics snapshot"
            )
        appearance_manifest.assert_runtime_ready(self._resolve_artifact)

        manifest_sha256 = appearance_manifest.content_sha256()
        tag_payload = {
            "frame": asdict(physics_snapshot.frame),
            "camera": asdict(camera_spec),
            "manifest_sha256": manifest_sha256,
        }
        tag = hashlib.sha256(
            json.dumps(
                tag_payload,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
            ).encode("utf-8")
        ).digest()
        rgb = np.empty((camera_spec.height, camera_spec.width, 3), dtype=np.uint8)
        y, x = np.indices((camera_spec.height, camera_spec.width), dtype=np.uint16)
        rgb[..., 0] = (tag[0] + x) % 256
        rgb[..., 1] = (tag[1] + y) % 256
        rgb[..., 2] = tag[2]
        return RenderedAppearance(
            frame=physics_snapshot.frame,
            camera=camera_spec,
            renderer_backend="cpu_fake",
            manifest_sha256=manifest_sha256,
            rgb=rgb,
        )
