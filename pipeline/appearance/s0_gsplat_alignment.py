#!/usr/bin/env python3
"""Survey S0 camera-alignment demo using real MuJoCo and gsplat rasters.

This is a calibration probe, not an appearance producer and not an S3 asset
quality claim.  One asymmetric MuJoCo body contains three coloured sphere geoms;
the matching analytic Gaussians make camera convention the only intended
variable.  A mocap camera follows a non-trivial trajectory, and every frame is
rendered by both MuJoCo and gsplat from the exact recorded c2w/K values.

Heavy dependencies are imported only inside :func:`run_demo`, so CPU contract
tests and repository tools never initialize CUDA or a GL context.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from appearance_gsplat_adapter import PROJECTION_MUJOCO_FOVY, camera_spec_to_gsplat
from appearance_gsplat_artifact import (
    GsplatArtifact,
    file_sha256,
    COLOR_SH_DC,
    load_gsplat_npz,
    write_gsplat_npz_v2,
)
from appearance_manifest import CAMERA_CONVENTION
from appearance_renderer import CameraSpec, FrameStamp, RASTER_CONVENTION
from appearance_transforms import as_rigid_transform
from contracts import ImageLayout


S0_DEMO_SCHEMA_VERSION = 1
EXPECTED_GSPLAT_VERSION = "1.5.3"
WIDTH = 256
HEIGHT = 256
FOVY_DEGREES = 45.0
NEAR_M = 0.01
FAR_M = 10.0
GS_MASK_THRESHOLD = 0.05
SH_C0 = 0.28209479177387814
F_OPENCV_OPENGL = np.diag([1.0, -1.0, -1.0, 1.0])

# Frozen before the final trajectory run.  These are calibration-resolution
# gates, not dataset-quality targets.  The one-pixel control must fail them.
S0_THRESHOLDS = {
    "centroid_error_p95_px_max": 0.50,
    "centroid_error_max_px_max": 0.75,
    "marker_mask_iou_min": 0.90,
    "silhouette_iou_min": 0.92,
    "camera_roundtrip_inf_max": 1e-12,
    "camera_command_observed_inf_max": 1e-12,
    "camera_level_reference_z_error_m_max": 1e-12,
    "camera_translation_span_m_min": 0.50,
    "camera_rotation_span_degrees_min": 45.0,
}


@dataclass(frozen=True)
class MarkerSpec:
    name: str
    center_m: tuple[float, float, float]
    rgb: tuple[float, float, float]
    sphere_radius_m: float = 0.025
    gaussian_scale_m: float = 0.010


MARKERS = (
    MarkerSpec("marker_red", (0.100, 0.000, 0.000), (1.0, 0.0, 0.0)),
    MarkerSpec("marker_green", (-0.090, 0.010, 0.040), (0.0, 1.0, 0.0)),
    MarkerSpec("marker_blue", (-0.010, -0.005, 0.140), (0.0, 0.0, 1.0)),
)
TARGET_M = np.array([0.0, 0.0, 0.06], dtype=np.float64)


def sha256_json(payload: Any) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def write_json_new(path: Path, payload: Any) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, ensure_ascii=False)
        stream.write("\n")


def look_at_c2w(
    position_m: Sequence[float],
    target_m: Sequence[float],
    *,
    world_up: Sequence[float] = (0.0, 0.0, 1.0),
) -> np.ndarray:
    """Return OpenGL camera-to-world: +X right, +Y up, and view along -Z."""
    position = np.asarray(position_m, dtype=np.float64)
    target = np.asarray(target_m, dtype=np.float64)
    up = np.asarray(world_up, dtype=np.float64)
    if position.shape != (3,) or target.shape != (3,) or up.shape != (3,) \
            or not np.all(np.isfinite(np.concatenate([position, target, up]))):
        raise ValueError("position_m, target_m, and world_up must be finite 3-vectors")
    camera_z_back = position - target
    distance = float(np.linalg.norm(camera_z_back))
    if distance <= 0.0:
        raise ValueError("camera position must differ from target")
    camera_z_back /= distance
    camera_x_right = np.cross(up, camera_z_back)
    right_norm = float(np.linalg.norm(camera_x_right))
    if right_norm <= 1e-9:
        raise ValueError("world_up must not be parallel to the viewing direction")
    camera_x_right /= right_norm
    camera_y_up = np.cross(camera_z_back, camera_x_right)
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = np.column_stack(
        [camera_x_right, camera_y_up, camera_z_back]
    )
    transform[:3, 3] = position
    return as_rigid_transform(transform, name="T_world_camera_look_at")


def camera_trajectory() -> tuple[np.ndarray, ...]:
    """Seven unique poses from a level reference into a three-dimensional arc."""
    azimuths = (-20.0, -10.0, 0.0, 10.0, 20.0, 30.0, 40.0)
    elevations = (0.0, 6.0, 12.0, 18.0, 24.0, 30.0, 36.0)
    radii = (0.64, 0.63, 0.62, 0.61, 0.62, 0.63, 0.64)
    transforms = []
    for azimuth_degrees, elevation_degrees, radius_m in zip(
        azimuths, elevations, radii
    ):
        azimuth = math.radians(azimuth_degrees)
        elevation = math.radians(elevation_degrees)
        offset = radius_m * np.array([
            math.sin(azimuth) * math.cos(elevation),
            -math.cos(azimuth) * math.cos(elevation),
            math.sin(elevation),
        ])
        transforms.append(look_at_c2w(TARGET_M + offset, TARGET_M))
    return tuple(transforms)


def _rotation_angle_degrees(left: np.ndarray, right: np.ndarray) -> float:
    relative = left[:3, :3].T @ right[:3, :3]
    cosine = float(np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0))
    return math.degrees(math.acos(cosine))


def trajectory_motion_metrics(
    commanded_poses: Sequence[np.ndarray],
    observed_poses: Sequence[np.ndarray],
    *,
    target_z_m: float,
) -> dict[str, float | int]:
    """Measure whether the recorded camera actually executed the commanded arc."""
    if len(commanded_poses) == 0 or len(commanded_poses) != len(observed_poses):
        raise ValueError("commanded and observed trajectories must have equal non-zero length")
    commanded = tuple(
        as_rigid_transform(pose, name=f"commanded_c2w[{index}]")
        for index, pose in enumerate(commanded_poses)
    )
    observed = tuple(
        as_rigid_transform(pose, name=f"observed_c2w[{index}]")
        for index, pose in enumerate(observed_poses)
    )
    translation_spans = []
    rotation_spans = []
    for left in range(len(observed)):
        for right in range(left + 1, len(observed)):
            translation_spans.append(float(np.linalg.norm(
                observed[left][:3, 3] - observed[right][:3, 3]
            )))
            rotation_spans.append(_rotation_angle_degrees(observed[left], observed[right]))
    rounded_poses = {np.round(pose, decimals=12).tobytes() for pose in observed}
    return {
        "frame_count": len(observed),
        "observed_unique_pose_count": len(rounded_poses),
        "command_observed_inf_max": max(
            float(np.max(np.abs(command - actual)))
            for command, actual in zip(commanded, observed)
        ),
        "level_reference_z_error_m": abs(float(observed[0][2, 3]) - float(target_z_m)),
        "translation_span_m": max(translation_spans, default=0.0),
        "rotation_span_degrees": max(rotation_spans, default=0.0),
    }


def trajectory_motion_pass(
    metrics: Mapping[str, float | int], *, expected_frame_count: int
) -> bool:
    return (
        int(metrics["frame_count"]) == expected_frame_count
        and int(metrics["observed_unique_pose_count"]) == expected_frame_count
        and float(metrics["command_observed_inf_max"])
        <= S0_THRESHOLDS["camera_command_observed_inf_max"]
        and float(metrics["level_reference_z_error_m"])
        <= S0_THRESHOLDS["camera_level_reference_z_error_m_max"]
        and float(metrics["translation_span_m"])
        >= S0_THRESHOLDS["camera_translation_span_m_min"]
        and float(metrics["rotation_span_degrees"])
        >= S0_THRESHOLDS["camera_rotation_span_degrees_min"]
    )


def calibration_arrays() -> dict[str, np.ndarray]:
    """Project-authored degree-zero Gaussians corresponding to the MuJoCo geoms."""
    colors = np.asarray([marker.rgb for marker in MARKERS], dtype=np.float32)
    return {
        "means_splat_m": np.asarray([marker.center_m for marker in MARKERS], dtype=np.float32),
        "quats_wxyz": np.tile(
            np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
            (len(MARKERS), 1),
        ),
        "scales_m": np.asarray(
            [[marker.gaussian_scale_m] * 3 for marker in MARKERS], dtype=np.float32
        ),
        "opacities": np.full(len(MARKERS), 0.99, dtype=np.float32),
        "sh_coefficients": ((colors - 0.5) / SH_C0)[:, None, :].astype(np.float32),
    }


def calibration_xml() -> str:
    geoms = "".join(
        f'<geom name="{marker.name}" type="sphere" size="{marker.sphere_radius_m}" '
        f'pos="{" ".join(str(value) for value in marker.center_m)}" '
        f'rgba="{" ".join(str(value) for value in marker.rgb)} 1"/>'
        for marker in MARKERS
    )
    return (
        '<mujoco model="s0_gsplat_camera_alignment">'
        '<visual><headlight ambient="1 1 1" diffuse="0 0 0" specular="0 0 0"/>'
        '<rgba haze="0 0 0 1"/></visual>'
        '<worldbody>'
        '<body name="s0_camera_rig" mocap="true">'
        f'<camera name="s0_probe_camera" fovy="{FOVY_DEGREES}"/>'
        '</body>'
        f'<body name="s0_calibration_object">{geoms}</body>'
        '</worldbody></mujoco>'
    )


def project_world_points(
    means_world_m: np.ndarray, viewmat_world_to_camera: np.ndarray, K: np.ndarray
) -> np.ndarray:
    means = np.asarray(means_world_m, dtype=np.float64)
    viewmat = as_rigid_transform(viewmat_world_to_camera, name="viewmat_world_to_camera")
    intrinsics = np.asarray(K, dtype=np.float64)
    if means.ndim != 2 or means.shape[1] != 3 or not np.all(np.isfinite(means)):
        raise ValueError("means_world_m must be finite with shape [G,3]")
    if intrinsics.shape != (3, 3) or not np.all(np.isfinite(intrinsics)):
        raise ValueError("K must be finite with shape [3,3]")
    homogeneous = np.concatenate([means, np.ones((len(means), 1))], axis=1)
    camera = (viewmat @ homogeneous.T).T[:, :3]
    if np.any(camera[:, 2] <= 0.0):
        raise ValueError("all calibration markers must be in front of the camera")
    pixels_h = (intrinsics @ camera.T).T
    return pixels_h[:, :2] / pixels_h[:, 2:3]


def mask_centroid(mask: np.ndarray) -> np.ndarray:
    value = np.asarray(mask, dtype=bool)
    y, x = np.nonzero(value)
    if len(x) == 0:
        raise ValueError("cannot measure an empty marker mask")
    return np.array([float(np.mean(x)), float(np.mean(y))])


def dominant_color_masks(rgb: np.ndarray, *, threshold: float = GS_MASK_THRESHOLD) -> tuple[np.ndarray, ...]:
    image = np.asarray(rgb, dtype=np.float64)
    if image.ndim != 3 or image.shape[2] != 3 or not np.all(np.isfinite(image)):
        raise ValueError("rgb must be a finite HWC image with three channels")
    masks = []
    for channel in range(3):
        competitors = np.max(np.delete(image, channel, axis=2), axis=2)
        masks.append(image[..., channel] - competitors > threshold)
    return tuple(masks)


def mask_iou(left: np.ndarray, right: np.ndarray) -> float:
    left_mask = np.asarray(left, dtype=bool)
    right_mask = np.asarray(right, dtype=bool)
    if left_mask.shape != right_mask.shape:
        raise ValueError("mask shapes must agree")
    union = int(np.logical_or(left_mask, right_mask).sum())
    if union == 0:
        raise ValueError("IoU is undefined for two empty masks")
    return float(np.logical_and(left_mask, right_mask).sum() / union)


def shift_right_one_pixel(rgb: np.ndarray) -> np.ndarray:
    image = np.asarray(rgb)
    shifted = np.zeros_like(image)
    shifted[:, 1:] = image[:, :-1]
    return shifted


def image_negative_controls(rgb: np.ndarray) -> dict[str, np.ndarray]:
    """Produce the calibration mutations through the shared image transform."""
    image = np.asarray(rgb)
    height, width = image.shape[:2]
    return {
        "horizontal_mirror": ImageLayout(True, False, height, width).apply_to(image),
        "vertical_flip": ImageLayout(False, True, height, width).apply_to(image),
        "shift_right_1px": shift_right_one_pixel(image),
    }


def evaluate_pair(
    segmentation: np.ndarray,
    gsplat_rgb: np.ndarray,
    *,
    geom_ids: Sequence[int],
    geom_objtype: int,
    analytic_pixels: np.ndarray,
) -> dict[str, Any]:
    """Measure per-pixel masks and landmark centroids for one paired frame."""
    seg = np.asarray(segmentation)
    if seg.ndim != 3 or seg.shape[2] != 2:
        raise ValueError("segmentation must have shape [H,W,2]")
    if len(geom_ids) != len(MARKERS):
        raise ValueError("geom_ids must identify every calibration marker")
    if type(geom_objtype) is not int:
        raise ValueError("geom_objtype must be an integer MuJoCo object type")
    expected_pixels = np.asarray(analytic_pixels, dtype=np.float64)
    if expected_pixels.shape != (len(MARKERS), 2):
        raise ValueError("analytic_pixels must have shape [marker_count,2]")

    gs_masks = dominant_color_masks(gsplat_rgb)
    rows = []
    native_union = np.zeros(seg.shape[:2], dtype=bool)
    gs_union = np.zeros(seg.shape[:2], dtype=bool)
    for index, (marker, geom_id, gs_mask) in enumerate(zip(MARKERS, geom_ids, gs_masks)):
        native_mask = (seg[..., 0] == geom_id) & (seg[..., 1] == geom_objtype)
        native_union |= native_mask
        gs_union |= gs_mask
        native_centroid = mask_centroid(native_mask)
        gs_centroid = mask_centroid(gs_mask)
        rows.append({
            "marker": marker.name,
            "native_centroid_px": native_centroid.tolist(),
            "gsplat_centroid_px": gs_centroid.tolist(),
            "analytic_projection_px": expected_pixels[index].tolist(),
            "paired_centroid_error_px": float(np.linalg.norm(native_centroid - gs_centroid)),
            "native_projection_error_px": float(
                np.linalg.norm(native_centroid - expected_pixels[index])
            ),
            "gsplat_projection_error_px": float(
                np.linalg.norm(gs_centroid - expected_pixels[index])
            ),
            "mask_iou": mask_iou(native_mask, gs_mask),
            "native_pixel_count": int(native_mask.sum()),
            "gsplat_pixel_count": int(gs_mask.sum()),
        })
    return {
        "markers": rows,
        "silhouette_iou": mask_iou(native_union, gs_union),
        "native_union_mask": native_union,
        "gsplat_union_mask": gs_union,
    }


def aggregate_pair_metrics(frame_results: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    errors = [
        float(row["paired_centroid_error_px"])
        for frame in frame_results
        for row in frame["markers"]
    ]
    marker_ious = [
        float(row["mask_iou"])
        for frame in frame_results
        for row in frame["markers"]
    ]
    silhouette_ious = [float(frame["silhouette_iou"]) for frame in frame_results]
    if not errors:
        raise ValueError("at least one frame result is required")
    return {
        "centroid_error_p50_px": float(np.percentile(errors, 50)),
        "centroid_error_p95_px": float(np.percentile(errors, 95)),
        "centroid_error_max_px": float(np.max(errors)),
        "marker_mask_iou_min": float(np.min(marker_ious)),
        "silhouette_iou_min": float(np.min(silhouette_ious)),
    }


def metrics_pass(metrics: Mapping[str, float], *, camera_roundtrip_inf: float) -> bool:
    return (
        float(metrics["centroid_error_p95_px"])
        <= S0_THRESHOLDS["centroid_error_p95_px_max"]
        and float(metrics["centroid_error_max_px"])
        <= S0_THRESHOLDS["centroid_error_max_px_max"]
        and float(metrics["marker_mask_iou_min"])
        >= S0_THRESHOLDS["marker_mask_iou_min"]
        and float(metrics["silhouette_iou_min"])
        >= S0_THRESHOLDS["silhouette_iou_min"]
        and camera_roundtrip_inf <= S0_THRESHOLDS["camera_roundtrip_inf_max"]
    )


def _mask_edges(mask: np.ndarray) -> np.ndarray:
    value = np.asarray(mask, dtype=bool)
    eroded = value.copy()
    eroded[1:, :] &= value[:-1, :]
    eroded[:-1, :] &= value[1:, :]
    eroded[:, 1:] &= value[:, :-1]
    eroded[:, :-1] &= value[:, 1:]
    return value & ~eroded


def alignment_overlay(
    native_rgb: np.ndarray,
    gsplat_rgb: np.ndarray,
    native_mask: np.ndarray,
    gsplat_mask: np.ndarray,
) -> np.ndarray:
    native = np.asarray(native_rgb, dtype=np.float64)
    gs = np.asarray(gsplat_rgb, dtype=np.float64)
    if gs.max(initial=0.0) <= 1.0:
        gs = gs * 255.0
    overlay = np.clip(0.5 * native + 0.5 * gs, 0.0, 255.0).astype(np.uint8)
    overlay[_mask_edges(native_mask)] = [255, 0, 255]
    overlay[_mask_edges(gsplat_mask)] = [0, 255, 255]
    return overlay


def _fixture_payload() -> dict[str, Any]:
    return {
        "schema_version": S0_DEMO_SCHEMA_VERSION,
        "purpose": "Survey S0 camera-convention calibration; not an S3 appearance asset",
        "source": "project-authored analytic calibration fixture",
        "license": "CC0-1.0",
        "width": WIDTH,
        "height": HEIGHT,
        "fovy_degrees": FOVY_DEGREES,
        "near_m": NEAR_M,
        "far_m": FAR_M,
        "target_m": TARGET_M.tolist(),
        "markers": [asdict(marker) for marker in MARKERS],
        "trajectory_T_world_camera": [pose.tolist() for pose in camera_trajectory()],
        "gs_mask_threshold": GS_MASK_THRESHOLD,
    }


def _sha256_tree(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): file_sha256(path)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _render_gsplat(
    artifact: GsplatArtifact,
    camera: CameraSpec,
    *,
    torch: Any,
    gsplat: Any,
    device: str,
) -> tuple[np.ndarray, np.ndarray]:
    converted = camera_spec_to_gsplat(
        camera, projection_source=PROJECTION_MUJOCO_FOVY
    )
    def tensor(value: Any) -> Any:
        # The strict decoder intentionally returns read-only arrays.  Copying at
        # this CPU-to-CUDA boundary avoids PyTorch's undefined-behaviour warning.
        owned = np.array(value, dtype=np.float32, copy=True)
        return torch.as_tensor(owned, dtype=torch.float32, device=device)
    with torch.inference_mode():
        rgb, alpha, _ = gsplat.rasterization(
            tensor(artifact.means_splat_m),
            tensor(artifact.quats_wxyz),
            tensor(artifact.scales_m),
            tensor(artifact.opacities),
            tensor(artifact.sh_coefficients),
            tensor(converted.viewmat_world_to_camera[None]),
            tensor(converted.K[None]),
            converted.width,
            converted.height,
            near_plane=converted.near_m,
            far_plane=converted.far_m,
            sh_degree=artifact.sh_degree,
            render_mode="RGB",
        )
        torch.cuda.synchronize()
        image = rgb[0].clamp(0.0, 1.0).cpu().numpy()
        opacity = alpha[0, ..., 0].clamp(0.0, 1.0).cpu().numpy()
    return image, opacity


def run_demo(
    staging: Path,
    *,
    device: str,
    physical_gpu_uuid: str,
    source_root: Path,
    git_head: str,
    git_status: str,
) -> dict[str, Any]:
    """Execute the real raster path and return the final auditable manifest."""
    import importlib.metadata
    import mujoco
    from PIL import Image
    import torch
    import gsplat
    import gsplat.cuda._backend as gsplat_backend

    _C = gsplat_backend._C
    gsplat_version = importlib.metadata.version("gsplat")
    if gsplat_version != EXPECTED_GSPLAT_VERSION:
        raise RuntimeError(
            f"S0 locks gsplat=={EXPECTED_GSPLAT_VERSION}; observed={gsplat_version}"
        )

    if not torch.cuda.is_available():
        raise RuntimeError("S0 real gsplat rasterization requires CUDA")
    if torch.cuda.device_count() != 1:
        raise RuntimeError(
            f"expected exactly one visible logical CUDA device; got {torch.cuda.device_count()}"
        )
    properties = torch.cuda.get_device_properties(0)
    observed_uuid = "GPU-" + str(properties.uuid)
    if observed_uuid != physical_gpu_uuid:
        raise RuntimeError(
            f"visible CUDA UUID mismatch: expected={physical_gpu_uuid}, observed={observed_uuid}"
        )
    if _C is None or not hasattr(_C, "CameraModelType"):
        raise RuntimeError("gsplat CUDA extension is not loaded")

    shutil.copytree(source_root, staging / "source")
    artifacts_dir = staging / "artifacts"
    frames_dir = staging / "frames"
    artifacts_dir.mkdir()
    frames_dir.mkdir()

    fixture_payload = _fixture_payload()
    write_json_new(artifacts_dir / "fixture.json", fixture_payload)
    thresholds_payload = {
        "schema_version": S0_DEMO_SCHEMA_VERSION,
        "frozen_before_final_raster": True,
        "selection": "subpixel positive gate; every named image mutation must fail",
        "thresholds": S0_THRESHOLDS,
        "negative_controls": ["horizontal_mirror", "vertical_flip", "shift_right_1px"],
    }
    write_json_new(artifacts_dir / "thresholds.json", thresholds_payload)

    artifact_path = artifacts_dir / "analytic_calibration_gsplat_npz_v1.npz"
    # this producer stores real SH DC coefficients (see calibration_arrays:
    # (colors - 0.5) / SH_C0) and reads them back through sh_degree.  v2
    # records that, so a shared consumer cannot confuse it with the direct
    # linear RGB that stage1a_gs_r0 writes into the same field name.
    artifact_sha256 = write_gsplat_npz_v2(
        artifact_path, color_encoding=COLOR_SH_DC, **calibration_arrays())
    artifact = load_gsplat_npz(
        artifact_path,
        expected_sha256=artifact_sha256,
        expected_point_count=len(MARKERS),
        expected_sh_degree=0,
    )

    model = mujoco.MjModel.from_xml_string(calibration_xml())
    data = mujoco.MjData(model)
    camera_id = model.camera("s0_probe_camera").id
    mocap_id = model.body("s0_camera_rig").mocapid[0]
    geom_ids = [model.geom(marker.name).id for marker in MARKERS]
    geom_objtype = int(mujoco.mjtObj.mjOBJ_GEOM)
    renderer = mujoco.Renderer(model, height=HEIGHT, width=WIDTH)
    frame_results = []
    control_frame_results: dict[str, list[dict[str, Any]]] = {
        "horizontal_mirror": [],
        "vertical_flip": [],
        "shift_right_1px": [],
    }
    camera_rows = []
    contact_sheet_rows = []
    maximum_roundtrip = 0.0

    torch.cuda.reset_peak_memory_stats(0)
    trajectory = camera_trajectory()
    observed_trajectory = []
    try:
        for frame_index, commanded_c2w in enumerate(trajectory):
            quaternion_wxyz = np.empty(4, dtype=np.float64)
            mujoco.mju_mat2Quat(quaternion_wxyz, commanded_c2w[:3, :3].ravel())
            data.mocap_pos[mocap_id] = commanded_c2w[:3, 3]
            data.mocap_quat[mocap_id] = quaternion_wxyz
            data.time = frame_index / 20.0
            mujoco.mj_forward(model, data)

            T_world_camera = np.eye(4, dtype=np.float64)
            T_world_camera[:3, :3] = data.cam_xmat[camera_id].reshape(3, 3)
            T_world_camera[:3, 3] = data.cam_xpos[camera_id]
            observed_trajectory.append(T_world_camera.copy())
            stamp = FrameStamp(
                world_index=0,
                task_slot=0,
                state_id="survey_s0_analytic_calibration_v1",
                episode_index=0,
                control_step=frame_index,
                physics_substep=frame_index,
                sim_time_s=float(data.time),
                sample_phase="post_physics_substep",
            )
            camera = CameraSpec(
                frame=stamp,
                camera_role="main",
                camera_name="s0_probe_camera",
                width=WIDTH,
                height=HEIGHT,
                vertical_fov_degrees=float(model.cam_fovy[camera_id]),
                near_m=NEAR_M,
                far_m=FAR_M,
                T_world_camera=T_world_camera,
                camera_convention=CAMERA_CONVENTION,
                raster_convention=RASTER_CONVENTION,
            )
            converted = camera_spec_to_gsplat(
                camera, projection_source=PROJECTION_MUJOCO_FOVY
            )
            roundtrip = float(np.max(np.abs(
                converted.viewmat_world_to_camera @ np.asarray(camera.T_world_camera)
                - F_OPENCV_OPENGL
            )))
            maximum_roundtrip = max(maximum_roundtrip, roundtrip)
            analytic_pixels = project_world_points(
                artifact.means_splat_m, converted.viewmat_world_to_camera, converted.K
            )

            renderer.disable_segmentation_rendering()
            renderer.update_scene(data, camera="s0_probe_camera")
            native_rgb = renderer.render().copy()
            renderer.enable_segmentation_rendering()
            renderer.update_scene(data, camera="s0_probe_camera")
            segmentation = renderer.render().copy()
            gsplat_rgb, gsplat_alpha = _render_gsplat(
                artifact, camera, torch=torch, gsplat=gsplat, device=device
            )

            positive = evaluate_pair(
                segmentation,
                gsplat_rgb,
                geom_ids=geom_ids,
                geom_objtype=geom_objtype,
                analytic_pixels=analytic_pixels,
            )
            positive["frame_index"] = frame_index
            native_union = positive.pop("native_union_mask")
            gs_union = positive.pop("gsplat_union_mask")
            frame_results.append(positive)
            for name, mutated in image_negative_controls(gsplat_rgb).items():
                control = evaluate_pair(
                    segmentation,
                    mutated,
                    geom_ids=geom_ids,
                    geom_objtype=geom_objtype,
                    analytic_pixels=analytic_pixels,
                )
                control["frame_index"] = frame_index
                control.pop("native_union_mask")
                control.pop("gsplat_union_mask")
                control_frame_results[name].append(control)

            frame_name = f"frame_{frame_index:03d}"
            gsplat_uint8 = np.rint(gsplat_rgb * 255.0).clip(0, 255).astype(np.uint8)
            overlay = alignment_overlay(native_rgb, gsplat_rgb, native_union, gs_union)
            Image.fromarray(native_rgb).save(frames_dir / f"{frame_name}_native.png")
            Image.fromarray(gsplat_uint8).save(frames_dir / f"{frame_name}_gsplat.png")
            Image.fromarray(overlay).save(frames_dir / f"{frame_name}_overlay.png")
            np.savez_compressed(
                frames_dir / f"{frame_name}_pixel_data.npz",
                native_rgb_uint8=native_rgb,
                native_segmentation=segmentation,
                gsplat_rgb_float32=gsplat_rgb.astype(np.float32),
                gsplat_alpha=gsplat_alpha.astype(np.float32),
                native_union_mask=native_union,
                gsplat_union_mask=gs_union,
            )
            if frame_index in {0, len(trajectory) // 2, len(trajectory) - 1}:
                contact_sheet_rows.append(np.concatenate([native_rgb, gsplat_uint8, overlay], axis=1))
            camera_rows.append({
                "frame": asdict(stamp),
                "commanded_T_world_camera": commanded_c2w.tolist(),
                "observed_T_world_camera": np.asarray(camera.T_world_camera).tolist(),
                "viewmat_world_to_camera": converted.viewmat_world_to_camera.tolist(),
                "K": converted.K.tolist(),
                "projection_source": converted.projection_source,
                "camera_convention": camera.camera_convention,
                "gsplat_camera_convention": converted.camera_convention,
                "raster_convention": camera.raster_convention,
                "roundtrip_inf": roundtrip,
            })
    finally:
        renderer.close()

    write_json_new(artifacts_dir / "camera_frames.json", camera_rows)
    Image.fromarray(np.concatenate(contact_sheet_rows, axis=0)).save(
        artifacts_dir / "contact_sheet_native_gsplat_overlay.png"
    )
    positive_metrics = aggregate_pair_metrics(frame_results)
    motion_metrics = trajectory_motion_metrics(
        trajectory, observed_trajectory, target_z_m=TARGET_M[2]
    )
    motion_gate_pass = trajectory_motion_pass(
        motion_metrics, expected_frame_count=len(trajectory)
    )
    control_metrics = {
        name: aggregate_pair_metrics(results)
        for name, results in control_frame_results.items()
    }
    positive_pass = metrics_pass(
        positive_metrics, camera_roundtrip_inf=maximum_roundtrip
    )
    control_verdicts = {
        name: metrics_pass(metrics, camera_roundtrip_inf=maximum_roundtrip)
        for name, metrics in control_metrics.items()
    }
    negative_controls_pass = all(not verdict for verdict in control_verdicts.values())
    s0_pass = positive_pass and negative_controls_pass and motion_gate_pass
    report = {
        "schema_version": S0_DEMO_SCHEMA_VERSION,
        "s0_status": "PASS" if s0_pass else "ERROR",
        "scope": "Survey S0 camera/raster alignment only; not S3 asset quality",
        "frame_count": len(frame_results),
        "marker_count": len(MARKERS),
        "raw_frames": frame_results,
        "positive_metrics": positive_metrics,
        "maximum_camera_roundtrip_inf": maximum_roundtrip,
        "camera_motion_metrics": motion_metrics,
        "camera_motion_gate_pass": motion_gate_pass,
        "positive_gate_pass": positive_pass,
        "negative_controls": {
            name: {
                "metrics": control_metrics[name],
                "raw_frames": control_frame_results[name],
                "would_pass_positive_gate": verdict,
            }
            for name, verdict in control_verdicts.items()
        },
        "negative_controls_pass": negative_controls_pass,
    }
    write_json_new(artifacts_dir / "alignment_report.json", report)

    extension_path = Path(_C.__file__).resolve()
    distribution = importlib.metadata.distribution("gsplat")
    record_candidates = [
        Path(distribution.locate_file(entry)).resolve()
        for entry in distribution.files or ()
        if str(entry).endswith(".dist-info/RECORD")
    ]
    if len(record_candidates) != 1 or not record_candidates[0].is_file():
        raise RuntimeError("gsplat distribution must expose exactly one RECORD file")
    package_root = Path(gsplat.__file__).resolve().parent
    package_python = sorted(package_root.rglob("*.py"))
    if not package_python:
        raise RuntimeError(f"gsplat package has no Python sources under {package_root}")
    runtime_files = {
        f"package_python/{path.relative_to(package_root)}": path
        for path in package_python
    }
    runtime_files["distribution_record"] = record_candidates[0]
    if any(not path.is_file() for path in runtime_files.values()):
        raise RuntimeError(f"missing gsplat runtime source: {runtime_files}")
    manifest = {
        "schema_version": S0_DEMO_SCHEMA_VERSION,
        "s0_status": report["s0_status"],
        "scope": report["scope"],
        "git_head": git_head,
        "git_status_at_snapshot": git_status,
        "argv": sys.argv,
        "environment": {
            "python": sys.version,
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "gsplat": gsplat_version,
            "gsplat_import_path": str(Path(gsplat.__file__).resolve()),
            "gsplat_cuda_extension": str(extension_path.resolve()),
            "gsplat_cuda_extension_sha256": file_sha256(extension_path),
            "gsplat_runtime_files": {
                name: {"path": str(path), "sha256": file_sha256(path)}
                for name, path in runtime_files.items()
            },
            "mujoco": mujoco.__version__,
            "mujoco_gl": os.environ.get("MUJOCO_GL", ""),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "cuda_home": os.environ.get("CUDA_HOME", ""),
            "torch_extensions_dir": os.environ.get("TORCH_EXTENSIONS_DIR", ""),
            "torch_cuda_arch_list": os.environ.get("TORCH_CUDA_ARCH_LIST", ""),
            "physical_gpu_uuid": physical_gpu_uuid,
            "gpu_name": properties.name,
            "gpu_compute_capability": [properties.major, properties.minor],
            "peak_cuda_memory_bytes": int(torch.cuda.max_memory_reserved(0)),
        },
        "fixture_sha256": sha256_json(fixture_payload),
        "thresholds_sha256": sha256_json(thresholds_payload),
        "artifact_sha256": artifact_sha256,
        "alignment_report_sha256": file_sha256(artifacts_dir / "alignment_report.json"),
    }
    manifest["files_sha256"] = _sha256_tree(staging)
    return manifest


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--physical-gpu-uuid", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--git-head", required=True)
    parser.add_argument("--git-status", default="")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    output = args.output.resolve()
    staging = output.with_name(output.name + ".staging")
    if output.exists() or staging.exists():
        raise FileExistsError(f"refusing to overwrite S0 evidence: {output} or {staging}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging.mkdir()
    try:
        manifest = run_demo(
            staging,
            device=args.device,
            physical_gpu_uuid=args.physical_gpu_uuid,
            source_root=args.source_root.resolve(),
            git_head=args.git_head,
            git_status=args.git_status,
        )
        write_json_new(staging / "run_manifest.json", manifest)
        os.rename(staging, output)
        print(json.dumps({"output": str(output), **manifest}, sort_keys=True))
        return 0 if manifest["s0_status"] == "PASS" else 2
    except BaseException as exc:
        error_payload = {
            "schema_version": S0_DEMO_SCHEMA_VERSION,
            "s0_status": "ERROR",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
            "git_head": args.git_head,
            "git_status_at_snapshot": args.git_status,
            "argv": sys.argv,
        }
        if staging.exists():
            write_json_new(staging / "run_manifest.json", error_payload)
            os.rename(staging, output)
        print(json.dumps({"output": str(output), **error_payload}, sort_keys=True), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
