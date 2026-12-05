#!/usr/bin/env python3
"""CPU oracle tests for the Survey S0 real-raster alignment probe."""
from __future__ import annotations

import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _modpath import setup as _modpath_setup; _modpath_setup()
from s0_gsplat_alignment import (  # noqa: E402
    FOVY_DEGREES,
    F_OPENCV_OPENGL,
    HEIGHT,
    MARKERS,
    TARGET_M,
    WIDTH,
    aggregate_pair_metrics,
    calibration_arrays,
    camera_trajectory,
    dominant_color_masks,
    evaluate_pair,
    image_negative_controls,
    look_at_c2w,
    mask_iou,
    metrics_pass,
    project_world_points,
    shift_right_one_pixel,
    trajectory_motion_metrics,
    trajectory_motion_pass,
)


def test_look_at_c2w_uses_opengl_camera_axes_and_a_proper_rotation():
    """The target is on camera -Z while +X remains right and determinant stays +1."""
    pose = look_at_c2w((1.0, -2.0, 1.5), (0.1, 0.2, 0.3))
    target_camera = np.linalg.inv(pose) @ np.array([0.1, 0.2, 0.3, 1.0])

    assert target_camera[2] < 0.0
    np.testing.assert_allclose(target_camera[:2], 0.0, atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(pose[:3, :3]), 1.0)


def test_trajectory_has_unique_nontrivial_translation_and_rotation():
    """The final demo starts level, then changes both translation and rotation."""
    poses = camera_trajectory()
    assert len(poses) == 7
    assert len({np.asarray(pose).tobytes() for pose in poses}) == 7
    assert all(np.linalg.norm(pose[:3, 3]) > 0.5 for pose in poses)
    assert np.isclose(poses[0][2, 3], TARGET_M[2], atol=1e-12)
    assert not np.allclose(poses[0][:3, :3], poses[-1][:3, :3])


def test_trajectory_keeps_directional_markers_separated_in_every_view():
    """The camera gate must not be contaminated by native-only sphere occlusion."""
    focal = 0.5 * HEIGHT / np.tan(np.deg2rad(FOVY_DEGREES) / 2.0)
    intrinsics = np.array([
        [focal, 0.0, WIDTH / 2.0],
        [0.0, focal, HEIGHT / 2.0],
        [0.0, 0.0, 1.0],
    ])
    means = calibration_arrays()["means_splat_m"]
    minimum_separation = float("inf")
    for c2w in camera_trajectory():
        pixels = project_world_points(means, F_OPENCV_OPENGL @ np.linalg.inv(c2w), intrinsics)
        for left, right in ((0, 1), (0, 2), (1, 2)):
            minimum_separation = min(
                minimum_separation, float(np.linalg.norm(pixels[left] - pixels[right]))
            )
    assert minimum_separation > 30.0


def test_trajectory_gate_rejects_a_frozen_observed_camera():
    """Paired native/GS pixels cannot hide a failed mocap camera write."""
    commanded = camera_trajectory()
    healthy = trajectory_motion_metrics(commanded, commanded, target_z_m=TARGET_M[2])
    frozen = trajectory_motion_metrics(
        commanded, [commanded[0]] * len(commanded), target_z_m=TARGET_M[2]
    )

    assert trajectory_motion_pass(healthy, expected_frame_count=len(commanded))
    assert not trajectory_motion_pass(frozen, expected_frame_count=len(commanded))
    assert frozen["observed_unique_pose_count"] == 1
    assert frozen["command_observed_inf_max"] > 0.5


def test_calibration_artifact_is_asymmetric_metric_degree_zero_data():
    """Three labelled 3-D points make horizontal and vertical mistakes observable."""
    arrays = calibration_arrays()
    assert arrays["means_splat_m"].shape == (3, 3)
    assert arrays["sh_coefficients"].shape == (3, 1, 3)
    assert arrays["means_splat_m"].dtype == np.float32
    assert np.linalg.matrix_rank(
        arrays["means_splat_m"] - arrays["means_splat_m"].mean(axis=0)
    ) == 2
    assert [marker.name for marker in MARKERS] == [
        "marker_red", "marker_green", "marker_blue"
    ]


def test_projection_uses_positive_opencv_depth_after_the_double_axis_boundary():
    """OpenGL -Z points become OpenCV +Z without a reflection."""
    means = np.array([[0.0, 0.0, -2.0], [1.0, 0.0, -2.0]])
    K = np.array([[100.0, 0.0, 50.0], [0.0, 100.0, 40.0], [0.0, 0.0, 1.0]])
    pixels = project_world_points(means, F_OPENCV_OPENGL, K)
    np.testing.assert_allclose(pixels, [[50.0, 40.0], [100.0, 40.0]])


def _synthetic_pair():
    segmentation = np.full((15, 19, 2), -1, dtype=np.int32)
    rgb = np.zeros((15, 19, 3), dtype=np.float32)
    locations = [(3, 2), (8, 7), (13, 11)]
    geom_ids = [10, 11, 12]
    analytic = []
    for channel, ((x, y), geom_id) in enumerate(zip(locations, geom_ids)):
        segmentation[y, x, 0] = geom_id
        segmentation[y, x, 1] = 5
        rgb[y, x, channel] = 1.0
        analytic.append([x, y])
    return segmentation, rgb, geom_ids, np.asarray(analytic, dtype=np.float64)


def test_pixel_metrics_accept_exact_pair_and_reject_one_pixel_shift():
    """The closest named translation control must turn the positive gate red."""
    segmentation, rgb, geom_ids, analytic = _synthetic_pair()
    exact = evaluate_pair(
        segmentation, rgb, geom_ids=geom_ids, geom_objtype=5, analytic_pixels=analytic
    )
    exact.pop("native_union_mask")
    exact.pop("gsplat_union_mask")
    exact_metrics = aggregate_pair_metrics([exact])
    shifted = evaluate_pair(
        segmentation,
        shift_right_one_pixel(rgb),
        geom_ids=geom_ids,
        geom_objtype=5,
        analytic_pixels=analytic,
    )
    shifted.pop("native_union_mask")
    shifted.pop("gsplat_union_mask")
    shifted_metrics = aggregate_pair_metrics([shifted])

    assert metrics_pass(exact_metrics, camera_roundtrip_inf=0.0)
    assert not metrics_pass(shifted_metrics, camera_roundtrip_inf=0.0)
    assert shifted_metrics["centroid_error_p95_px"] == 1.0


def test_horizontal_and_vertical_image_controls_cannot_hide_behind_silhouette():
    """Asymmetric colour identities expose both mirror directions pixel by pixel."""
    segmentation, rgb, geom_ids, analytic = _synthetic_pair()
    for mutated in image_negative_controls(rgb).values():
        result = evaluate_pair(
            segmentation,
            mutated,
            geom_ids=geom_ids,
            geom_objtype=5,
            analytic_pixels=analytic,
        )
        result.pop("native_union_mask")
        result.pop("gsplat_union_mask")
        assert not metrics_pass(aggregate_pair_metrics([result]), camera_roundtrip_inf=0.0)


def test_negative_controls_match_pixel_oracle_and_preserve_the_source():
    """Exercise the producer's mutations on asymmetric, non-contiguous pixels.

    The shared transform must retain both named reflection controls and the
    translation control while leaving the positive calibration frame intact.
    """
    rgb = np.arange(5 * 7 * 3, dtype=np.float32).reshape(5, 7, 3)[:, ::-1]
    before = rgb.copy()
    controls = image_negative_controls(rgb)
    assert set(controls) == {"horizontal_mirror", "vertical_flip", "shift_right_1px"}
    np.testing.assert_array_equal(controls["horizontal_mirror"], before[:, ::-1])
    np.testing.assert_array_equal(controls["vertical_flip"], before[::-1])
    expected = np.zeros_like(before)
    expected[:, 1:] = before[:, :-1]
    np.testing.assert_array_equal(controls["shift_right_1px"], expected)
    np.testing.assert_array_equal(rgb, before)
    assert all(a.flags.c_contiguous and a.dtype == rgb.dtype for a in controls.values())


def test_dominant_masks_and_iou_are_pixelwise_not_bounding_box_proxies():
    """One mismatched pixel changes exact IoU even when extents still overlap."""
    _, rgb, _, _ = _synthetic_pair()
    red, green, blue = dominant_color_masks(rgb)
    assert red.sum() == green.sum() == blue.sum() == 1
    altered = red.copy()
    altered[2, 3] = False
    altered[2, 4] = True
    assert mask_iou(red, altered) == 0.0


def test_native_masks_require_both_geom_id_and_mujoco_object_type():
    """MuJoCo object-type ID namespaces may reuse the same numeric object ID."""
    segmentation, rgb, geom_ids, analytic = _synthetic_pair()
    segmentation[2, 4] = [geom_ids[0], 3]
    result = evaluate_pair(
        segmentation,
        rgb,
        geom_ids=geom_ids,
        geom_objtype=5,
        analytic_pixels=analytic,
    )

    assert result["markers"][0]["native_pixel_count"] == 1


def test_importing_probe_does_not_load_gpu_or_simulator_packages():
    """CPU discovery and unit tests remain safe on machines without gsplat/MuJoCo."""
    result = subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            "import sys; import s0_gsplat_alignment; "
            "assert not {'torch', 'gsplat', 'mujoco'} & set(sys.modules)",
        ],
        check=False,
        text=True,
        capture_output=True,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
    )
    assert result.returncode == 0, result.stderr
