"""Recover a metric room frame from one surveyed, stationary ArUco marker."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import math
from numbers import Real
from pathlib import Path

import numpy as np

from .engine import WorkflowError


MARKER_DICTIONARY = 'DICT_4X4_50'
MIN_EDGE_PX = 18.0
MIN_PARALLAX_DEG = 3.0
MIN_INLIER_FRACTION = 0.60
PIXEL_ERROR_FLOOR = 1.5
MAX_REPROJECTION_FRACTION = 0.025
MAX_CORNER_RESIDUAL_FRACTION = 0.06


def validate_anchor(*, marker_id: int, marker_size_m: float,
                    T_world_marker: list[list[float]]) -> tuple[float, np.ndarray]:
    if type(marker_id) is not int or not 0 <= marker_id < 50:
        raise WorkflowError('Room registration marker_id must be an integer from 0 to 49 (DICT_4X4_50)')
    if (isinstance(marker_size_m, bool) or not isinstance(marker_size_m, Real)
            or not math.isfinite(marker_size_m) or marker_size_m <= 0):
        raise WorkflowError('Room registration marker_size_m must be the positive outer black square side in metres')
    try:
        pose = np.asarray(T_world_marker, dtype=float)
    except (TypeError, ValueError) as error:
        raise WorkflowError('Room registration requires a proper rigid T_world_marker') from error
    if (pose.shape != (4, 4) or not np.isfinite(pose).all()
            or not np.allclose(pose[3], [0, 0, 0, 1], rtol=0, atol=1e-10)
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), rtol=0, atol=1e-8)
            or not np.isclose(np.linalg.det(pose[:3, :3]), 1, rtol=0, atol=1e-8)):
        raise WorkflowError('Room registration requires a proper rigid T_world_marker with translation in metres')
    return float(marker_size_m), pose


@dataclass(frozen=True)
class _View:
    name: str
    camera: object
    rotation: np.ndarray
    translation: np.ndarray
    center: np.ndarray
    pixels: np.ndarray
    side_px: float
    rays: np.ndarray


def _observations(model, frames: Path, marker_id: int) -> tuple[list[_View], list[str]]:
    import cv2

    if not hasattr(cv2, 'aruco') or not hasattr(cv2.aruco, 'ArucoDetector'):
        raise WorkflowError('Room registration requires OpenCV with the ArUco detector')
    aruco = cv2.aruco
    options = aruco.DetectorParameters()
    options.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
    detector = aruco.ArucoDetector(aruco.getPredefinedDictionary(aruco.DICT_4X4_50), options)
    views, too_small = [], []
    frames = frames.resolve()
    images = sorted((model.images[i] for i in model.reg_image_ids()), key=lambda image: image.name)
    for image in images:
        frame = (frames / image.name).resolve()
        if not frame.is_relative_to(frames) or not frame.is_file():
            raise WorkflowError(f'Missing decoded room frame for COLMAP image {image.name!r}')
        gray = cv2.imread(str(frame), cv2.IMREAD_GRAYSCALE)
        camera = model.cameras[image.camera_id]
        if gray is None or gray.shape != (camera.height, camera.width):
            raise WorkflowError(f'Decoded room frame {image.name!r} does not match the COLMAP camera dimensions')
        corners, ids, _ = detector.detectMarkers(gray)
        matches = [] if ids is None else np.flatnonzero(ids.ravel() == marker_id)
        if len(matches) > 1:
            raise WorkflowError(f'Ambiguous room registration marker {marker_id}: multiple detections in {image.name!r}')
        if len(matches) == 0:
            continue
        pixels = corners[matches[0]].reshape(4, 2).astype(float)
        edges = np.linalg.norm(np.roll(pixels, -1, axis=0) - pixels, axis=1)
        if edges.min() < MIN_EDGE_PX:
            too_small.append(image.name)
            continue
        pose = image.cam_from_world()
        rotation = pose.rotation.matrix()
        translation = pose.translation
        normalized = camera.cam_from_img(pixels)
        if not np.isfinite(normalized).all():
            raise WorkflowError(f'COLMAP camera cannot unproject the marker in {image.name!r}')
        rays = np.column_stack((normalized, np.ones(4))) @ rotation
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        views.append(_View(image.name, camera, rotation, translation, -rotation.T @ translation,
                           pixels, float(edges.mean()), rays))
    return views, too_small


def _parallax(rays: np.ndarray) -> np.ndarray:
    # Each entry is the weakest of the four corner baselines for that camera pair.
    dots = np.einsum('ikd,jkd->ijk', rays, rays)
    return np.rad2deg(np.arccos(np.clip(np.abs(dots), 0, 1))).min(axis=2)


def _triangulate(centers: np.ndarray, rays: np.ndarray) -> np.ndarray:
    perpendicular = np.eye(3) - rays[..., :, None] * rays[..., None, :]
    origin = centers.mean(axis=0)
    right_hand_side = np.einsum('vkij,vj->ki', perpendicular, centers - origin)
    return np.linalg.solve(perpendicular.sum(axis=0), right_hand_side[..., None]).squeeze(-1) + origin


def _fit(source: np.ndarray, world: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    source_center = source.mean(axis=0)
    world_center = world.mean(axis=0)
    centered = source - source_center
    u, values, vt = np.linalg.svd((world - world_center).T @ centered)
    if values[0] <= 0 or values[1] < 0.1 * values[0]:
        raise np.linalg.LinAlgError('Degenerate marker corner layout')
    parity = np.ones(3)
    parity[-1] = np.linalg.det(u @ vt)
    rotation = (u * parity) @ vt
    scale = float((parity @ values) / np.sum(centered ** 2))
    if not np.isfinite(scale) or scale <= 0:
        raise np.linalg.LinAlgError('Invalid marker scale')
    return scale, rotation, world_center - scale * (rotation @ source_center)


def _register_views(views: list[_View], world: np.ndarray, world_normal: np.ndarray, size: float) -> dict:
    centers = np.stack([view.center for view in views])
    rays = np.stack([view.rays for view in views])
    rotations = np.stack([view.rotation for view in views])
    translations = np.stack([view.translation for view in views])
    pixels = np.stack([view.pixels for view in views])
    sides = np.array([view.side_px for view in views])
    thresholds = np.maximum(PIXEL_ERROR_FLOOR, MAX_REPROJECTION_FRACTION * sides)
    groups = [np.array([i for i, view in enumerate(views) if view.camera.camera_id == camera_id])
              for camera_id in sorted({view.camera.camera_id for view in views})]
    parallax = _parallax(rays)
    pairs = [(float(parallax[i, j]), i, j) for i, j in combinations(range(len(views)), 2)
             if parallax[i, j] >= MIN_PARALLAX_DEG]
    if not pairs:
        raise WorkflowError(f'Room marker has insufficient camera parallax (need {MIN_PARALLAX_DEG:g} degrees)')
    minimum_count = max(2, math.ceil(MIN_INLIER_FRACTION * len(views)))

    def estimate(indices: np.ndarray) -> dict:
        source = _triangulate(centers[indices], rays[indices])
        scale, rotation, translation = _fit(source, world)
        fitted = (world - translation) @ rotation / scale
        residuals = np.linalg.norm(scale * (source @ rotation.T) + translation - world, axis=1)
        camera_points = np.einsum('vij,kj->vki', rotations, fitted) + translations[:, None, :]
        projected = np.empty_like(pixels)
        for group in groups:
            projected[group] = views[group[0]].camera.img_from_cam(camera_points[group].reshape(-1, 3)).reshape(-1, 4, 2)
        errors = np.linalg.norm(projected - pixels, axis=2)
        visible = np.all(camera_points[..., 2] > 0, axis=1)
        in_front = (centers - fitted.mean(axis=0)) @ (rotation.T @ world_normal) > 0
        inliers = np.flatnonzero(visible & in_front & np.all(errors <= thresholds[:, None], axis=1))
        return dict(scale=scale, rotation=rotation, translation=translation, source=source,
                    residuals=residuals, errors=errors, inliers=inliers)

    best, best_score = None, None
    checked = set()
    for _, i, j in sorted(pairs, key=lambda pair: (-pair[0], pair[1], pair[2])):
        try:
            proposal = estimate(np.array([i, j]))
            indices = proposal['inliers']
            key = tuple(indices)
            if (len(indices) < minimum_count or key in checked
                    or proposal['residuals'].max() > MAX_CORNER_RESIDUAL_FRACTION * size):
                continue
            checked.add(key)
            # Refit and recheck the same views against the fitted physical square.
            for _ in range(4):
                if len(indices) < minimum_count or parallax[np.ix_(indices, indices)].max() < MIN_PARALLAX_DEG:
                    break
                result = estimate(indices)
                if np.array_equal(indices, result['inliers']):
                    if result['residuals'].max() <= MAX_CORNER_RESIDUAL_FRACTION * size:
                        score = (len(indices), -float(np.median(result['errors'][indices] / sides[indices, None])))
                        if best_score is None or score > best_score:
                            best, best_score = result, score
                    break
                indices = result['inliers']
            if best_score is not None and best_score[0] == len(views):
                break
        except np.linalg.LinAlgError:
            continue
    if best is None:
        raise WorkflowError(f'Room marker needs {minimum_count}/{len(views)} consistent views with a measurable '
                            'baseline and low square-fit and pixel reprojection errors')
    indices = best['inliers']
    angle, first, second = max((float(parallax[i, j]), i, j) for i, j in combinations(indices, 2))
    transform = np.eye(4)
    transform[:3, :3] = best['rotation']
    transform[:3, 3] = best['translation']
    return {
        'scale_m_per_unit': best['scale'],
        'T_world_source': transform.tolist(),
        'source_marker_corners': best['source'].tolist(),
        'world_marker_corners_m': world.tolist(),
        'metric_corner_residuals_m': best['residuals'].tolist(),
        'max_parallax_deg': angle,
        'parallax_pair': [views[first].name, views[second].name],
        'inlier_views': [{'name': views[i].name, 'mean_marker_side_px': float(sides[i]),
                          'corner_reprojection_errors_px': best['errors'][i].tolist(),
                          'detected_corners_px': pixels[i].tolist()} for i in indices],
        'rejected_views': [view.name for i, view in enumerate(views) if i not in indices],
    }


def register(reconstruction: Path, frames: Path, *, marker_id: int, marker_size_m: float,
             T_world_marker: list[list[float]]) -> dict:
    """Return ``p_world_m = scale_m_per_unit * R @ p_colmap + t_m``.

    The marker origin is the square center. +X is right, +Y is up, and +Z
    points out of the printed front when viewing the marker in decoded order.
    """
    size, pose = validate_anchor(marker_id=marker_id, marker_size_m=marker_size_m, T_world_marker=T_world_marker)
    try:
        import pycolmap
    except ImportError as error:
        raise WorkflowError('Room registration requires the PyCOLMAP video runtime') from error
    model = pycolmap.Reconstruction(str(reconstruction))
    views, too_small = _observations(model, frames, marker_id)
    if len(views) < 2:
        raise WorkflowError(f'Room marker {marker_id} needs at least two registered views with visible corners '
                            f'of at least {MIN_EDGE_PX:g} px per edge (found {len(views)})')
    marker = 0.5 * size * np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]])
    world = marker @ pose[:3, :3].T + pose[:3, 3]
    result = _register_views(views, world, pose[:3, 2], size)
    result.update({
        'dictionary': MARKER_DICTIONARY,
        'marker_id': marker_id,
        'marker_size_m': size,
        'T_world_marker': pose.tolist(),
        'marker_corner_order': ['top_left', 'top_right', 'bottom_right', 'bottom_left'],
        'registered_view_count': model.num_reg_images(),
        'below_minimum_edge_views': too_small,
        'thresholds': {
            'minimum_marker_edge_px': MIN_EDGE_PX,
            'minimum_parallax_deg': MIN_PARALLAX_DEG,
            'minimum_inlier_fraction': MIN_INLIER_FRACTION,
            'reprojection_error_floor_px': PIXEL_ERROR_FLOOR,
            'maximum_reprojection_fraction_of_mean_marker_edge': MAX_REPROJECTION_FRACTION,
            'maximum_corner_residual_fraction_of_marker_size': MAX_CORNER_RESIDUAL_FRACTION,
        },
    })
    return result
