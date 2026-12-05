"""Check marker registration through actual PyCOLMAP and OpenCV observations."""
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from .engine import WorkflowError
from .room_registration import register, validate_anchor


def _fixture(root: Path, count: int, stationary: bool = False, outlier: bool = False):
    pytest.importorskip('pycolmap')
    cv2 = pytest.importorskip('cv2')
    raw_center = np.array([.7, -.25, 4.5])
    raw_rotation = Rotation.from_euler('xyz', [.18, -.31, .23]).as_matrix()
    scale = .24
    world_pose = np.array([[1, 0, 0, 1.3], [0, 0, -1, .9], [0, 1, 0, .8], [0, 0, 0, 1]])
    expected = np.eye(4)
    expected[:3, :3] = world_pose[:3, :3] @ raw_rotation.T
    expected[:3, 3] = world_pose[:3, 3] - scale * expected[:3, :3] @ raw_center
    size = .3
    marker = size / (2 * scale) * np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]])
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    aruco = cv2.aruco.generateImageMarker(dictionary, 11, 200)
    image_corners = np.array([[0, 0], [199, 0], [199, 199], [0, 199]], dtype=np.float32)
    sparse = root / 'sparse'
    frames = root / 'frames'
    sparse.mkdir()
    frames.mkdir()
    (sparse / 'cameras.txt').write_text('1 PINHOLE 640 480 480 480 320 240\n')
    (sparse / 'points3D.txt').touch()
    rows = []
    for index in range(count):
        offset = 0 if stationary else [0, -1, 1, -.55, .63][index]
        center = np.array([offset, .2 + .17 * offset, 4 + .2 * offset])
        forward = -center / np.linalg.norm(center)
        right = np.cross(forward, [0, 1, 0])
        right /= np.linalg.norm(right)
        cam_from_marker = np.stack([right, np.cross(forward, right), forward])
        rotation = cam_from_marker @ raw_rotation.T
        translation = -rotation @ (raw_center + raw_rotation @ center)
        qx, qy, qz, qw = Rotation.from_matrix(rotation).as_quat()
        name = f'frame_{index:08d}.png'
        rows.append(f'{index + 1} {qw} {qx} {qy} {qz} {" ".join(map(str, translation))} 1 {name}\n\n')
        points = (marker - center) @ cam_from_marker.T
        pixels = points[:, :2] * (480 / points[:, 2:]) + [320, 240]
        if outlier and index == count - 1:
            pixels += [-42, 24]
        transform = cv2.getPerspectiveTransform(image_corners, pixels.astype(np.float32))
        image = cv2.warpPerspective(aruco, transform, (640, 480), borderValue=255)
        assert cv2.imwrite(str(frames / name), image)
    (sparse / 'images.txt').write_text(''.join(rows))
    return sparse, frames, {'marker_id': 11, 'marker_size_m': size, 'T_world_marker': world_pose.tolist()}, scale, expected


@pytest.mark.parametrize('count,outlier', [(2, False), (5, True)])
def test_recovers_metric_scale_and_proper_pose(tmp_path, count, outlier):
    sparse, frames, anchor, scale, expected = _fixture(tmp_path, count, outlier=outlier)
    result = register(sparse, frames, **anchor)
    assert result['scale_m_per_unit'] == pytest.approx(scale, rel=.015)
    transform = np.asarray(result['T_world_source'])
    np.testing.assert_allclose(transform[:3, :3], expected[:3, :3], atol=.012)
    np.testing.assert_allclose(transform[:3, 3], expected[:3, 3], atol=.014)
    assert np.linalg.det(transform[:3, :3]) == pytest.approx(1)
    assert len(result['inlier_views']) == count - int(outlier)
    assert result['rejected_views'] == (['frame_00000004.png'] if outlier else [])


def test_stationary_or_missing_marker_blocks_metric_scale(tmp_path):
    sparse, frames, anchor, _, _ = _fixture(tmp_path, 3, stationary=True)
    with pytest.raises(WorkflowError, match='insufficient camera parallax'):
        register(sparse, frames, **anchor)
    with pytest.raises(WorkflowError, match='at least two registered views'):
        register(sparse, frames, **dict(anchor, marker_id=12))


def test_reflected_world_pose_is_rejected():
    reflection = np.diag([1, -1, 1, 1]).tolist()
    with pytest.raises(WorkflowError, match='proper rigid T_world_marker'):
        validate_anchor(marker_id=11, marker_size_m=.3, T_world_marker=reflection)
