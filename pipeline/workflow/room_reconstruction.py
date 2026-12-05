"""Local room-video reconstruction in the arbitrary COLMAP world frame."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from .engine import WorkflowError, sha256, write_json


PYCOLMAP_VERSION = '4.2.1'
CPU_THREADS = 4
SIFT_FEATURE_LIMIT = 4096


def _sample_frames(video: Path, frames: Path, frame_count: int, max_side: int) -> tuple[dict, list[dict]]:
    import cv2

    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        capture.release()
        raise WorkflowError(f'OpenCV could not open room video: {video.name}')
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        reported_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        frame_total = int(reported_count) if np.isfinite(reported_count) and reported_count > 0 else 0
        if not frame_total:
            while capture.grab():
                frame_total += 1
            if not capture.open(str(video)):
                raise WorkflowError(f'OpenCV could not reopen room video: {video.name}')
        if frame_total < 3:
            raise WorkflowError('Room video must contain at least three decodable frames')
        selected = iter(np.linspace(0, frame_total - 1, min(frame_count, frame_total)).round().astype(int))
        target_index = next(selected)
        records = []
        shape = None
        for index in range(frame_total):
            if not capture.grab():
                raise WorkflowError(f'Room video ended before frame {index} of {frame_total}')
            if index != target_index:
                continue
            ok, image = capture.retrieve()
            if not ok or image is None:
                raise WorkflowError(f'OpenCV could not decode room video frame {index}')
            height, width = image.shape[:2]
            if shape is not None and shape != (height, width):
                raise WorkflowError('Room video samples need a consistent resolution for shared intrinsics')
            shape = height, width
            if max(shape) > max_side:
                factor = max_side / max(shape)
                image = cv2.resize(image, (max(1, round(width * factor)), max(1, round(height * factor))),
                                   interpolation=cv2.INTER_AREA)
            name = f'frame_{index:08d}.jpg'
            ok, encoded = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if not ok:
                raise WorkflowError(f'OpenCV could not encode sampled frame {index}')
            (frames / name).write_bytes(encoded.tobytes())
            records.append({'name': name, 'frame_index': index,
                            'time_s': index / fps if np.isfinite(fps) and fps > 0 else None,
                            'width': image.shape[1], 'height': image.shape[0]})
            target_index = next(selected, None)
            if target_index is None:
                break
    finally:
        capture.release()
    return {'name': video.name, 'bytes': video.stat().st_size, 'sha256': sha256(video),
            'frame_count': frame_total, 'opencv_reported_frame_count': int(reported_count)
            if np.isfinite(reported_count) and reported_count > 0 else None,
            'nominal_fps': fps if np.isfinite(fps) and fps > 0 else None,
            'sample_time_basis': 'source frame index divided by nominal FPS',
            'opencv_version': cv2.__version__}, records


def _sparse_model(pycolmap, frames: Path, sparse: Path, work: Path, names: list[str],
                  timings: dict[str, float]):
    database = work / 'features.db'
    maps_path = work / 'models'
    maps_path.mkdir()
    start = perf_counter()
    pycolmap.extract_features(
        database, frames, image_names=names, camera_mode=pycolmap.CameraMode.SINGLE,
        reader_options=pycolmap.ImageReaderOptions(camera_model='SIMPLE_RADIAL'),
        extraction_options=pycolmap.FeatureExtractionOptions(
            num_threads=CPU_THREADS, sift={'max_num_features': SIFT_FEATURE_LIMIT}),
        device=pycolmap.Device.cpu,
    )
    timings['sift_extraction'] = perf_counter() - start
    start = perf_counter()
    pycolmap.match_exhaustive(database, matching_options=pycolmap.FeatureMatchingOptions(
        num_threads=CPU_THREADS), device=pycolmap.Device.cpu)
    timings['exhaustive_matching'] = perf_counter() - start
    start = perf_counter()
    models = pycolmap.incremental_mapping(
        database, frames, maps_path, options=pycolmap.IncrementalPipelineOptions(
            num_threads=CPU_THREADS, ba_use_gpu=False, random_seed=0),
    )
    timings['incremental_mapping'] = perf_counter() - start
    components = [{'id': index, 'registered_frames': model.num_reg_images(), 'points3d': model.num_points3D()}
                  for index, model in sorted(models.items())]
    if not components:
        raise WorkflowError('COLMAP found no camera component. Capture overlapping views with camera translation.')
    largest = max(components, key=lambda component: (component['registered_frames'], component['points3d']))
    if largest['registered_frames'] < 3 or largest['points3d'] < 20:
        raise WorkflowError('COLMAP found insufficient registered views or triangulated points for room geometry')
    model = models[largest['id']]
    sparse.mkdir()
    model.write(sparse)
    return model, {'registered_frames': largest['registered_frames'], 'points3d': largest['points3d'],
                   'mean_reprojection_error_px': model.compute_mean_reprojection_error(),
                   'component_count': len(components), 'selected_component': largest['id'],
                   'components': components, 'camera_model': 'SIMPLE_RADIAL', 'camera_mode': 'SINGLE',
                   'feature_matching': 'SIFT exhaustive', 'sift_max_features': SIFT_FEATURE_LIMIT}


def _plane_inliers(points: np.ndarray, threshold: float, rng: np.random.Generator) -> np.ndarray:
    best = np.zeros(len(points), dtype=bool)
    for _ in range(12):
        samples = points[rng.integers(len(points), size=(32, 3))]
        normals = np.cross(samples[:, 1] - samples[:, 0], samples[:, 2] - samples[:, 0])
        norm = np.linalg.norm(normals, axis=1)
        valid = norm > threshold ** 2
        normals = normals[valid] / norm[valid, None]
        if not len(normals):
            continue
        offsets = np.einsum('ij,ij->i', samples[valid, 0], normals)
        inliers = abs(points @ normals.T - offsets) <= threshold
        support = inliers.sum(axis=0)
        index = support.argmax()
        if support[index] > best.sum():
            best = inliers[:, index]
    return best


def _planar_mesh(model, destination: Path) -> dict:
    from scipy.spatial import Delaunay, QhullError, cKDTree
    import trimesh

    tracked_points = (model.points3D[point_id] for point_id in sorted(model.points3D))
    source_points = [point.xyz for point in tracked_points
                     if point.track.length() >= 3 and np.isfinite(point.xyz).all()
                     and np.isfinite(point.error) and point.error <= 2.0]
    if len(source_points) < 20:
        raise WorkflowError('Room surface fitting requires at least 20 triangulated points supported by three views')
    points = np.asarray(source_points)
    q05, q95 = np.quantile(points, [.05, .95], axis=0)
    scene_diameter = float(np.linalg.norm(q95 - q05))
    if scene_diameter <= 0:
        raise WorkflowError('Triangulated room points have zero spatial extent')
    # Use scene-relative tolerances because the sparse reconstruction has no metric scale.
    threshold = .006 * scene_diameter
    min_inliers = max(20, int(.02 * len(points)))
    rng = np.random.default_rng(0)
    meshes = []
    patches = []
    for _ in range(8):
        if len(points) < min_inliers:
            break
        inliers = _plane_inliers(points, threshold, rng)
        if inliers.sum() < min_inliers:
            break
        support = points[inliers]
        center = support.mean(axis=0)
        _, singular, basis = np.linalg.svd(support - center, full_matrices=False)
        points = points[~inliers]
        if singular[1] / np.sqrt(len(support)) < threshold:
            continue
        xy = np.unique((support - center) @ basis[:2].T, axis=0)
        if len(xy) < min_inliers:
            continue
        try:
            faces = Delaunay(xy).simplices
        except QhullError:
            continue
        # Reject edges much larger than typical observed sampling, including edges across scan holes.
        neighbors, _ = cKDTree(xy).query(xy, k=4)
        max_edge = min(4. * float(np.quantile(neighbors[:, -1], .75)), .2 * scene_diameter)
        triangles = xy[faces]
        edges = np.linalg.norm(triangles - np.roll(triangles, 1, axis=1), axis=2)
        faces = faces[edges.max(axis=1) <= max_edge]
        if not len(faces):
            continue
        used, reverse = np.unique(faces, return_inverse=True)
        mesh = trimesh.Trimesh(vertices=center + xy[used] @ basis[:2],
                               faces=reverse.reshape(-1, 3), process=False)
        meshes.append(mesh)
        normal = np.cross(basis[0], basis[1])
        residuals = abs((support - center) @ normal)
        # Avoid turning the same surface's nearby triangulation noise into parallel patches.
        nearby = abs((points - center) @ normal) <= 2 * threshold
        points = points[~nearby]
        patches.append({'point_support': len(support), 'center': center.tolist(), 'normal': normal.tolist(),
                        'point_to_plane_p90': float(np.quantile(residuals, .9)), 'maximum_triangle_edge': max_edge,
                        'near_plane_points_rejected': int(nearby.sum()),
                        'area_in_source_units_squared': float(mesh.area), 'vertices': len(mesh.vertices),
                        'faces': len(mesh.faces)})
    if not meshes:
        raise WorkflowError('No sufficiently supported planar room surface could be triangulated')
    mesh = trimesh.util.concatenate(meshes)
    mesh.export(destination, file_type='obj', include_texture=False)
    return {'mode': 'planes', 'method': 'RANSAC planar patches and edge-filtered Delaunay triangulation',
            'source_point_filter': {'minimum_track_length': 3, 'max_reprojection_error_px': 2.0},
            'eligible_points': len(source_points), 'vertices': len(mesh.vertices), 'faces': len(mesh.faces),
            'plane_inlier_threshold': threshold, 'patches': patches}


def _dense_mesh(pycolmap, work: Path, sparse: Path, frames: Path, destination: Path, max_side: int) -> dict:
    import trimesh

    dense = work / 'dense'
    points = dense / 'fused.ply'
    surface = dense / 'surface.ply'
    pycolmap.undistort_images(dense, sparse, frames, num_threads=CPU_THREADS, num_patch_match_src_images=12)
    pycolmap.patch_match_stereo(dense, options=pycolmap.PatchMatchOptions(
        max_image_size=max_side, gpu_index='0', cache_size=2.0, num_threads=CPU_THREADS))
    fused = pycolmap.stereo_fusion(points, dense, output_type='ply',
        options=pycolmap.StereoFusionOptions(num_threads=CPU_THREADS, use_cache=True, cache_size=2.0))
    if fused.num_points3D() < 20:
        raise WorkflowError('COLMAP stereo fusion produced insufficient dense room points')
    pycolmap.poisson_meshing(points, surface, options=pycolmap.PoissonMeshingOptions(depth=9, num_threads=CPU_THREADS))
    mesh = trimesh.load(surface, process=False)
    if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
        raise WorkflowError('COLMAP Poisson meshing did not produce finite triangle geometry')
    mesh.export(destination, file_type='obj', include_texture=False)
    return {'mode': 'dense', 'method': 'COLMAP CUDA PatchMatch, stereo fusion, Poisson meshing',
            'fused_points': fused.num_points3D(), 'vertices': len(mesh.vertices), 'faces': len(mesh.faces)}


def reconstruct(video: Path, output: Path, *, frame_count: int = 24, max_side: int = 960,
                geometry_mode: str = 'planes') -> dict:
    """Write sampled frames, a sparse model, raw geometry, and a JSON reconstruction receipt."""
    if type(frame_count) is not int or frame_count < 3 or type(max_side) is not int or max_side < 32:
        raise WorkflowError('Room reconstruction needs frame_count >= 3 and max_side >= 32')
    if geometry_mode not in ('planes', 'dense'):
        raise WorkflowError('Room reconstruction geometry_mode must be planes or dense')
    if not video.is_file():
        raise WorkflowError(f'Room video file does not exist: {video}')
    try:
        import pycolmap
    except ImportError as error:
        raise WorkflowError(f'Room video reconstruction requires optional PyCOLMAP {PYCOLMAP_VERSION}') from error
    if pycolmap.__version__ != PYCOLMAP_VERSION:
        raise WorkflowError(f'Room reconstruction expects PyCOLMAP {PYCOLMAP_VERSION}, found {pycolmap.__version__}')
    if geometry_mode == 'dense' and not pycolmap.has_cuda:
        raise WorkflowError('Dense room reconstruction requires the CUDA-enabled PyCOLMAP package')
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise WorkflowError('Room reconstruction needs an empty output directory')
    frames, sparse, raw_mesh = output / 'frames', output / 'sparse', output / 'room_raw.obj'
    frames.mkdir()
    start = perf_counter()
    metadata, records = _sample_frames(video, frames, frame_count, max_side)
    timings = {'frame_sampling': perf_counter() - start}
    with TemporaryDirectory(prefix='colmap-work-', dir=output) as temporary:
        work = Path(temporary)
        model, sparse_report = _sparse_model(pycolmap, frames, sparse, work, [item['name'] for item in records], timings)
        registered = {model.images[image_id].name: int(image_id) for image_id in model.reg_image_ids()}
        for item in records:
            item['registered'] = item['name'] in registered
            item['colmap_image_id'] = registered.get(item['name'])
        start = perf_counter()
        geometry = (_planar_mesh(model, raw_mesh) if geometry_mode == 'planes'
                    else _dense_mesh(pycolmap, work, sparse, frames, raw_mesh, max_side))
        timings['surface_reconstruction'] = perf_counter() - start
    report = {'schema_version': 1, 'source_video': metadata, 'sampled_frames': records,
              'sparse': sparse_report, 'geometry': geometry, 'timings_s': timings,
              'coordinates': {'frame': 'COLMAP reconstruction world', 'unit': 'arbitrary'},
              'runtime': {'pycolmap': pycolmap.__version__, 'sparse_device': 'cpu', 'sparse_threads': CPU_THREADS},
              'artifacts': {'frames': frames.name, 'sparse': sparse.name, 'raw_mesh': raw_mesh.name}}
    write_json(output / 'reconstruction.json', report)
    return report
