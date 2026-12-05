"""Reconstruct a metric room once and attach it to one or more benchmark scenes."""
from pathlib import Path
import hashlib
import shutil
from tempfile import TemporaryDirectory

import numpy as np

from .engine import (Artifact, Context, NodeType, WorkflowError, member, read_json, sha256,
                     tree_identity, write_json)
from .scene_background import check_parameters as check_background, run_background


_IDENTITY = np.eye(4).tolist()
_ROOM_FILE = 'room_metres.obj'
_MANIFEST = 'room.json'
_MIN_TRACK_LENGTH = 3
_MAX_REPROJECTION_ERROR_PX = 2.0
_MAX_GAUSSIAN_POINTS = 100_000
_SPLAT_NEIGHBOURS = 3


def _registration_parameters(p):
    return {'mesh_path': _ROOM_FILE, 'source_units': 'm',
            'T_world_source': p['T_world_marker'],
            'provenance': {'source_kind': 'room_video', 'registration_source': 'metric_aruco_anchor'},
            'allowed_uses': p['allowed_uses']}


def _check_scan(p):
    required = {'video_path', 'marker_id', 'marker_size_m', 'T_world_marker', 'allowed_uses'}
    if not required <= p.keys() or p.keys() - required - {'frame_count', 'max_side', 'geometry_mode'}:
        raise WorkflowError('Room video requires a video, a metric marker and its pose in the benchmark world')
    if not isinstance(p['video_path'], str) or not p['video_path']:
        raise WorkflowError('Room video path must be nonempty')
    if type(p['marker_id']) is not int or not 0 <= p['marker_id'] < 50:
        raise WorkflowError('Room video marker ID must be in DICT_4X4_50')
    if (type(p['marker_size_m']) not in (float, int)
            or not np.isfinite(p['marker_size_m']) or p['marker_size_m'] <= 0):
        raise WorkflowError('Room video marker side must be in positive metres')
    if type(p.get('frame_count', 24)) is not int or not 8 <= p.get('frame_count', 24) <= 120:
        raise WorkflowError('Room video frame_count must be between 8 and 120')
    if type(p.get('max_side', 960)) is not int or not 320 <= p.get('max_side', 960) <= 1920:
        raise WorkflowError('Room video max_side must be between 320 and 1920')
    if p.get('geometry_mode', 'planes') not in ('planes', 'dense'):
        raise WorkflowError('Room video geometry_mode must be planes or dense')
    check_background(_registration_parameters(p))


def _scan_identity(p, base):
    path = (base / p['video_path']).resolve()
    if not path.is_file():
        raise WorkflowError('Room scan requires an existing video file')
    try:
        import pycolmap
    except ImportError as exc:
        raise WorkflowError('Room scan requires the optional PyCOLMAP runtime; see workflow README') from exc
    import cv2
    import trimesh
    return {'video_sha256': sha256(path), 'bytes': path.stat().st_size,
            'pycolmap': pycolmap.__version__, 'pycolmap_has_cuda': bool(pycolmap.has_cuda),
            'opencv': cv2.__version__, 'trimesh': trimesh.__version__}


def _run_scan(p, inputs, context):
    import trimesh
    from .room_reconstruction import reconstruct
    from .room_registration import register

    if context.use not in p['allowed_uses']:
        raise WorkflowError('Room video use is not admitted by its source')
    identity = _scan_identity(p, context.base)
    with TemporaryDirectory(prefix='reconstruction-', dir=context.output) as tmp:
        work = Path(tmp)
        report = reconstruct((context.base / p['video_path']).resolve(), work,
                             frame_count=p.get('frame_count', 24), max_side=p.get('max_side', 960),
                             geometry_mode=p.get('geometry_mode', 'planes'))
        registration = register(work / 'sparse', work / 'frames', marker_id=p['marker_id'],
                                marker_size_m=p['marker_size_m'], T_world_marker=p['T_world_marker'])
        mesh = trimesh.load(work / 'room_raw.obj', force='mesh', process=False)
        if len(mesh.faces) < 1 or not np.isfinite(mesh.vertices).all():
            raise WorkflowError('Room scan produced no finite triangle surface')
        mesh.vertices = np.asarray(mesh.vertices) * registration['scale_m_per_unit']
        mesh.export(context.output / _ROOM_FILE, file_type='obj', include_texture=False)
        shutil.copytree(work / 'frames', context.output / 'frames')
        shutil.copytree(work / 'sparse', context.output / 'sparse')
    write_json(context.output / _MANIFEST, {
        'schema': 'gen2sim_registered_room_video_v1', 'mesh': _ROOM_FILE,
        'mesh_sha256': sha256(context.output / _ROOM_FILE), 'source_units': 'm',
        'video': identity, 'reconstruction': report, 'registration': registration,
        'gaussian_input': {'images': 'frames', 'colmap_model': 'sparse',
                           'coordinates': 'original COLMAP coordinates; apply registration to both cameras and Gaussians'},
        'allowed_uses': p['allowed_uses'],
    })
    return Artifact('RegisteredRoom', context.output, tuple(p['allowed_uses']))


def _check_attach(p):
    if p.keys() - {'rgba', 'collision_mode', 'collision_boxes'}:
        raise WorkflowError('Registered room attachment accepts only appearance and explicit collision options')
    check_background({**_registration_parameters({'T_world_marker': _IDENTITY, 'allowed_uses': ['validate']}), **p})


def _run_attach(p, inputs, context):
    room = inputs['room']
    doc = read_json(room.root / _MANIFEST)
    mesh = member(room.root, doc['mesh'])
    if (doc['schema'] != 'gen2sim_registered_room_video_v1' or doc['source_units'] != 'm'
            or doc['mesh_sha256'] != sha256(mesh)):
        raise WorkflowError('Registered room mesh does not match its scan manifest')
    parameters = _registration_parameters({'T_world_marker': doc['registration']['T_world_source'],
                                           'allowed_uses': list(room.allowed_uses)})
    parameters['mesh_path'] = str(mesh.resolve())
    parameters['provenance'].update({
        'scan_manifest_sha256': sha256(room.root / _MANIFEST),
        'video_sha256': doc['video']['video_sha256'],
        'scale_m_per_unit': doc['registration']['scale_m_per_unit'],
        'metric_anchor': 'known-size ArUco marker in benchmark world',
    })
    return run_background({**parameters, **p}, {'bundle': inputs['bundle']}, context)


def _check_gaussian_attach(p):
    if p.keys() - {'renderer'} or p.get('renderer', 'gs_playground') not in ('gs_playground', 'gsplat'):
        raise WorkflowError('Registered room Gaussian renderer must be gs_playground or gsplat')


def _registered_room(room: Artifact) -> tuple[dict, Path, Path]:
    doc = read_json(room.root / _MANIFEST)
    gaussian = doc.get('gaussian_input', {})
    if (doc.get('schema') != 'gen2sim_registered_room_video_v1'
            or doc.get('source_units') != 'm'
            or not isinstance(doc.get('allowed_uses'), list)
            or tuple(doc['allowed_uses']) != room.allowed_uses
            or gaussian.get('coordinates')
            != 'original COLMAP coordinates; apply registration to both cameras and Gaussians'):
        raise WorkflowError('Expected a registered room with its original COLMAP Gaussian inputs')
    frames = member(room.root, gaussian.get('images', ''))
    sparse = member(room.root, gaussian.get('colmap_model', ''))
    if not frames.is_dir() or not sparse.is_dir():
        raise WorkflowError('Registered room is missing sampled frames or its sparse COLMAP model')
    mesh = member(room.root, doc.get('mesh', ''))
    if not mesh.is_file() or doc.get('mesh_sha256') != sha256(mesh):
        raise WorkflowError('Registered room mesh does not match its scan manifest')
    registration = doc.get('registration', {})
    transform = np.asarray(registration.get('T_world_source'), dtype=float)
    scale = registration.get('scale_m_per_unit')
    if (transform.shape != (4, 4) or not np.isfinite(transform).all()
            or not np.allclose(transform[3], [0, 0, 0, 1], rtol=0, atol=1e-10)
            or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), rtol=0, atol=1e-8)
            or not np.isclose(np.linalg.det(transform[:3, :3]), 1, rtol=0, atol=1e-8)
            or isinstance(scale, bool) or not isinstance(scale, (float, int))
            or not np.isfinite(scale) or scale <= 0):
        raise WorkflowError('Registered room has no valid metric source-to-world similarity')
    return doc, frames, sparse


def _room_gaussians(room: Artifact, output: Path, renderer: str) -> Path:
    from scipy.spatial import cKDTree
    from .gaussian_nodes import helpers
    from .gaussian_worker import srgb_to_linear

    try:
        import pycolmap
    except ImportError as exc:
        raise WorkflowError('Registered room Gaussian attachment requires the optional PyCOLMAP runtime') from exc

    doc, frames, sparse = _registered_room(room)
    model = pycolmap.Reconstruction(sparse)
    eligible = [(point_id, point) for point_id, point in sorted(model.points3D.items())
                if point.track.length() >= _MIN_TRACK_LENGTH
                and np.isfinite(point.xyz).all() and np.isfinite(point.error)
                and point.error <= _MAX_REPROJECTION_ERROR_PX
                and np.asarray(point.color).shape == (3,)]
    if len(eligible) < _SPLAT_NEIGHBOURS + 1:
        raise WorkflowError('Registered room has too few robust coloured sparse points for Gaussian splats')
    eligible_count = len(eligible)
    if len(eligible) > _MAX_GAUSSIAN_POINTS:
        selected = np.linspace(0, len(eligible) - 1, _MAX_GAUSSIAN_POINTS, dtype=np.int64)
        eligible = [eligible[index] for index in selected]
    point_ids = np.asarray([point_id for point_id, _ in eligible], dtype=np.uint64)
    source_points = np.asarray([point.xyz for _, point in eligible], dtype=float)
    colors_srgb = np.asarray([point.color for _, point in eligible], dtype=float) / 255.0
    registration = doc['registration']
    transform = np.asarray(registration['T_world_source'], dtype=float)
    scale = float(registration['scale_m_per_unit'])
    # Registration owns the only unit conversion: p_world = scale * R @ p_source + t.
    world_points = scale * (source_points @ transform[:3, :3].T) + transform[:3, 3]
    distances, _ = cKDTree(world_points).query(world_points, k=_SPLAT_NEIGHBOURS + 1)
    neighbour_scale = .62 * np.median(distances[:, 1:], axis=1)
    lower, upper = np.quantile(neighbour_scale, [.05, .95])
    radii = np.clip(neighbour_scale, lower, upper).astype('f4')
    if not np.isfinite(radii).all() or np.any(radii <= 0):
        raise WorkflowError('Registered room sparse points do not yield positive neighbour splat scales')

    helpers()
    from appearance_gsplat_artifact import COLOR_DIRECT_RGB, write_gsplat_npz_v2
    artifact = output / 'gaussians.npz'
    count = len(world_points)
    artifact_sha = write_gsplat_npz_v2(
        artifact, color_encoding=COLOR_DIRECT_RGB,
        means_splat_m=world_points.astype('f4'),
        quats_wxyz=np.tile(np.array([1, 0, 0, 0], dtype='f4'), (count, 1)),
        scales_m=np.repeat(radii[:, None], 3, axis=1),
        opacities=np.full(count, .94, dtype='f4'),
        sh_coefficients=srgb_to_linear(colors_srgb).astype('f4')[:, None, :],
    )
    reconstruction_frames = {row['name']: row for row in doc['reconstruction']['sampled_frames']
                             if row.get('registered')}
    frame_evidence = []
    for name in sorted(reconstruction_frames):
        frame = member(frames, name)
        if not frame.is_file():
            raise WorkflowError(f'Registered room sampled frame is missing: {name}')
        row = reconstruction_frames[name]
        frame_evidence.append({'name': name, 'frame_index': row['frame_index'],
                               'colmap_image_id': row['colmap_image_id'], 'sha256': sha256(frame)})
    manifest = room.root / _MANIFEST
    write_json(output / 'source.json', {
        'schema': 'gen2sim_static_room_gaussian_v1', 'artifact': artifact.name,
        'artifact_sha256': artifact_sha, 'coordinates': 'mujoco_world_m', 'renderer': renderer,
        'allowed_uses': list(room.allowed_uses),
        'provenance': {
            'kind': 'registered coloured COLMAP sparse points; fixed appearance, no learned fitting',
            'registered_room_manifest_sha256': sha256(manifest),
            'source_video_sha256': doc['video']['video_sha256'],
            'sparse_model_files': tree_identity(sparse), 'registered_frames': frame_evidence,
            'source_point_filter': {'minimum_track_length': _MIN_TRACK_LENGTH,
                                    'max_reprojection_error_px': _MAX_REPROJECTION_ERROR_PX},
            'eligible_point_count': eligible_count,
            'point_count': count, 'maximum_point_count': _MAX_GAUSSIAN_POINTS,
            'selection': 'ascending COLMAP point ID; evenly spaced deterministic cap when required',
            'selected_point_id_sha256': hashlib.sha256(point_ids.tobytes()).hexdigest(),
            'metric_transform': {'formula': 'p_world = scale * R @ p_source + t',
                                 'scale_m_per_unit': scale,
                                 'T_world_source': registration['T_world_source']},
            'splat_scale': {'method': '.62 * median distance to three nearest selected points, clipped p05-p95',
                            'minimum_m': float(radii.min()), 'maximum_m': float(radii.max())},
            'opacity': .94, 'color': 'PyCOLMAP point RGB converted sRGB to direct linear RGB',
            'world_bounds_m': [world_points.min(axis=0).tolist(), world_points.max(axis=0).tolist()],
        },
    })
    return output / 'source.json'


def _run_gaussian_attach(p, inputs, context):
    from .room_gaussian import attach_room_gaussian

    room = inputs['room']
    if context.use not in room.allowed_uses:
        raise WorkflowError('Registered room Gaussian use is not admitted by its source')
    renderer = p.get('renderer', 'gs_playground')
    with TemporaryDirectory(prefix='room-gaussian-', dir=context.output.parent) as temporary:
        source = _room_gaussians(room, Path(temporary), renderer)
        return attach_room_gaussian(
            {'source': source.name}, {'bundle': inputs['bundle']},
            Context(source.parent, context.output, context.use),
        )


def registry():
    return {
        'reconstruct_room_video': NodeType({}, 'RegisteredRoom', _run_scan, _check_scan, _scan_identity),
        'attach_registered_room': NodeType({'bundle': 'SceneBundle', 'room': 'RegisteredRoom'},
                                           'SceneBundle', _run_attach, _check_attach),
        'attach_registered_room_gaussian': NodeType(
            {'bundle': 'SceneBundle', 'room': 'RegisteredRoom'}, 'SceneBundle',
            _run_gaussian_attach, _check_gaussian_attach),
    }
