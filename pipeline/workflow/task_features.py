"""Geometric contact descriptors of a compiled scene; no simulation steps or policy calls."""
from pathlib import Path

import numpy as np

from .engine import WorkflowError, member, read_json, sha256


def support_hull(points: np.ndarray) -> np.ndarray:
    values = sorted(set(map(tuple, np.asarray(points, dtype=float))))
    if len(values) < 3:
        return np.asarray(values).reshape(-1, 2)

    def cross(a, b, c):
        return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])

    lower, upper = [], []
    for sequence, hull in ((values, lower), (reversed(values), upper)):
        for point in sequence:
            while len(hull) >= 2 and cross(hull[-2], hull[-1], point) <= 0:
                hull.pop()
            hull.append(point)
    return np.asarray(lower[:-1]+upper[:-1], dtype=float)


def signed_edge_margin(hull: np.ndarray, point: np.ndarray) -> float | None:
    if len(hull) < 3:
        return None
    edges = np.roll(hull, -1, axis=0)-hull
    relative = np.asarray(point)-hull
    return float(np.min((edges[:, 0]*relative[:, 1]-edges[:, 1]*relative[:, 0]) / np.linalg.norm(edges, axis=1)))


def _points(model, data, body: int, group: int):
    import mujoco
    parts = []
    for g in np.flatnonzero(model.geom_bodyid == body):
        if int(model.geom_group[g]) != group or int(model.geom_type[g]) != int(mujoco.mjtGeom.mjGEOM_MESH):
            continue
        if group == 0 and not (int(model.geom_contype[g]) or int(model.geom_conaffinity[g])):
            continue
        mesh = int(model.geom_dataid[g])
        start, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, model.geom_quat[g])
        local = model.mesh_vert[start:start+count] @ rotation.reshape(3, 3).T + model.geom_pos[g]
        parts.append(local @ data.xmat[body].reshape(3, 3).T + data.xpos[body])
    if not parts:
        raise WorkflowError('Task descriptors require mesh visual and active mesh collision geometry')
    return np.concatenate(parts)


def describe(bundle_path: str | Path, *, support_band_m: float = .0005, support_band_fraction: float = .01) -> dict:
    import mujoco
    path = Path(bundle_path).resolve()
    document = read_json(path)
    if document.get('schema') != 'gen2sim_scene_bundle_v1' or len(document.get('asset_bindings', [])) != 1:
        raise WorkflowError('Task descriptors require one explicit bound asset in a scene bundle')
    if (not np.isfinite([support_band_m, support_band_fraction]).all()
            or support_band_m <= 0 or not 0 < support_band_fraction < .1):
        raise WorkflowError('Support band must be positive with fraction below0.1')
    binding = document['asset_bindings'][0]
    model = mujoco.MjModel.from_xml_path(str(member(path.parent, document['mjcf'])))
    if mujoco.__version__ != document['source_runtime']['mujoco']:
        raise WorkflowError('Descriptor runtime differs from source MuJoCo')
    data = mujoco.MjData(model)
    with np.load(member(path.parent, document['initial_state']), allow_pickle=False) as state:
        mujoco.mj_setState(model, data, state['integration'], mujoco.mjtState.mjSTATE_INTEGRATION)
    mujoco.mj_forward(model, data)
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, binding['body'])
    if body < 0:
        raise WorkflowError('Bound task body is absent')
    visual, collision = _points(model, data, body, 1), _points(model, data, body, 0)
    extents = np.ptp(visual, axis=0)
    if not np.isfinite(extents).all() or np.any(extents <= 0):
        raise WorkflowError('Visual geometry needs positive finite extents')
    band = max(support_band_m, support_band_fraction*float(extents[2]))
    floor = float(collision[:, 2].min())
    bottom = collision[collision[:, 2] <= floor+band]
    hull = support_hull(bottom[:, :2])
    span = np.ptp(hull, axis=0) if len(hull) else np.array([np.nan, np.nan])
    com = data.xipos[body].copy()
    margin = signed_edge_margin(hull, com[:2])
    return {'schema': 'gen2sim_task_contact_features_v1', 'status': 'PASS',
            'source_bundle': str(path), 'source_bundle_sha256': sha256(path),
            'scene_xml_sha256': sha256(member(path.parent, document['mjcf'])),
            'task': document['task'], 'slot': binding['slot'], 'body': binding['body'],
            'frame': 'Source-state MuJoCo world,+Z up', 'units': 'metres',
            'visual_extent_m': extents.tolist(), 'visual_slenderness': float(extents[2]/min(extents[:2])),
            'support_band_m': band, 'support_hull_xy_m': hull.tolist(), 'support_vertex_count': len(bottom),
            'support_min_span_m': float(min(span)) if np.isfinite(span).all() else None,
            'support_span_to_height': float(min(span)/extents[2]) if np.isfinite(span).all() else None,
            'assumed_com_world_m': com.tolist(), 'assumed_com_height_above_mesh_base_m': float(com[2]-floor),
            'assumed_com_signed_edge_margin_m': margin,
            'support_margin_to_height': margin/float(extents[2]) if margin is not None else None,
            'scope': 'Geometric near-base envelope and benchmark mass/inertia priors; mesh margin, actual contact forces and real-object mass are separate quantities.',
            'simulation_steps': 0, 'policy_queries': 0}
