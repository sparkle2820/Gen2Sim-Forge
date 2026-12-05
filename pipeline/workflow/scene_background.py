"""Registered user geometry with optional explicit static collision box priors.

This adapter consumes an existing reconstruction; it does not reconstruct, segment,
fit the room to the benchmark, or infer collision surfaces from a concave mesh.
"""
from __future__ import annotations

import shutil
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from .engine import Artifact, Context, NodeType, WorkflowError, member, sha256, write_json


UNIT_SCALE = {'m': 1., 'cm': .01, 'mm': .001}
PREFIX = 'workflow_scene_background'


def check_parameters(parameters: dict) -> None:
    required = {'mesh_path', 'source_units', 'T_world_source', 'provenance', 'allowed_uses'}
    if not required <= parameters.keys() or parameters.keys() - required - {'rgba', 'collision_mode', 'collision_boxes'}:
        raise WorkflowError('Scene background needs mesh_path, source_units, T_world_source, provenance and allowed_uses')
    if not isinstance(parameters['mesh_path'], str) or not parameters['mesh_path']:
        raise WorkflowError('Scene background mesh_path must be nonempty')
    if parameters['source_units'] not in UNIT_SCALE:
        raise WorkflowError('Scene background source_units must be m, cm or mm')
    try:
        transform = np.asarray(parameters['T_world_source'], dtype=float)
    except (TypeError, ValueError) as error:
        raise WorkflowError('Scene background needs a proper rigid T_world_source') from error
    if (transform.shape != (4, 4) or not np.isfinite(transform).all()
            or not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-10, rtol=0)
            or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-8, rtol=0)
            or not np.isclose(np.linalg.det(transform[:3, :3]), 1, atol=1e-8, rtol=0)):
        raise WorkflowError('Scene background needs a proper rigid T_world_source; translation is in metres')
    provenance = parameters['provenance']
    if not isinstance(provenance, dict) or any(not isinstance(provenance.get(key), str) or not provenance[key].strip()
                                              for key in ('source_kind', 'registration_source')):
        raise WorkflowError('Scene background needs source_kind and registration_source provenance')
    uses = parameters['allowed_uses']
    if not isinstance(uses, list) or not uses or any(not isinstance(use, str) or not use for use in uses):
        raise WorkflowError('Scene background needs explicit allowed_uses')
    try:
        rgba = np.asarray(parameters.get('rgba', [.65, .65, .65, 1.]), dtype=float)
    except (TypeError, ValueError) as error:
        raise WorkflowError('Scene background rgba must be four finite values in [0,1]') from error
    if rgba.shape != (4,) or not np.isfinite(rgba).all() or np.any((rgba < 0) | (rgba > 1)):
        raise WorkflowError('Scene background rgba must be four finite values in [0,1]')
    mode=parameters.get('collision_mode','disabled')
    boxes=parameters.get('collision_boxes',[])
    if mode not in ('disabled','explicit_boxes'):
        raise WorkflowError('Implicit whole-room mesh collision is unsupported; use explicit_boxes')
    if not isinstance(boxes,list) or (mode=='disabled' and boxes) or (mode=='explicit_boxes' and not boxes):
        raise WorkflowError('collision_boxes must be a nonempty list only with collision_mode explicit_boxes')
    for box in boxes:
        if not isinstance(box,dict) or set(box)!={'center_m','half_extents_m'}:
            raise WorkflowError('Each collision box needs world center_m and half_extents_m')
        try:
            center=np.asarray(box['center_m'],dtype=float)
            half=np.asarray(box['half_extents_m'],dtype=float)
        except (TypeError,ValueError) as error:
            raise WorkflowError('Collision boxes need finite metric triples and positive half extents') from error
        if center.shape!=(3,) or half.shape!=(3,) or not np.isfinite(center).all() or not np.isfinite(half).all() or np.any(half<=0):
            raise WorkflowError('Collision boxes need finite metric triples and positive half extents')


def external_identity(parameters: dict, base: Path) -> dict:
    import mujoco
    import trimesh
    path = (base / parameters['mesh_path']).resolve()
    if path.suffix.lower() not in {'.obj', '.ply', '.stl', '.glb'} or not path.is_file():
        raise WorkflowError('Scene background needs an existing OBJ, PLY, STL or self-contained GLB mesh')
    return {'source': {'bytes': path.stat().st_size, 'sha256': sha256(path)}, 'trimesh': trimesh.__version__,
            'mujoco': mujoco.__version__}


def run_background(parameters: dict, inputs: dict[str, Artifact], context: Context) -> Artifact:
    import mujoco
    import trimesh
    from .nodes import _bundle

    check_parameters(parameters)
    source = inputs['bundle']
    document = _bundle(source, context.use)
    if context.use not in parameters['allowed_uses']:
        raise WorkflowError('Scene background use is not admitted by its source')
    if document.get('scene_background'):
        raise WorkflowError('Scene already has an explicit background')
    if context.output.resolve().is_relative_to(source.root.resolve()):
        raise WorkflowError('Scene background output must be independent of its source bundle')
    if mujoco.__version__ != document['source_runtime']['mujoco']:
        raise WorkflowError('MuJoCo runtime version differs from the scene source')
    identity = external_identity(parameters, context.base)
    path = (context.base / parameters['mesh_path']).resolve()
    geometry = trimesh.load(path, process=False)
    if isinstance(geometry, trimesh.Scene):
        geometry = geometry.dump(concatenate=True)
    if not isinstance(geometry, trimesh.Trimesh) or not len(geometry.faces) or not np.isfinite(geometry.vertices).all():
        raise WorkflowError('Scene background needs finite triangle geometry')
    transform = np.asarray(parameters['T_world_source'], dtype=float)
    geometry.vertices = (np.asarray(geometry.vertices) * UNIT_SCALE[parameters['source_units']]) @ transform[:3, :3].T + transform[:3, 3]
    old_model = mujoco.MjModel.from_xml_path(str(member(source.root, document['mjcf'])))
    tree = ET.parse(member(source.root, document['mjcf']))
    root = tree.getroot()
    if root.find('worldbody') is None or any(item.get('name', '').startswith(PREFIX) for item in root.iter()):
        raise WorkflowError('Scene background needs a worldbody and unused background names')
    compiler=root.find('compiler')
    if (Path(document['mjcf']).parent!=Path('.') or
            (compiler is not None and (any(compiler.get(key,'') not in ('','.') for key in ('meshdir','assetdir'))
                                       or compiler.get('strippath','false')=='true'))):
        raise WorkflowError('Scene background requires normalized root-level MJCF without active meshdir/assetdir or strippath')
    for name in document['files']:
        target = member(context.output, name)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(member(source.root, name), target)
    directory = context.output / 'scene-background'
    directory.mkdir()
    geometry.export(directory / 'visual.obj', file_type='obj', include_texture=False)
    assets = root.find('asset')
    if assets is None:
        assets = ET.SubElement(root, 'asset')
    xml_path = member(context.output, document['mjcf'])
    ET.SubElement(assets, 'mesh', name=PREFIX + '_mesh', file='scene-background/visual.obj', inertia='shell')
    ET.SubElement(root.find('worldbody'), 'geom', name=PREFIX + '_visual', type='mesh', mesh=PREFIX + '_mesh',
                  group='1', contype='0', conaffinity='0', density='0',
                  rgba=' '.join(format(float(x), '.17g') for x in parameters.get('rgba', [.65, .65, .65, 1.])))
    collision_names=[]
    numbers=lambda values:' '.join(format(float(x),'.17g') for x in values)
    for index,box in enumerate(parameters.get('collision_boxes',[])):
        name=PREFIX+f'_box{index:03d}';collision_names.append(name)
        ET.SubElement(root.find('worldbody'),'geom',name=name,type='box',pos=numbers(box['center_m']),
                      size=numbers(box['half_extents_m']),group='0',contype='1',conaffinity='1',density='0',rgba='0 0 0 0')
    tree.write(xml_path, encoding='unicode')
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    preserved = ('body_mass', 'body_inertia', 'body_ipos', 'body_iquat', 'body_pos', 'body_quat',
                 'jnt_type', 'jnt_qposadr', 'jnt_dofadr', 'actuator_ctrlrange', 'actuator_gainprm',
                 'actuator_biasprm', 'cam_pos', 'cam_quat', 'site_pos', 'site_quat')
    for field in preserved:
        if not np.array_equal(getattr(old_model, field), getattr(model, field)):
            raise WorkflowError(f'Scene background changed preserved compiled property: {field}')
    if (old_model.nq, old_model.nv, old_model.nu, old_model.nbody) != (model.nq, model.nv, model.nu, model.nbody):
        raise WorkflowError('Scene background changed generalized state/action/body dimensions')
    if collision_names:
        data=mujoco.MjData(model)
        with np.load(member(context.output,document['initial_state']),allow_pickle=False) as state:
            mujoco.mj_setState(model,data,state['integration'],mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(model,data)
        ids={mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,name) for name in collision_names}
        for contact in data.contact:
            pair=(int(contact.geom1),int(contact.geom2))
            if any(g in ids for g in pair) and any(g not in ids and model.body_weldid[model.geom_bodyid[g]]!=0 for g in pair):
                raise WorkflowError('Explicit room collision box contacts a dynamic body at the declared initial state')
    document['scene_background'] = {
        'schema': 'gen2sim_scene_background_v1', 'source': identity['source'],
        'source_units': parameters['source_units'], 'T_world_source': transform.tolist(),
        'transform_contract': 'p_world_m = R_world_source @ (p_source * source_unit_to_m) + t_world_m',
        'provenance': parameters['provenance'], 'world_bounds_m': geometry.bounds.tolist(),
        'visual_geoms': [PREFIX + '_visual'], 'collision_mode': parameters.get('collision_mode','disabled'),
        'collision_boxes': parameters.get('collision_boxes',[]), 'collision_geoms': collision_names,
        'collision_validation': 'no new dynamic-body contacts at declared integration state; other bank entries and static overlaps unverified' if collision_names else 'disabled',
        'collision_physics': 'explicit axis-aligned world-metre box priors; inherited MJCF contact parameters, not measured room physics' if collision_names else None,
        'excluded_from_movable_targets': True, 'appearance': 'solid_colour_geometry_only',
        'preserved_compiled_arrays': list(preserved),
        'scope': 'User-provided static reconstruction registered to benchmark world; benchmark task/support/robot/cameras retained',
    }
    document['allowed_uses'] = [use for use in document['allowed_uses'] if use in parameters['allowed_uses']]
    document['files'] = {p.relative_to(context.output).as_posix(): {'bytes': p.stat().st_size, 'sha256': sha256(p)}
                         for p in sorted(context.output.rglob('*')) if p.is_file() and p.name != 'bundle.json'}
    write_json(context.output / 'bundle.json', document)
    return Artifact('SceneBundle', context.output, tuple(document['allowed_uses']))


def background_registry() -> dict[str, NodeType]:
    return {'attach_scene_background': NodeType({'bundle': 'SceneBundle'}, 'SceneBundle', run_background,
                                               check_parameters, external_identity)}
