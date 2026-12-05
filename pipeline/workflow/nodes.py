"""Existing-scene nodes. Simulation dependencies load only inside real consumers."""
from __future__ import annotations

import inspect
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

from .engine import Artifact, Context, NodeType, WorkflowError, member, read_json, sha256, write_json


def _parameters(value: dict, required: set[str]) -> None:
    if set(value) != required:
        raise WorkflowError(f'Parameter fields must be {sorted(required)}')


def _source_parameters(value: dict) -> None:
    _parameters(value,{'source'})
    if not isinstance(value['source'],str):
        raise WorkflowError('source must be a path string')


def _empty_parameters(value: dict) -> None:
    _parameters(value,set())


def _step_parameters(key: str):
    def check(value: dict) -> None:
        _parameters(value,{key})
        if type(value[key]) is not int or not 1 <= value[key] <= 64:
            raise WorkflowError(f'{key} must be an integer in 1..64 for this smoke consumer')
    return check


def _verify(document: dict, root: Path, schema: str, use: str | None = None) -> None:
    if document.get('schema') != schema or not document.get('files'):
        raise WorkflowError(f'Expected nonempty {schema} artifact')
    if use is not None and use not in document.get('allowed_uses',[]):
        raise WorkflowError(f'Source use is not admitted: {use}')
    if document.get('units') != 'm' or document.get('frame') != 'MuJoCo world, +Z up':
        raise WorkflowError('Scene units/frame must be explicitly canonicalized before import')
    for name, identity in document['files'].items():
        p = member(root,name)
        if not p.is_file() or p.stat().st_size != identity['bytes'] or sha256(p) != identity['sha256']:
            raise WorkflowError(f'Scene member identity differs: {name}')
    for key in ('mjcf','initial_state','initial_bank_state','bddl'):
        if document[key] not in document['files']:
            raise WorkflowError(f'Scene reference is unbound: {key}')


def _source_identity(parameters: dict, base: Path) -> object:
    source = (base / parameters['source']).resolve()
    document = read_json(source)
    _verify(document,source.parent,'gen2sim_scene_source_v1')
    return {'source':str(source),'manifest':sha256(source),'files':document['files']}


def _bundle_identity(parameters: dict, base: Path) -> object:
    source = (base / parameters['source']).resolve()
    document = read_json(source)
    _verify(document,source.parent,'gen2sim_scene_bundle_v1')
    return {'source':str(source),'manifest':sha256(source),'files':document['files']}


def import_scene(parameters: dict, inputs: dict[str, Artifact], context: Context) -> Artifact:
    path = (context.base / parameters['source']).resolve()
    document = read_json(path)
    _verify(document,path.parent,'gen2sim_scene_source_v1',context.use)
    for name in document['files']:
        target = member(context.output,name)
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(member(path.parent,name),target)
    write_json(context.output/'source.json',document)
    return Artifact('SceneSource',context.output,tuple(document['allowed_uses']))


def import_bundle(parameters: dict, inputs: dict[str, Artifact], context: Context) -> Artifact:
    path = (context.base / parameters['source']).resolve()
    document = read_json(path)
    _verify(document,path.parent,'gen2sim_scene_bundle_v1',context.use)
    for name in document['files']:
        target = member(context.output,name)
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(member(path.parent,name),target)
    write_json(context.output/'bundle.json',document)
    return Artifact('SceneBundle',context.output,tuple(document['allowed_uses']))


def package_scene(parameters: dict, inputs: dict[str, Artifact], context: Context) -> Artifact:
    source = inputs['source']
    document = read_json(source.root/'source.json')
    _verify(document,source.root,'gen2sim_scene_source_v1',context.use)
    for name in document['files']:
        target = member(context.output,name)
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(member(source.root,name),target)
    tree = ET.parse(member(context.output,document['mjcf']))
    for node in tree.getroot().iter():
        if 'file' in node.attrib and node.get('file') not in document['files']:
            raise WorkflowError(f'Unbound MJCF dependency: {node.get("file")}')
    document = dict(document,schema='gen2sim_scene_bundle_v1',public_release='HOLD')
    write_json(context.output/'bundle.json',document)
    return Artifact('SceneBundle',context.output,source.allowed_uses)


def _bundle(value: Artifact, use: str) -> dict:
    result = read_json(value.root/'bundle.json')
    _verify(result,value.root,'gen2sim_scene_bundle_v1',use)
    return result


def check_mujoco(parameters: dict, inputs: dict[str, Artifact], context: Context) -> Artifact:
    import mujoco
    import numpy as np

    artifact = inputs['bundle']
    document = _bundle(artifact,context.use)
    if mujoco.__version__ != document['source_runtime']['mujoco']:
        raise WorkflowError('MuJoCo runtime version differs from the scene source')
    model = mujoco.MjModel.from_xml_path(str(member(artifact.root,document['mjcf'])))
    data = mujoco.MjData(model)
    with np.load(member(artifact.root,document['initial_state']),allow_pickle=False) as state:
        integration = state['integration']
        flag = mujoco.mjtState.mjSTATE_INTEGRATION
        if len(integration) != mujoco.mj_stateSize(model,flag):
            raise WorkflowError('Integration state does not fit this MuJoCo model/runtime')
        mujoco.mj_setState(model,data,integration,flag)
        mujoco.mj_forward(model,data)
        data.qacc[:] = state['qacc']
    if model.nu < 1:
        raise WorkflowError('Expected an actuated complete robot scene')
    initial = data.qpos.copy()
    for _ in range(parameters['physics_substeps']):
        mujoco.mj_step(model,data)
    if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
        raise WorkflowError('Nonfinite physics state')
    report = {'status':'PASS','consumer':'mujoco_physics_diagnostic','mujoco':mujoco.__version__,
              'nq':model.nq,'nv':model.nv,'nu':model.nu,'nbody':model.nbody,'ngeom':model.ngeom,
              'physics_substeps':parameters['physics_substeps'],
              'physics_timestep_s':float(model.opt.timestep),
              'qpos_max_change':float(np.max(np.abs(data.qpos-initial))),
              'meaning':'Scene loading/state/physics diagnostic, not policy performance'}
    write_json(context.output/'report.json',report)
    return Artifact('PhysicsReport',context.output,artifact.allowed_uses)


def _runtime_semantics(document: dict) -> None:
    import importlib
    for name, expected in document['semantic_modules'].items():
        module = importlib.import_module(name)
        path = Path(inspect.getfile(module)).resolve()
        if sha256(path) != expected:
            raise WorkflowError(f'Installed task semantics differ from the scene contract: {name}')


def check_libero(parameters: dict, inputs: dict[str, Artifact], context: Context) -> Artifact:
    import mujoco
    import numpy as np
    from libero.libero.envs import OffScreenRenderEnv
    from robosuite.utils.transform_utils import quat2axisangle

    artifact = inputs['bundle']
    document = _bundle(artifact,context.use)
    if mujoco.__version__ != document['source_runtime']['mujoco']:
        raise WorkflowError('MuJoCo runtime version differs from the scene source')
    _runtime_semantics(document)
    task = document['task']
    env = OffScreenRenderEnv(bddl_file_name=str(member(artifact.root,document['bddl'])),
                            camera_heights=task['image_resolution'],camera_widths=task['image_resolution'],
                            control_freq=task['control_frequency_hz'],horizon=task['policy_horizon_controls'])
    try:
        env.seed(task['env_seed'])
        env.env.reset()
        tree = ET.parse(member(artifact.root,document['mjcf']))
        for node in tree.getroot().iter():
            if 'file' in node.attrib:
                node.set('file',str(member(artifact.root,node.get('file'))))
        # The installed object wrapper must reference the variant's actual collision geoms.
        # Update before reset: robosuite rebuilds geometry ID mappings during reset.
        for binding in document.get('asset_bindings',[]):
            obj = env.env.objects_dict[binding['slot']]
            prefix = obj.naming_prefix
            for key, attribute in (('contact_geoms','_contact_geoms'),('visual_geoms','_visual_geoms')):
                names = binding[key]
                if not names or any(not name.startswith(prefix) for name in names):
                    raise WorkflowError('Bound geometry names differ from the task object prefix')
                setattr(obj,attribute,[name[len(prefix):] for name in names])
        env.reset_from_xml_string(ET.tostring(tree.getroot(),encoding='unicode'))
        for binding in document.get('asset_bindings',[]):
            for name in binding['contact_geoms']+binding['visual_geoms']:
                env.sim.model.geom_name2id(name)
        bank = np.load(member(artifact.root,document['initial_bank_state']),allow_pickle=False)
        obs = env.set_init_state(bank)
        action = np.array([0.,0.,0.,0.,0.,0.,-1.])
        for _ in range(task['wait_controls']):
            obs,_,_,_ = env.step(action.tolist())
        data = {key:[] for key in ('main','wrist','proprio','actions','rewards','terminated','truncated','next_main','next_wrist','next_proprio')}
        def observation(value):
            main,wrist = value['agentview_image'],value['robot0_eye_in_hand_image']
            expected = (task['image_resolution'],task['image_resolution'],3)
            if main.shape != expected or wrist.shape != expected or main.dtype != np.uint8 or wrist.dtype != np.uint8:
                raise WorkflowError('Real LIBERO camera output violates the scene contract')
            proprio = np.r_[value['robot0_eef_pos'],quat2axisangle(value['robot0_eef_quat']),value['robot0_gripper_qpos']]
            if proprio.shape != (8,) or not np.isfinite(proprio).all():
                raise WorkflowError('Official body-quaternion proprio output differs')
            return main.copy(),wrist.copy(),proprio.copy()
        for step in range(parameters['control_steps']):
            before = observation(obs)
            obs,reward,done,info = env.step(action.tolist())
            after = observation(obs)
            official = bool(env.check_success())
            if bool(done) != official or not np.isfinite(reward):
                raise WorkflowError('Done/reward violates the original LIBERO predicate contract')
            for key,value in zip(('main','wrist','proprio'),before): data[key].append(value)
            for key,value in zip(('next_main','next_wrist','next_proprio'),after): data[key].append(value)
            data['actions'].append(action.copy())
            data['rewards'].append(float(reward))
            data['terminated'].append(official)
            data['truncated'].append(False)
            if done: break
        arrays = {key:np.asarray(value) for key,value in data.items()}
        np.savez_compressed(context.output/'transitions.npz',**arrays)
        report = {'status':'PASS','consumer':'libero_transition_batch','task':task,
                  'control_steps':len(data['actions']),'predicate_disagreements':0,
                  'images_phase':'LIBERO raw observations, before/after each actual control',
                  'proprio_contract':'eef position + body-quaternion axis-angle + gripper qpos',
                  'batch_shapes':{k:list(v.shape) for k,v in arrays.items()},
                  'policy_kind':'fixed no-op diagnostic actions; no VLA policy inference',
                  'asset_bindings':document.get('asset_bindings',[]),
                  'learning_scope':'Real transition-batch input smoke; no optimizer updates or policy-success claim'}
        write_json(context.output/'report.json',report)
    finally:
        env.close()
    return Artifact('TransitionBatch',context.output,artifact.allowed_uses)


def registry() -> dict[str, NodeType]:
    from .artifact_handoff import registry as handoff_registry
    from .controlled_video import registry as video_registry
    from .physics_profiles import registry as physics_registry
    from .annotation_nodes import registry as annotation_registry
    from .generated_nodes import generated_registry
    from .mesh_nodes import mesh_registry
    from .scene_background import background_registry
    from .room_video_nodes import registry as room_video_registry
    from .room_gaussian import registry as room_gaussian_registry
    from .gaussian_nodes import gaussian_registry
    from .texture_nodes import texture_registry
    from .consumer_nodes import registry as consumer_registry
    from .proxy_selection import registry as selection_registry
    from .learning_nodes import registry as learning_registry
    from .proposal_nodes import registry as proposal_registry
    from .static_admission import registry as static_admission_registry
    return {
        **static_admission_registry(),
        **handoff_registry(),
        **video_registry(),
        **physics_registry(),
        **annotation_registry(),
        **selection_registry(),
        **learning_registry(),
        **proposal_registry(),
        **consumer_registry(),
        **generated_registry(),
        **texture_registry(),
        **gaussian_registry(),
        **mesh_registry(),
        **background_registry(),
        **room_video_registry(),
        **room_gaussian_registry(),
        'import_scene':NodeType({},'SceneSource',import_scene,_source_parameters,_source_identity),
        'import_bundle':NodeType({},'SceneBundle',import_bundle,_source_parameters,_bundle_identity),
        'package_scene':NodeType({'source':'SceneSource'},'SceneBundle',package_scene,_empty_parameters),
        'check_mujoco':NodeType({'bundle':'SceneBundle'},'PhysicsReport',check_mujoco,_step_parameters('physics_substeps'),cacheable=False),
        'check_libero':NodeType({'bundle':'SceneBundle'},'TransitionBatch',check_libero,_step_parameters('control_steps'),cacheable=False),
    }
