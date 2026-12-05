"""Registered static-room geometry, measured with the actual MuJoCo consumer."""
import copy
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest
import trimesh

from .engine import Artifact, Context, WorkflowError, sha256, write_json
from .scene_background import check_parameters, external_identity, run_background


@pytest.fixture
def scene(tmp_path):
    source = tmp_path / 'source'
    source.mkdir()
    (source / 'scene.xml').write_text('''<mujoco><option timestep=".002"/>
    <worldbody><geom name="support" type="plane" size="2 2 .1"/>
    <camera name="fixed" pos="1 0 1"/><body name="robot" pos="0 0 .2">
    <joint name="j" type="slide" axis="0 0 1"/><geom name="robot_shape" type="box" size=".05 .05 .05"/>
    <site name="target" pos=".1 0 0"/></body></worldbody><actuator><motor joint="j"/></actuator></mujoco>''')
    model = mujoco.MjModel.from_xml_path(str(source / 'scene.xml'))
    data = mujoco.MjData(model)
    flag = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(model, flag))
    mujoco.mj_getState(model, data, state, flag)
    np.savez(source / 'state.npz', integration=state, qacc=data.qacc)
    np.save(source / 'bank.npy', np.zeros(3))
    (source / 'task.bddl').write_text('original unchanged predicates')
    document = {'schema': 'gen2sim_scene_bundle_v1', 'allowed_uses': ['physics_diagnostic'],
                'units': 'm', 'frame': 'MuJoCo world, +Z up', 'mjcf': 'scene.xml', 'initial_state': 'state.npz',
                'initial_bank_state': 'bank.npy', 'bddl': 'task.bddl',
                'source_runtime': {'mujoco': mujoco.__version__}, 'task': {'language': 'original task'},
                'asset_bindings': [{'slot': 'movable', 'body': 'robot'}],
                'files': {p.name: {'bytes': p.stat().st_size, 'sha256': sha256(p)} for p in source.iterdir()}}
    write_json(source / 'bundle.json', document)
    # One geometry file contains disconnected floor and walls. It must remain visual-only.
    room = []
    for extents, center in [([4000, 4000, 50], [0, 0, -100]), ([4000, 50, 3000], [0, 2000, 1400]),
                            ([50, 4000, 3000], [-2000, 0, 1400])]:
        piece = trimesh.creation.box(extents=extents)
        piece.apply_translation(center)
        room.append(piece)
    trimesh.util.concatenate(room).export(tmp_path / 'room.obj')
    transform = np.eye(4)
    transform[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    transform[:3, 3] = [.25, -.4, .1]
    parameters = {'mesh_path': 'room.obj', 'source_units': 'mm', 'T_world_source': transform.tolist(),
                  'provenance': {'source_kind': 'synthetic_local_fixture', 'registration_source': 'known procedural metric frame'},
                  'allowed_uses': ['physics_diagnostic']}
    output = tmp_path / 'output'
    output.mkdir()
    return Artifact('SceneBundle', source, ('physics_diagnostic',)), parameters, Context(tmp_path, output, 'physics_diagnostic')


@pytest.mark.parametrize('planar', [False, True])
def test_room_registered_preserves_task_physics_and_relocation(scene, tmp_path, planar):
    source, parameters, context = scene
    if planar:
        surface = trimesh.Trimesh(vertices=[[-2000, -2000, -100], [2000, -2000, -100],
                                           [2000, 2000, -100], [-2000, 2000, -100]],
                                  faces=[[0, 1, 2], [0, 2, 3]], process=False)
        surface.export(context.base / 'room.obj')
    original = {p.name: sha256(p) for p in source.root.iterdir()}
    result = run_background(parameters, {'bundle': source}, context)
    document = json.loads((result.root / 'bundle.json').read_text())
    assert document['asset_bindings'] == [{'slot': 'movable', 'body': 'robot'}]
    assert document['task'] == {'language': 'original task'}
    assert document['scene_background']['excluded_from_movable_targets'] is True
    assert document['scene_background']['collision_mode'] == 'disabled'
    assert original == {p.name: sha256(p) for p in source.root.iterdir()}
    for name in ('state.npz', 'task.bddl'):
        assert sha256(result.root / name) == sha256(source.root / name)
    # Independent bounds oracle: transform every original vertex, without using adapter output.
    raw = trimesh.load(context.base / 'room.obj', process=False)
    transform = np.asarray(parameters['T_world_source'])
    expected = raw.vertices[:, [1, 0, 2]] * [-.001, .001, .001] + [.25, -.4, .1]
    fitted = trimesh.load(result.root / 'scene-background/visual.obj', process=False)
    np.testing.assert_allclose(fitted.bounds, [expected.min(0), expected.max(0)], atol=1e-8)
    moved = tmp_path / 'relocated'
    shutil.copytree(result.root, moved)
    old = mujoco.MjModel.from_xml_path(str(source.root / 'scene.xml'))
    new = mujoco.MjModel.from_xml_path(str(moved / 'scene.xml'))
    assert (old.nq, old.nv, old.nu, old.nbody) == (new.nq, new.nv, new.nu, new.nbody)
    geom_id = mujoco.mj_name2id(new, mujoco.mjtObj.mjOBJ_GEOM, 'workflow_scene_background_visual')
    assert new.geom_bodyid[geom_id] == 0
    assert new.geom_contype[geom_id] == new.geom_conaffinity[geom_id] == 0
    # Visual room geometry preserves the reference contacts and robot trajectory.
    data_old, data_new = mujoco.MjData(old), mujoco.MjData(new)
    for _ in range(150):
        mujoco.mj_step(old, data_old)
        mujoco.mj_step(new, data_new)
        np.testing.assert_array_equal(data_old.qpos, data_new.qpos)
        np.testing.assert_array_equal(data_old.qvel, data_new.qvel)
        assert data_old.ncon == data_new.ncon


@pytest.mark.parametrize('change', [
    {'T_world_source': np.diag([-1, 1, 1, 1]).tolist()},
    {'T_world_source': np.diag([2, 1, 1, 1]).tolist()},
    {'source_units': 'unknown'}, {'collision_mode': 'mesh'},
    {'provenance': {'source_kind': 'scan'}}, {'rgba': [1, 2, 3, 1]},
])
def test_ambiguous_registration_and_room_collision_rejected(scene, change):
    _, parameters, _ = scene
    parameters.update(change)
    with pytest.raises(WorkflowError):
        check_parameters(parameters)


def test_room_cache_identity_tracks_source_bytes(scene):
    _, parameters, context = scene
    before = external_identity(parameters, context.base)
    with (context.base / 'room.obj').open('a') as stream:
        stream.write('\n# changed source\n')
    assert external_identity(parameters, context.base) != before


def test_room_use_denied_and_second_background_rejected(scene, tmp_path):
    source, parameters, context = scene
    denied = copy.deepcopy(parameters)
    denied['allowed_uses'] = ['some_other_use']
    with pytest.raises(WorkflowError, match='not admitted'):
        run_background(denied, {'bundle': source}, context)
    result = run_background(parameters, {'bundle': source}, context)
    output = tmp_path / 'twice'
    output.mkdir()
    with pytest.raises(WorkflowError, match='already has'):
        run_background(parameters, {'bundle': result}, Context(tmp_path, output, context.use))


def test_explicit_obstacle_stops_motion_while_visual_background_does_not(scene,tmp_path):
    source,parameters,context=scene
    xml=source.root/'scene.xml'
    xml.write_text(xml.read_text().replace('<option timestep=".002"/>','<option timestep=".002" gravity="0 0 0"/>')
                   .replace('</worldbody>','<body name="probe" pos="0 -.8 .2"><freejoint name="probe_joint"/>'
                            '<geom type="box" size=".05 .05 .05"/></body></worldbody>'))
    document=json.loads((source.root/'bundle.json').read_text())
    document['files']['scene.xml']={'bytes':xml.stat().st_size,'sha256':sha256(xml)}
    write_json(source.root/'bundle.json',document)
    initial_model=mujoco.MjModel.from_xml_path(str(xml));initial=mujoco.MjData(initial_model)
    flag=mujoco.mjtState.mjSTATE_INTEGRATION
    integration=np.empty(mujoco.mj_stateSize(initial_model,flag))
    mujoco.mj_getState(initial_model,initial,integration,flag)
    np.savez(source.root/'state.npz',integration=integration,qacc=initial.qacc)
    document['files']['state.npz']={'bytes':(source.root/'state.npz').stat().st_size,'sha256':sha256(source.root/'state.npz')}
    write_json(source.root/'bundle.json',document)
    visual=run_background(parameters,{'bundle':source},context)
    collision_parameters=dict(parameters,collision_mode='explicit_boxes',collision_boxes=[
        {'center_m':[.35,-.8,.2],'half_extents_m':[.05,.2,.2]}])
    output=tmp_path/'collision';output.mkdir()
    physical=run_background(collision_parameters,{'bundle':source},Context(tmp_path,output,context.use))
    a=mujoco.MjModel.from_xml_path(str(visual.root/'scene.xml'))
    b=mujoco.MjModel.from_xml_path(str(physical.root/'scene.xml'))
    da,db=mujoco.MjData(a),mujoco.MjData(b)
    joint=mujoco.mj_name2id(a,mujoco.mjtObj.mjOBJ_JOINT,'probe_joint')
    qadr=int(a.jnt_qposadr[joint]);vadr=int(a.jnt_dofadr[joint])
    da.qvel[vadr]=db.qvel[vadr]=2
    contacted=False
    for _ in range(500):
        mujoco.mj_step(a,da);mujoco.mj_step(b,db)
        contacted|=bool(db.ncon)
    assert da.qpos[qadr]>1
    assert db.qpos[qadr]<.27
    assert contacted
    assert (a.nq,a.nv,a.nu,a.nbody)==(b.nq,b.nv,b.nu,b.nbody)
    receipt=json.loads((physical.root/'bundle.json').read_text())
    assert receipt['task']==document['task']
    assert receipt['asset_bindings']==document['asset_bindings']
    assert receipt['scene_background']['collision_boxes']==collision_parameters['collision_boxes']
    assert receipt['scene_background']['excluded_from_movable_targets'] is True
    assert all('..' not in element.get('file','') for element in ET.parse(output/'scene.xml').iter())


def test_explicit_collision_rejects_initial_dynamic_contact(scene):
    source,parameters,context=scene
    parameters.update(collision_mode='explicit_boxes',collision_boxes=[
        {'center_m':[0,0,.2],'half_extents_m':[.1,.1,.1]}])
    with pytest.raises(WorkflowError,match='contacts a dynamic body'):
        run_background(parameters,{'bundle':source},context)


@pytest.mark.parametrize('mode,boxes',[
    ('disabled',[{'center_m':[1,0,0],'half_extents_m':[1,1,1]}]),
    ('explicit_boxes',[]),
    ('explicit_boxes',[{'center_m':[1,0,0],'half_extents_m':[1,0,1]}]),
    ('explicit_boxes',[{'center_m':[float('nan'),0,0],'half_extents_m':[1,1,1]}]),
])
def test_collision_boxes_need_explicit_positive_metric_contract(scene,mode,boxes):
    _,parameters,_=scene
    parameters.update(collision_mode=mode,collision_boxes=boxes)
    with pytest.raises(WorkflowError):check_parameters(parameters)


def test_active_mesh_directory_rejected_before_derivation(scene):
    source,parameters,context=scene
    xml=source.root/'scene.xml'
    xml.write_text(xml.read_text().replace('<mujoco>','<mujoco><compiler meshdir="meshes"/>'))
    document=json.loads((source.root/'bundle.json').read_text())
    document['files']['scene.xml']={'bytes':xml.stat().st_size,'sha256':sha256(xml)}
    write_json(source.root/'bundle.json',document)
    with pytest.raises(WorkflowError,match='normalized root-level'):
        run_background(parameters,{'bundle':source},context)
    assert not list(context.output.iterdir())
