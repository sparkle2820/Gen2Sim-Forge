"""Real mesh and simulator regressions for the solid-colour task-slot slice.

Fixtures use actual glTF node placement, CoACD and MuJoCo compilation so a frame,
contact or mass regression cannot be hidden behind a fake simulator interface.
"""
import json
import os
from pathlib import Path
import subprocess
import sys

import mujoco
import numpy as np
import pytest
import trimesh

from workflow.engine import Artifact, Context, WorkflowError, sha256, write_json
from workflow.mesh_nodes import _bind_parameters, _mesh_parameters, bind_mesh, decompose_mesh, import_mesh


@pytest.fixture
def mesh_source(tmp_path):
    path=tmp_path/'raw'; path.mkdir()
    scene=trimesh.Scene()
    transform=np.eye(4); transform[:3,3]=[0.1,0.2,-0.3]
    scene.add_geometry(trimesh.creation.box(extents=[0.02,0.04,0.06]),transform=transform)
    (path/'asset.glb').write_bytes(scene.export(file_type='glb'))
    write_json(path/'source.json',{'schema':'gen2sim_mesh_source_v1','units':'m',
               'frame':'glTF scene, +Y up','representation':'solid_colour_mesh',
               'allowed_uses':['physics_diagnostic'],'mesh':'asset.glb','rgba':[0.1,0.4,0.7,1],
               'identity':{'bytes':(path/'asset.glb').stat().st_size,'sha256':sha256(path/'asset.glb')}})
    return path


def context(tmp_path,name):
    output=tmp_path/name; output.mkdir()
    return Context(tmp_path,output,'physics_diagnostic')


def imported(mesh_source,tmp_path):
    return import_mesh({'source':str(mesh_source/'source.json'),'scale':2,
                        'T_asset_source':[[1,0,0,0],[0,0,-1,0],[0,1,0,0],[0,0,0,1]]},
                       {},context(tmp_path,'imported'))


def test_real_glb_node_transform_and_metres(mesh_source,tmp_path):
    """A translated glTF instance must survive graph baking before the Y-up conversion.

    Direct geometry-dictionary concatenation would lose the instance translation;
    comparing actual exported mesh bounds against a hand-calculated centre catches it.
    """
    value=imported(mesh_source,tmp_path)
    mesh=trimesh.load(value.root/'visual.obj',force='mesh',process=False)
    np.testing.assert_allclose(mesh.bounds.mean(axis=0),[0.2,0.6,0.4],atol=1e-7)
    np.testing.assert_allclose(mesh.extents,[0.04,0.12,0.08],atol=1e-7)
    assert mesh.is_watertight


def test_reflection_and_hidden_scale_are_rejected():
    """The explicit rigid transform rejects reflection and embedded nonuniform scale.

    Length scale has a separate scalar field, so swapping axes by sorted dimensions
    cannot silently turn a handed object inside out.
    """
    for diagonal in ([-1,1,1,1],[2,1,1,1]):
        with pytest.raises(WorkflowError,match='proper rigid'):
            _mesh_parameters({'source':'source.json','scale':1,'T_asset_source':np.diag(diagonal).tolist()})


def test_mesh_identity_and_use_fail_before_conversion(mesh_source,tmp_path):
    """A closed mesh still cannot be imported under a use its source has not admitted.

    Corrupting raw bytes must also be detected before attempting glTF parsing.
    """
    params={'source':str(mesh_source/'source.json'),'scale':1,'T_asset_source':np.eye(4).tolist()}
    output=tmp_path/'denied'; output.mkdir()
    with pytest.raises(WorkflowError,match='use is not admitted'):
        import_mesh(params,{},Context(tmp_path,output,'policy_training'))
    (mesh_source/'asset.glb').write_bytes(b'changed raw source')
    with pytest.raises(WorkflowError,match='identity differs'):
        import_mesh(params,{},context(tmp_path,'corrupt'))


def test_real_coacd_cli_emits_parseable_json(mesh_source,tmp_path):
    """CoACD native progress must not corrupt the standalone CLI's JSON result.

    A real child process drives the native library and parses its complete stdout;
    checking only the final line would miss the observed progress-prefix regression.
    """
    pytest.importorskip('coacd')
    graph={'schema':'gen2sim_workflow_v1','use':'physics_diagnostic','nodes':[
        {'id':'mesh','op':'import_mesh','inputs':{},'parameters':{'source':str(mesh_source/'source.json'),
          'scale':1,'T_asset_source':np.eye(4).tolist()}},
        {'id':'collision','op':'decompose_mesh','inputs':{'mesh':'mesh'},
          'parameters':{'threshold':0.05,'max_convex_hull':8,'seed':0}}]}
    path=tmp_path/'cli.json'; write_json(path,graph)
    environment=dict(os.environ,PYTHONPATH=str(Path(__file__).resolve().parents[1]),OMP_NUM_THREADS='1')
    result=subprocess.run([sys.executable,'-B','-m','workflow','run',str(path),'--workspace',str(tmp_path/'cli-run')],
                          env=environment,text=True,capture_output=True,timeout=60)
    assert result.returncode==0,result.stderr
    assert json.loads(result.stdout)['executed']==2


@pytest.mark.parametrize('fit',['uniform_inside_original_visual_bounds_bottom_aligned',
                              'uniform_to_original_visual_height_bottom_aligned'])
@pytest.mark.parametrize('body_quat',['1 0 0 0','0.7071067811865476 0.7071067811865476 0 0'])
def test_real_coacd_and_slot_binding_preserve_mass(mesh_source,tmp_path,body_quat,fit):
    """Real convex decomposition binds to a compiled leaf-body slot without inflating mass.

    The scene deliberately infers inertia from group-0 geometry. Adding a mesh visual
    or more hulls must leave all bodies' mass/inertia and actuator interfaces unchanged;
    both visual and collision bounds must receive the identical fit transform.
    """
    pytest.importorskip('coacd')
    raw=imported(mesh_source,tmp_path)
    physical=decompose_mesh({'threshold':0.05,'max_convex_hull':8,'seed':0},{'mesh':raw},context(tmp_path,'collision'))
    scene=tmp_path/'scene'; scene.mkdir()
    trimesh.creation.box(extents=[0.1,0.08,0.12]).export(scene/'original.obj')
    xml='''<mujoco><compiler inertiagrouprange="0 0"/><asset><mesh name="old" file="original.obj"/></asset>
    <worldbody><body name="slot_main"><joint name="j" type="slide"/>
    <geom name="slot_g0" type="mesh" mesh="old" contype="0" conaffinity="0" group="1"/>
    <geom name="slot_g1" type="box" size=".05 .04 .06" density="100" friction=".9 .02 .01"/>
    <site name="slot_site" size=".001"/></body></worldbody><actuator><motor joint="j"/></actuator></mujoco>'''
    xml=xml.replace('name="slot_main"','name="slot_main" quat="'+body_quat+'"')
    (scene/'scene.xml').write_text(xml)
    model=mujoco.MjModel.from_xml_path(str(scene/'scene.xml')); data=mujoco.MjData(model)
    flag=mujoco.mjtState.mjSTATE_INTEGRATION
    state=np.empty(mujoco.mj_stateSize(model,flag)); mujoco.mj_getState(model,data,state,flag)
    np.savez(scene/'state.npz',integration=state,qacc=data.qacc); np.save(scene/'bank.npy',np.zeros(3))
    (scene/'task.bddl').write_text('fixed test predicate fixture')
    document={'schema':'gen2sim_scene_bundle_v1','allowed_uses':['physics_diagnostic','extra_source_use'],
              'units':'m','frame':'MuJoCo world, +Z up','mjcf':'scene.xml','initial_state':'state.npz',
              'initial_bank_state':'bank.npy','bddl':'task.bddl','source_runtime':{'mujoco':mujoco.__version__},
              'task':{'language':'fixed original task','predicate':'original AND'},
              'files':{p.name:{'bytes':p.stat().st_size,'sha256':sha256(p)} for p in scene.iterdir()}}
    write_json(scene/'bundle.json',document)
    original_xml_sha=sha256(scene/'scene.xml')
    bound=bind_mesh({'slot':'slot','body':'slot_main','fit':fit,
                    'orientation':'world_upright_at_source_state',
                    'physical_properties':'preserve_original_controlled_assumption'},
                   {'bundle':Artifact('SceneBundle',scene,tuple(document['allowed_uses'])),'asset':physical},context(tmp_path,'bound'))
    result=mujoco.MjModel.from_xml_path(str(bound.root/'scene.xml'))
    for field in ('body_mass','body_inertia','body_ipos','actuator_ctrlrange','site_pos'):
        np.testing.assert_allclose(getattr(model,field),getattr(result,field),atol=1e-12,rtol=0)
    value=json.loads((bound.root/'bundle.json').read_text())
    assert value['allowed_uses']==['physics_diagnostic']
    assert sha256(scene/'scene.xml')==original_xml_sha
    assert sha256(bound.root/'task.bddl')==sha256(scene/'task.bddl')
    assert value['task']==document['task']
    binding=value['asset_bindings'][0]
    assert binding['fit']==fit
    assert binding['fit_scale_source']=={'source_kind':'benchmark_task_prior',
        'reference':'original_task_visual_geometry','units':'m','status':'controlled_assumption',
        'real_object_size':'unknown','evidence':'original_visual_bounds'}
    assert binding['source_mesh']==json.loads((raw.root/'mesh.json').read_text())['source']
    assert len(value['asset_bindings'][0]['contact_geoms'])>=1
    assert value['asset_bindings'][0]['preserved_compiled_arrays']['body_inertia']==0
    from workflow.asset_metadata import read_card
    card=read_card(bound.root)
    assert card['physical_properties']['mass']['status']=='unknown'
    instance=card['scene_instances'][0]
    assert instance['effective_physics']['mass']['source_kind']=='benchmark_inherited'
    assert instance['effective_physics']['mass']['value']==float(result.body_mass[1])
    np.testing.assert_array_equal(instance['effective_physics']['center_of_mass']['value'],result.body_ipos[1])
    assert instance['effective_physics']['center_of_mass']['frame']=='body local'
    visual=trimesh.load(bound.root/'bound-asset/visual.obj',force='mesh')
    collision=trimesh.load(bound.root/'bound-asset/part_000.obj',force='mesh')
    np.testing.assert_allclose(visual.bounds,collision.bounds,atol=1e-6)
    # World extent ratios independently expose a missing body-frame conversion.
    mujoco.mj_forward(model,data)
    rotation=data.xmat[1].reshape(3,3)
    world=visual.vertices@rotation.T
    canonical=trimesh.load(raw.root/'visual.obj',force='mesh')
    np.testing.assert_allclose(np.ptp(world,axis=0),
                               canonical.extents*value['asset_bindings'][0]['fit_scale'],atol=2e-8,rtol=0)
    # Check actual compiled vertices, including MuJoCo's mesh recentering, in the fit frame.
    def compiled_points(model,group):
        points=[]
        for index in np.flatnonzero((model.geom_bodyid==1)&(model.geom_group==group)):
            mesh_id=model.geom_dataid[index]
            start=model.mesh_vertadr[mesh_id];count=model.mesh_vertnum[mesh_id]
            geom_rotation=np.empty(9);mujoco.mju_quat2Mat(geom_rotation,model.geom_quat[index])
            points.append((model.mesh_vert[start:start+count]@geom_rotation.reshape(3,3).T
                           +model.geom_pos[index])@rotation.T)
        return np.concatenate(points)
    reference=compiled_points(model,1)
    fitted_visual=compiled_points(result,1);fitted_contact=compiled_points(result,0)
    reference_bounds=np.array([reference.min(axis=0),reference.max(axis=0)])
    visual_bounds=np.array([fitted_visual.min(axis=0),fitted_visual.max(axis=0)])
    contact_bounds=np.array([fitted_contact.min(axis=0),fitted_contact.max(axis=0)])
    np.testing.assert_allclose(visual_bounds,contact_bounds,atol=2e-8,rtol=0)
    np.testing.assert_allclose(visual_bounds.mean(axis=0)[:2],reference_bounds.mean(axis=0)[:2],atol=2e-8,rtol=0)
    np.testing.assert_allclose(visual_bounds[0,2],reference_bounds[0,2],atol=2e-8,rtol=0)
    ratios=np.ptp(reference,axis=0)/canonical.extents
    expected_scale=ratios[2] if fit=='uniform_to_original_visual_height_bottom_aligned' else min(ratios)
    np.testing.assert_allclose(binding['fit_scale'],expected_scale,atol=1e-7,rtol=0)
    if fit=='uniform_to_original_visual_height_bottom_aligned':
        np.testing.assert_allclose(np.ptp(fitted_visual,axis=0)[2],np.ptp(reference,axis=0)[2],atol=2e-8,rtol=0)


def test_slot_binding_requires_one_of_the_two_declared_fit_rules():
    parameters={'slot':'slot','body':'slot_main','fit':'uniform_to_original_visual_height_bottom_aligned',
                'orientation':'world_upright_at_source_state',
                'physical_properties':'preserve_original_controlled_assumption'}
    _bind_parameters(parameters)
    with pytest.raises(WorkflowError,match='Unsupported fit'):
        _bind_parameters(dict(parameters,fit='automatic_best_scale'))


def test_chained_bindings_keep_both_assets_cards_and_state(mesh_source,tmp_path):
    """Distinct slots survive composition, collision routing and relocation together."""
    import shutil
    import xml.etree.ElementTree as ET
    from workflow.asset_metadata import validate_card
    from workflow.nodes import import_bundle
    raw=imported(mesh_source,tmp_path)
    collision=tmp_path/'collision';collision.mkdir();(collision/'collision').mkdir()
    shutil.copyfile(raw.root/'visual.obj',collision/'visual.obj')
    shutil.copyfile(raw.root/'visual.obj',collision/'collision/part.obj')
    record=json.loads((raw.root/'mesh.json').read_text())
    record.update(schema='gen2sim_collision_asset_v1',coacd={'parts':[{'file':'part.obj'}]})
    write_json(collision/'mesh.json',record)
    physical=Artifact('CollisionAsset',collision,('physics_diagnostic',))
    scene=tmp_path/'scene';scene.mkdir()
    trimesh.creation.box(extents=[.1,.08,.12]).export(scene/'original.obj')
    (scene/'scene.xml').write_text('''<mujoco><compiler inertiagrouprange="0 0"/>
    <size nuserdata="2"/><asset><mesh name="old" file="original.obj"/></asset><worldbody>
    <geom type="plane" size="1 1 .1"/><camera name="camera" pos="1 1 1"/>
    <body name="soup" pos=".2 0 0"><joint name="j0" type="slide"/>
    <geom name="soup_visual" type="mesh" mesh="old" group="1" contype="0" conaffinity="0"/>
    <geom name="soup_contact" type="box" size=".05 .04 .06" density="100" friction=".9 .02 .01"/>
    <site name="soup_target" size=".001"/></body>
    <body name="tomato" pos="-.2 0 0"><joint name="j1" type="slide"/>
    <geom name="tomato_visual" type="mesh" mesh="old" group="1" contype="0" conaffinity="0"/>
    <geom name="tomato_contact" type="box" size=".05 .04 .06" density="200" friction=".8 .03 .02"/>
    <site name="tomato_target" size=".001"/></body></worldbody>
    <actuator><motor name="m0" joint="j0"/><motor name="m1" joint="j1"/></actuator></mujoco>''')
    model=mujoco.MjModel.from_xml_path(str(scene/'scene.xml'));data=mujoco.MjData(model)
    data.time=.125;data.qpos[:]=[.01,-.01];data.qvel[:]=[.2,-.3];data.ctrl[:]=[.4,-.5]
    data.qfrc_applied[:]=[.6,.7];data.xfrc_applied[1,:]=np.arange(6)*.01
    data.userdata[:]=[17,29];data.qacc_warmstart[:]=[8,9]
    flag=mujoco.mjtState.mjSTATE_INTEGRATION
    state=np.empty(mujoco.mj_stateSize(model,flag));mujoco.mj_getState(model,data,state,flag)
    np.savez(scene/'state.npz',integration=state,qacc=data.qacc,custom_source_marker=[73])
    np.save(scene/'bank.npy',np.array([11,22]));(scene/'task.bddl').write_text('original soup AND tomato goal')
    document={'schema':'gen2sim_scene_bundle_v1','allowed_uses':['physics_diagnostic'],
        'units':'m','frame':'MuJoCo world, +Z up','mjcf':'scene.xml','initial_state':'state.npz',
        'initial_bank_state':'bank.npy','bddl':'task.bddl','source_runtime':{'mujoco':mujoco.__version__},
        'task':{'language':'both objects','predicate':'original AND'},
        'files':{p.name:{'bytes':p.stat().st_size,'sha256':sha256(p)} for p in scene.iterdir()}}
    write_json(scene/'bundle.json',document)
    params={'slot':'soup','body':'soup','fit':'uniform_inside_original_visual_bounds_bottom_aligned',
        'orientation':'world_upright_at_source_state','physical_properties':'preserve_original_controlled_assumption'}
    first=bind_mesh(params,{'bundle':Artifact('SceneBundle',scene,('physics_diagnostic',)),
        'asset':physical},context(tmp_path,'first'))
    # A routed/disabled first contact must survive the subsequent replacement exactly.
    tree=ET.parse(first.root/'scene.xml')
    for g in tree.findall('.//geom'):
        if g.get('name')=='soup_workflow_g1':g.set('contype','0');g.set('conaffinity','0')
    tree.write(first.root/'scene.xml')
    first_document=json.loads((first.root/'bundle.json').read_text())
    first_document['files']['scene.xml']={'bytes':(first.root/'scene.xml').stat().st_size,
                                          'sha256':sha256(first.root/'scene.xml')}
    write_json(first.root/'bundle.json',first_document)
    first_card=(first.root/'asset.metadata.json').read_bytes()
    second=bind_mesh(dict(params,slot='tomato',body='tomato'),{'bundle':first,'asset':physical},context(tmp_path,'second'))
    result=json.loads((second.root/'bundle.json').read_text())
    assert [b['slot'] for b in result['asset_bindings']]==['soup','tomato']
    assert result['asset_bindings'][0]==first_document['asset_bindings'][0]
    assert result['task']==document['task']
    assert (second.root/'asset.metadata.json').read_bytes()==first_card
    for name in ('task.bddl','bank.npy','bound-asset/visual.obj','bound-asset/part_000.obj'):
        assert sha256(second.root/name)==sha256(first.root/name)
    for index,binding in enumerate(result['asset_bindings']):
        card=validate_card(json.loads((second.root/binding['asset_metadata']).read_text()),second.root)
        assert card['scene_instances'][0]['body']==binding['body']
        assert card['scene_instances'][0]['effective_physics']['mass']['evidence']==[
            f'bundle.json#/asset_bindings/{index}/physical_properties']
        assert all(r['path'].startswith(binding['geometry_directory']+'/') for r in card['representations'])
    restored=mujoco.MjModel.from_xml_path(str(second.root/'scene.xml'));restored_data=mujoco.MjData(restored)
    with np.load(second.root/'state.npz',allow_pickle=False) as arrays:
        assert arrays['custom_source_marker'].tolist()==[73]
        mujoco.mj_setState(restored,restored_data,arrays['integration'],flag)
    for field in ('qpos','qvel','act','ctrl','qfrc_applied','xfrc_applied','userdata'):
        np.testing.assert_array_equal(getattr(restored_data,field),getattr(data,field))
    assert restored_data.time==data.time
    old_contact=mujoco.mj_name2id(restored,mujoco.mjtObj.mjOBJ_GEOM,'soup_workflow_g1')
    assert restored.geom_contype[old_contact]==restored.geom_conaffinity[old_contact]==0
    # Metadata refresh must follow the attached slot rather than rewrite the first card.
    from workflow.asset_metadata import refresh_bound_gaussian
    (second.root/'appearance').mkdir();np.savez(second.root/'appearance/gaussians.npz',points=[[0.,0.,0.]])
    result['gaussian_appearance']={'slot':'tomato'}
    refresh_bound_gaussian(second.root,result)
    assert (second.root/'asset.metadata.json').read_bytes()==first_card
    tomato_card=json.loads((second.root/'asset.metadata-001.json').read_text())
    assert any(r['kind']=='bound_gaussian' for r in tomato_card['representations'])
    assert all(r['path'].startswith('bound-asset-001/') for r in tomato_card['representations']
               if r['kind']!='bound_gaussian')
    result['files']={p.relative_to(second.root).as_posix():{'bytes':p.stat().st_size,'sha256':sha256(p)}
                     for p in second.root.rglob('*') if p.is_file() and p.name!='bundle.json'}
    write_json(second.root/'bundle.json',result)
    moved=tmp_path/'relocated';shutil.copytree(second.root,moved)
    reimported=import_bundle({'source':str(moved/'bundle.json')},{},context(tmp_path,'reimported'))
    mujoco.MjModel.from_xml_path(str(reimported.root/'scene.xml'))
    for changes in ({'slot':'soup','body':'tomato'},{'slot':'third','body':'soup'}):
        with pytest.raises(WorkflowError,match='Duplicate task slot or body'):
            bind_mesh(dict(params,**changes),{'bundle':reimported,'asset':physical},
                context(tmp_path,'duplicate-'+changes['slot']))
    # Namespace collisions are detected even when the semantic slot is new.
    tree=ET.parse(scene/'scene.xml');tree.find('worldbody/geom').set('name','tomato_workflow_g0')
    tree.write(scene/'scene.xml')
    document['files']['scene.xml']={'bytes':(scene/'scene.xml').stat().st_size,'sha256':sha256(scene/'scene.xml')}
    write_json(scene/'bundle.json',document)
    with pytest.raises(WorkflowError,match='existing geom names'):
        bind_mesh(dict(params,slot='tomato',body='tomato'),
            {'bundle':Artifact('SceneBundle',scene,('physics_diagnostic',)),'asset':physical},
            context(tmp_path,'collision_names'))
