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
from workflow.mesh_nodes import _mesh_parameters, bind_mesh, decompose_mesh, import_mesh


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


@pytest.mark.parametrize('body_quat',['1 0 0 0','0.7071067811865476 0.7071067811865476 0 0'])
def test_real_coacd_and_slot_binding_preserve_mass(mesh_source,tmp_path,body_quat):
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
              'files':{p.name:{'bytes':p.stat().st_size,'sha256':sha256(p)} for p in scene.iterdir()}}
    write_json(scene/'bundle.json',document)
    bound=bind_mesh({'slot':'slot','body':'slot_main','fit':'uniform_inside_original_visual_bounds_bottom_aligned',
                    'orientation':'world_upright_at_source_state',
                    'physical_properties':'preserve_original_controlled_assumption'},
                   {'bundle':Artifact('SceneBundle',scene,tuple(document['allowed_uses'])),'asset':physical},context(tmp_path,'bound'))
    result=mujoco.MjModel.from_xml_path(str(bound.root/'scene.xml'))
    for field in ('body_mass','body_inertia','body_ipos','actuator_ctrlrange','site_pos'):
        np.testing.assert_allclose(getattr(model,field),getattr(result,field),atol=1e-12,rtol=0)
    value=json.loads((bound.root/'bundle.json').read_text())
    assert value['allowed_uses']==['physics_diagnostic']
    assert sha256(bound.root/'task.bddl')==sha256(scene/'task.bddl')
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
