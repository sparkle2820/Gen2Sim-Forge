"""Route boundaries with real textured geometry and native collision consumption."""
import subprocess
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image
import pytest
import trimesh

import collision_proxy
from workflow import texture_nodes
from workflow.engine import Context, WorkflowError, read_json, sha256, tree_identity, write_json


PARAMS={'target_faces':1000,'sampled_surface_limit_m':.005,'route_mode':'auto',
        'cpu_budget_seconds':600,'max_coacd_calls':2}
COACD={'threshold':.05,'max_convex_hull':8,'seed':0}


def context(root,name):
    output=root/name;output.mkdir()
    return Context(root,output,'physics_diagnostic')


def imported(tmp_path,kind='box'):
    source=tmp_path/'source';source.mkdir()
    mesh=trimesh.creation.icosphere(subdivisions=4,radius=.02) if kind=='dense' else trimesh.creation.box(extents=[.02,.03,.04])
    if kind=='open':mesh.update_faces(np.arange(len(mesh.faces)-1))
    mesh.visual=trimesh.visual.TextureVisuals(uv=np.zeros((len(mesh.vertices),2)),image=Image.new('RGB',(2,2),(23,67,111)))
    mesh.export(source/'asset.glb')
    write_json(source/'source.json',{'schema':'gen2sim_textured_mesh_source_v1',
        'representation':'opaque_textured_mesh','source_units':'m','allowed_uses':['physics_diagnostic'],
        'scale_provenance':'metric fixture','functional_axis':{'up':[0,0,1],'frame':'baked source scene',
        'status':'declared_prior','evidence':'fixture +Z'},'mesh':'asset.glb',
        'files':{'asset.glb':{'bytes':(source/'asset.glb').stat().st_size,'sha256':sha256(source/'asset.glb')}}})
    return texture_nodes.import_textured_mesh({'source':str(source/'source.json'),'scale':1,
        'T_asset_source':np.eye(4).tolist()},{},context(tmp_path,'imported'))


@pytest.mark.parametrize('kind,reason',[('box','input_within_face_budget'),('open','input_not_closed_oriented')])
def test_auto_direct_preserves_all_original_geometry(tmp_path,kind,reason):
    source=imported(tmp_path,kind);before=tree_identity(source.root)
    result=collision_proxy.run(PARAMS,{'mesh':source},context(tmp_path,'routed'))
    route=read_json(result.root/'collision-route.json')
    assert route['effective_route']=='direct' and route['reason']==reason
    assert route['coacd_calls']==0 and route['parent']==route['derived']
    for entry in before:
        if entry['path']!='mesh.json':assert sha256(result.root/entry['path'])==entry['sha256']
    assert tree_identity(source.root)==before


def test_legacy_open_still_fails(tmp_path):
    source=imported(tmp_path,'open')
    with pytest.raises(WorkflowError,match='closed input'):
        collision_proxy.run({k:v for k,v in PARAMS.items() if k in ('target_faces','sampled_surface_limit_m')},
                            {'mesh':source},context(tmp_path,'legacy'))


def test_closed_to_open_recovers_once_without_touching_source(tmp_path,monkeypatch):
    source=imported(tmp_path,'dense');before=tree_identity(source.root)
    def damaged(mesh,**kwargs):
        result=trimesh.creation.box(extents=[.01,.01,.01]);result.update_faces(np.arange(11));return result
    monkeypatch.setattr(trimesh.Trimesh,'simplify_quadric_decimation',damaged)
    result=collision_proxy.run(PARAMS,{'mesh':source},context(tmp_path,'routed'))
    route=read_json(result.root/'collision-route.json')
    assert route['reason']=='simplification_lost_closed_oriented'
    assert route['parent']==route['derived'] and len(route['attempts'])==2
    assert route['attempts'][0]['status']=='FAILED'
    assert tree_identity(source.root)==before


@pytest.mark.parametrize('kind,expected',[('dense','simplify'),('box','direct'),('open','direct')])
def test_real_simplification_and_native_direct_consumer(tmp_path,kind,expected):
    source=imported(tmp_path,kind);before=tree_identity(source.root)
    simplified=collision_proxy.run(PARAMS,{'mesh':source},context(tmp_path,'routed'))
    route=read_json(simplified.root/'collision-route.json')
    assert route['effective_route']==expected
    assert len(trimesh.load(simplified.root/'collision-input.obj',force='mesh').faces)<=1000
    # Native CoACD plus MuJoCo proves the routed type still reaches the actual consumer.
    result=texture_nodes.decompose_textured_mesh(COACD,{'mesh':simplified},context(tmp_path,'collision'))
    record=read_json(result.root/'mesh.json');parts=record['coacd']['parts']
    assets=''.join(f'<mesh name="m{i}" file="{result.root}/collision/{part["file"]}"/>' for i,part in enumerate(parts))
    geoms=''.join(f'<geom type="mesh" mesh="m{i}"/>' for i in range(len(parts)))
    model=mujoco.MjModel.from_xml_string(f'<mujoco><asset>{assets}</asset><worldbody><body><freejoint/>{geoms}</body></worldbody></mujoco>')
    data=mujoco.MjData(model);mujoco.mj_step(model,data)
    assert model.ngeom==len(parts) and np.isfinite(data.qpos).all()
    assert record['collision_route']['coacd_calls']<=2
    assert tree_identity(source.root)==before


def test_nonrecoverable_geometry_error_is_not_direct_fallback(tmp_path,monkeypatch):
    source=imported(tmp_path,'dense')
    def invalid(mesh,**kwargs):
        result=trimesh.creation.icosphere(subdivisions=4);return result
    monkeypatch.setattr(trimesh.Trimesh,'simplify_quadric_decimation',invalid)
    out=context(tmp_path,'routed')
    with pytest.raises(WorkflowError,match='face-budget'):
        collision_proxy.run(PARAMS,{'mesh':source},out)
    route=read_json(out.output/'collision-route.json')
    assert route['status']=='FAILED' and route['effective_route'] is None


@pytest.mark.parametrize('max_calls,stderr,expected',[(2,'Intersection error',2),(1,'Intersection error',1),(2,'unrecoverable native error',1)])
def test_native_retry_shares_worker_limit(tmp_path,monkeypatch,max_calls,stderr,expected):
    source=imported(tmp_path)
    routed=collision_proxy.run(dict(PARAMS,max_coacd_calls=max_calls),{'mesh':source},context(tmp_path,'routed'))
    calls=[]
    def failed(*args,**kwargs):
        calls.append(kwargs['timeout']);return subprocess.CompletedProcess(args[0],1,'',stderr)
    monkeypatch.setattr(texture_nodes.subprocess,'run',failed)
    out=context(tmp_path,'collision')
    with pytest.raises(WorkflowError):texture_nodes.decompose_textured_mesh(COACD,{'mesh':routed},out)
    route=read_json(out.output/'collision-route.json')
    assert len(calls)==expected==route['coacd_calls']
    assert route['status']=='FAILED' and all(row['error'] for row in route['coacd_attempts'])
    assert route['coacd_attempts'][0]['preprocess_mode']=='off'
    if expected==2:assert route['coacd_attempts'][1]['preprocess_mode']=='on'


def test_cumulative_time_budget_prevents_worker_and_limits_timeout(tmp_path,monkeypatch):
    source=imported(tmp_path)
    routed=collision_proxy.run(PARAMS,{'mesh':source},context(tmp_path,'routed'))
    record=read_json(routed.root/'mesh.json');record['collision_route']['elapsed_seconds']=600
    write_json(routed.root/'mesh.json',record)
    def forbidden(*args,**kwargs):pytest.fail('Exhausted route launched worker')
    monkeypatch.setattr(texture_nodes.subprocess,'run',forbidden)
    with pytest.raises(WorkflowError,match='wall-clock budget'):
        texture_nodes.decompose_textured_mesh(COACD,{'mesh':routed},context(tmp_path,'exhausted'))
    record['collision_route']['elapsed_seconds']=599.9;write_json(routed.root/'mesh.json',record)
    def timed_out(*args,**kwargs):
        assert 0<kwargs['timeout']<=.1
        raise subprocess.TimeoutExpired(args[0],kwargs['timeout'])
    monkeypatch.setattr(texture_nodes.subprocess,'run',timed_out)
    out=context(tmp_path,'timeout')
    with pytest.raises(WorkflowError,match='TimeoutExpired'):
        texture_nodes.decompose_textured_mesh(COACD,{'mesh':routed},out)
    assert read_json(out.output/'collision-route.json')['coacd_calls']==1


def test_configured_wall_budget_is_positive_finite_not_experiment_specific():
    collision_proxy.parameters(dict(PARAMS,cpu_budget_seconds=1200))
    for value in (0,-1,float('inf'),float('nan'),True):
        with pytest.raises(WorkflowError,match='positive and finite'):
            collision_proxy.parameters(dict(PARAMS,cpu_budget_seconds=value))
