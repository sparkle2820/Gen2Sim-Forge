"""Reduce only the collision derivative of a dense textured asset."""
from __future__ import annotations

import importlib.metadata
import math
from pathlib import Path
import shutil
import time

from workflow.engine import Artifact,Context,NodeType,WorkflowError,read_json,write_json,sha256


class CollisionClosureLost(WorkflowError):
    """The closed input became open during simplification or serialization."""


def parameters(p):
    required={'target_faces','sampled_surface_limit_m'}
    optional={'allow_open_for_preprocess','route_mode','cpu_budget_seconds','max_coacd_calls'}
    if not required <= set(p) or set(p)-required-optional:
        raise WorkflowError('Collision proxy needs target_faces and sampled_surface_limit_m')
    if p.get('route_mode','simplify') not in ('simplify','auto'):
        raise WorkflowError('route_mode must be simplify or auto')
    if p.get('route_mode','simplify') != 'auto' and {'cpu_budget_seconds','max_coacd_calls'} & set(p):
        raise WorkflowError('Collision route budgets require route_mode auto')
    if (type(p.get('cpu_budget_seconds',600)) not in (int,float)
            or not math.isfinite(p.get('cpu_budget_seconds',600)) or p.get('cpu_budget_seconds',600)<=0):
        raise WorkflowError('cpu_budget_seconds must be positive and finite')
    if type(p.get('max_coacd_calls',2)) is not int or not 1<=p.get('max_coacd_calls',2)<=2:
        raise WorkflowError('max_coacd_calls must be1or2')
    if 'allow_open_for_preprocess' in p and type(p['allow_open_for_preprocess']) is not bool:
        raise WorkflowError('allow_open_for_preprocess must be boolean')
    if type(p['target_faces']) is not int or not 1000<=p['target_faces']<=100000:
        raise WorkflowError('Collision target faces must be an integer from1000to100000')
    if type(p['sampled_surface_limit_m']) not in (int,float) or not 0<p['sampled_surface_limit_m']<=.005:
        raise WorkflowError('Collision sampled-distance limit must be positive and at most5mm')


def identity(p,base):
    return {'implementation':sha256(Path(__file__)),
            'runtime':{n:importlib.metadata.version(n) for n in ('fast-simplification','trimesh','numpy')}}


def sample_points(mesh,seed):
    import numpy as np
    import trimesh
    points,_=trimesh.sample.sample_surface(mesh,1024,seed=seed)
    ids=np.unique(np.r_[np.argmin(mesh.vertices,axis=0),np.argmax(mesh.vertices,axis=0)])
    return np.vstack([points,mesh.vertices[ids]])


def _simplify(p,inputs,context):
    import numpy as np
    import trimesh
    parameters(p)
    source=inputs['mesh'];record=read_json(source.root/'mesh.json')
    if record.get('schema')!='gen2sim_textured_mesh_asset_v1':
        raise WorkflowError('Collision simplification requires a metric textured asset')
    path=source.root/'collision-input.obj'
    if sha256(path)!=record['collision_derivative']['collision_source_sha256']:
        raise WorkflowError('Dense collision source identity differs')
    original=trimesh.load(path,force='mesh',process=False)
    source_closed=original.is_watertight and original.is_winding_consistent and original.volume>0
    if not source_closed and not p.get('allow_open_for_preprocess',False):
        raise WorkflowError('This collision proxy requires an oriented closed input')
    center=original.bounds.mean(0);diagonal=float(original.scale)
    normalized=original.copy();normalized.vertices=(normalized.vertices-center)/diagonal
    proxy=normalized.simplify_quadric_decimation(face_count=p['target_faces'],aggression=7)
    proxy.vertices=proxy.vertices*diagonal+center
    proxy_closed=proxy.is_watertight and proxy.is_winding_consistent and proxy.volume>0
    if len(proxy.faces)>p['target_faces'] or not np.isfinite(proxy.vertices).all():
        raise WorkflowError('Collision simplification lost its closed oriented face-budget contract')
    if source_closed and not proxy_closed:
        raise CollisionClosureLost('Collision simplification lost its closed oriented face-budget contract')
    distances={}
    proxy_normalized=proxy.copy();proxy_normalized.vertices=(proxy.vertices-center)/diagonal
    for label,src,dst in [('source_to_proxy',normalized,proxy_normalized),('proxy_to_source',proxy_normalized,normalized)]:
        points=sample_points(src,7)
        chunks=[trimesh.proximity.closest_point(dst,b)[1] for b in np.array_split(points,16)]
        d=np.concatenate(chunks)*diagonal
        if not np.isfinite(d).all() or float(d.max())>p['sampled_surface_limit_m']:
            raise WorkflowError(f'Collision proxy sampled surface deviation exceeds the declared limit: {label}')
        distances[label]={'samples':len(points),'max_m':float(d.max()),'rms_m':float(np.sqrt(np.mean(d*d)))}
    # Copy visual bytes unchanged. Only this node's collision-input OBJ is replaced.
    shutil.copytree(source.root,context.output,dirs_exist_ok=True)
    proxy.export(context.output/'collision-input.obj',include_texture=False)
    for name in ('visual.msh','source-visual/visual.msh','source-visual/base-color.png'):
        if sha256(source.root/name)!=sha256(context.output/name):
            raise WorkflowError('Collision proxy changed visual data')
    # Check the actual serialized derivative, not only the in-memory mesh.
    loaded=trimesh.load(context.output/'collision-input.obj',force='mesh',process=False)
    loaded_closed=loaded.is_watertight and loaded.is_winding_consistent and loaded.volume>0
    if source_closed and not loaded_closed:
        raise CollisionClosureLost('Serialized collision proxy is not a closed oriented solid')
    evidence={'status':'PASS','method':'quadric decimation in unit-diagonal coordinates',
              'source_faces':len(original.faces),'proxy_faces':len(loaded.faces),
              'target_faces':p['target_faces'],'source_sha256':sha256(path),
              'proxy_sha256':sha256(context.output/'collision-input.obj'),
              'sampled_bidirectional_surface':distances,'sample_seed':7,
              'sampled_surface_limit_m':p['sampled_surface_limit_m'],
              'volume_relative_change':float(abs(loaded.volume/original.volume-1)) if source_closed else None,
              'bbox_max_change_m':float(np.abs(loaded.bounds-original.bounds).max()),
              'visual_bytes_preserved':True,'closed_oriented':bool(loaded_closed),
              'source_closed_oriented':bool(source_closed),
              'preprocess_mode':'off' if loaded_closed else 'on',
              'scope':'Deterministic sampled surface distances; not a certified Hausdorff bound',
              'implementation':identity(p,context.base)}
    record['collision_derivative']=dict(record['collision_derivative'],preprocess_mode=evidence['preprocess_mode'],
              collision_source_sha256=evidence['proxy_sha256'],proxy=evidence)
    write_json(context.output/'collision-proxy.json',evidence)
    write_json(context.output/'mesh.json',record)
    return Artifact('TexturedMeshAsset',context.output,source.allowed_uses)


def run(p,inputs,context):
    """Opt-in geometry routing; only explicit simplification closure loss recovers."""
    import trimesh
    parameters(p)
    if p.get('route_mode','simplify') != 'auto':
        return _simplify(p,inputs,context)
    started=time.monotonic()
    source=inputs['mesh'];record=read_json(source.root/'mesh.json')
    path=source.root/'collision-input.obj'
    route={'requested_route':'auto','effective_route':None,'status':'RUNNING',
           'use':context.use,'reason':None,'parent':{'collision_source_sha256':sha256(path)},
           'derived':None,'attempts':[],'elapsed_seconds':0.0,'coacd_calls':0,
           'cpu_budget_seconds':p.get('cpu_budget_seconds',600),'max_coacd_calls':p.get('max_coacd_calls',2)}
    def save():
        route['elapsed_seconds']=time.monotonic()-started
        write_json(context.output/'collision-route.json',route)
    def direct(reason):
        if time.monotonic()-started>=route['cpu_budget_seconds']:
            raise WorkflowError('Collision route exhausted cumulative CPU wall-clock budget')
        attempt_started=time.monotonic()
        shutil.copytree(source.root,context.output,dirs_exist_ok=True)
        route.update(effective_route='direct',reason=reason)
        route['attempts'].append({'route':'direct','status':'PASS',
            'elapsed_seconds':time.monotonic()-attempt_started,'coacd_calls':0})
        return Artifact('TexturedMeshAsset',context.output,source.allowed_uses)
    try:
        if record.get('schema')!='gen2sim_textured_mesh_asset_v1':
            raise WorkflowError('Collision simplification requires a metric textured asset')
        if sha256(path)!=record['collision_derivative']['collision_source_sha256']:
            raise WorkflowError('Dense collision source identity differs')
        original=trimesh.load(path,force='mesh',process=False)
        closed=bool(original.is_watertight and original.is_winding_consistent and original.volume>0)
        if not closed:
            result=direct('input_not_closed_oriented')
        elif len(original.faces)<=p['target_faces']:
            result=direct('input_within_face_budget')
        else:
            attempt_started=time.monotonic()
            try:
                result=_simplify(p,inputs,context)
            except WorkflowError as exc:
                route['attempts'].append({'route':'simplify','status':'FAILED','error':str(exc),
                    'elapsed_seconds':time.monotonic()-attempt_started,'coacd_calls':0})
                if not isinstance(exc,CollisionClosureLost):
                    raise
                result=direct('simplification_lost_closed_oriented')
            else:
                route.update(effective_route='simplify',reason='closed_input_exceeds_face_budget')
                route['attempts'].append({'route':'simplify','status':'PASS',
                    'elapsed_seconds':time.monotonic()-attempt_started,'coacd_calls':0})
        route['derived']={'collision_source_sha256':sha256(context.output/'collision-input.obj')}
        if time.monotonic()-started>=route['cpu_budget_seconds']:
            raise WorkflowError('Collision route exhausted cumulative CPU wall-clock budget')
        route['status']='PASS'
        save()
        output_record=read_json(context.output/'mesh.json')
        output_record['collision_route']=route
        write_json(context.output/'mesh.json',output_record)
        return result
    except WorkflowError as exc:
        route.update(status='FAILED',error=str(exc))
        save()
        raise


def registry():
    return {'simplify_textured_collision':NodeType({'mesh':'TexturedMeshAsset'},'TexturedMeshAsset',run,parameters,identity)}
