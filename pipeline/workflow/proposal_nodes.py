"""Configured independent command proposals, re-executed against the connected scene."""
import os
from pathlib import Path
import subprocess

from .engine import Artifact,NodeType,WorkflowError,read_json,write_json,sha256
from .consumer_nodes import runtime_profile
from .command_sources import load_source


def parameters(p):
    if set(p)!={'runtime','source','cases'} or not all(isinstance(p[k],str)for k in ['runtime','source']):
        raise WorkflowError('Command proposals need runtime/source profiles and cases')
    if not isinstance(p['cases'],list)or not p['cases']:raise WorkflowError('Nonempty proposal cases required')
    seen=set()
    for row in p['cases']:
        if set(row)!={'id','demo_id','seed','env_seed','observation_backend'}:
            raise WorkflowError('Explicit proposal identity, demo and environment settings required')
        if not isinstance(row['id'],str)or not row['id'].isidentifier()or row['id']in seen:
            raise WorkflowError('Distinct proposal case identifiers required')
        seen.add(row['id'])
        if any(type(row[k])is not int or row[k]<0 for k in ['demo_id','seed','env_seed']):
            raise WorkflowError('Nonnegative demo and seed integers required')
        if row['observation_backend']not in ['native_mujoco','gaussian_mixed']:
            raise WorkflowError('Unsupported proposal observation backend')


def identity(p,base):
    source=(base/p['source']).resolve();doc,payload=load_source(source)
    profile_path=(base/p['runtime']).resolve();profile=runtime_profile(profile_path)
    upstream=Path(profile['libero_root'])/'libero/libero/envs'
    return {'source':sha256(source),'commands':sha256(payload),'runtime':sha256(profile_path),
        'predicates':{name:sha256(upstream/name)for name in ['bddl_base_domain.py','objects/site_object.py','predicates/base_predicates.py']}}


def feedback_parameters(p):
    parameters({k:v for k,v in p.items()if k!='feedback_gain'})
    if type(p.get('feedback_gain'))not in (int,float)or not 0<p['feedback_gain']<=1:
        raise WorkflowError('Explicit feedback gain in(0,1] required')


def collect(p,inputs,context):
    from .nodes import _bundle
    from .evaluation_contract import validate_scene_task
    scene=inputs['bundle'];bundle=_bundle(scene,context.use)
    source_path=(context.base/p['source']).resolve();source,payload=load_source(source_path)
    feedback='feedback_gain'in p
    expected='gen2sim_pose_reference_source_v1'if feedback else'gen2sim_recorded_command_source_v1'
    if source['schema']!=expected:raise WorkflowError('Command-source kind differs from the selected operation')
    validate_scene_task(bundle,source['task']['suite'],source['task']['index'])
    if sha256(scene.root/bundle['bddl'])!=source['task']['bddl_sha256']:
        raise WorkflowError('Recorded proposal and target task BDDL differ')
    if any(str(c['demo_id'])not in source['demos']for c in p['cases']):
        raise WorkflowError('Requested demo is absent from the fixed source')
    if any(c['observation_backend']=='gaussian_mixed'for c in p['cases'])and not bundle.get('gaussian_appearance'):
        raise WorkflowError('Gaussian proposal observations need an existing scene attachment')
    profile=runtime_profile(context.base/p['runtime'])
    request={'scene':str(scene.root),'source':str(source_path),'source_sha256':sha256(source_path),'runtime':profile,
        'cases':p['cases'],'output':str(context.output)}
    if feedback:request['feedback_gain']=p['feedback_gain']
    write_json(context.output/'request.json',request)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(profile['device_index']),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    env['PYTHONPATH']=os.pathsep.join([profile['pipeline_root'],profile['openvla_root'],profile['libero_root']])
    with(context.output/'worker.log').open('w')as log:
        result=subprocess.run([profile['python'],'-m','workflow.proposal_worker',str(context.output/'request.json')],
            env=env,stdout=log,stderr=subprocess.STDOUT,timeout=7200)
    if result.returncode:raise WorkflowError('Proposal worker failed; see '+str(context.output/'worker.log'))
    if read_json(context.output/'evaluation.json')['status']not in ['COMPLETED','PARTIAL']:
        raise WorkflowError('Proposal collection did not finish')
    return Artifact('PolicyEvaluation',context.output,scene.allowed_uses)


def registry():
    return {'collect_demo_proposals':NodeType({'bundle':'SceneBundle'},'PolicyEvaluation',collect,parameters,identity),
        'collect_pose_feedback':NodeType({'bundle':'SceneBundle'},'PolicyEvaluation',collect,feedback_parameters,identity)}
