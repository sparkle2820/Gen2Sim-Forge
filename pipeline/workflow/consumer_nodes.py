"""Typed frozen-feature training and fixed-task policy consumers."""
import json
import os
from pathlib import Path
import shutil
import subprocess

from .engine import Artifact, Context, NodeType, WorkflowError, member, read_json, sha256, write_json


def _source_parameters(p):
    if set(p)!={'source'} or not isinstance(p['source'],str):
        raise WorkflowError('Frozen-feature source requires a manifest path')


def _manifest(p, base):
    path=(base/p['source']).resolve();doc=read_json(path)
    if (doc.get('schema')!='gen2sim_frozen_oft_features_v1' or not doc.get('allowed_uses')
            or not isinstance(doc.get('base_ref'),str) or not isinstance(doc.get('unnorm_key'),str)):
        raise WorkflowError('Expected bound OFT features, base identity and normalization')
    for name in ('features.pt','samples.json','initial-projection.pt'):
        identity=doc['files'].get(name,{})
        src=member(path.parent,name)
        if not src.is_file() or src.stat().st_size!=identity.get('bytes') or sha256(src)!=identity.get('sha256'):
            raise WorkflowError('Frozen-feature member identity differs: '+name)
    return path,doc


def source_identity(p,base):
    path,doc=_manifest(p,base)
    return {'manifest_sha256':sha256(path),'files':doc['files']}


def import_features(p,inputs,context):
    path,doc=_manifest(p,context.base)
    if context.use not in doc['allowed_uses']:raise WorkflowError('Feature use is not admitted')
    for name in doc['files']:
        target=member(context.output,name);target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(member(path.parent,name),target)
    write_json(context.output/'features.json',doc)
    return Artifact('FrozenOFTFeatures',context.output,tuple(doc['allowed_uses']))


def _train_parameters(p):
    if set(p)!={'python','seed','updates','batch_size','learning_rate','gradient_clip'}:
        raise WorkflowError('Explicit training runtime and optimization settings required')
    if not isinstance(p['python'],str):raise WorkflowError('python must be an executable path')
    for name,low,high in [('seed',0,2**31-1),('updates',1,100000),('batch_size',1,4096)]:
        if type(p[name])is not int or not low<=p[name]<=high:raise WorkflowError('Invalid training '+name)
    for name in ('learning_rate','gradient_clip'):
        if type(p[name])not in(int,float) or not 0<p[name]<1e4:raise WorkflowError('Invalid training '+name)


def _eval_parameters(p, arms=('fp32_reference','candidate')):
    if set(p)!={'runtime','cases'} or not isinstance(p['runtime'],str) or not isinstance(p['cases'],list) or not p['cases']:
        raise WorkflowError('Evaluation requires a runtime profile and nonempty cases')
    ids=set()
    for row in p['cases']:
        if not isinstance(row,dict) or not isinstance(row.get('id'),str) or not row['id'].isidentifier() or row['id']in ids:
            raise WorkflowError('Evaluation case IDs must be distinct identifiers')
        ids.add(row['id'])
        if not isinstance(row.get('suite'),str) or not row['suite']:raise WorkflowError('Explicit task suite required')
        if row.get('arm')not in arms:raise WorkflowError('Unsupported evaluation arm')
        if row.get('observation_backend','native_mujoco')not in('native_mujoco','gaussian_mixed','gaussian_room'):
            raise WorkflowError('Unsupported observation backend')
        if type(row.get('reuse_video_main',False)) is not bool:
            raise WorkflowError('reuse_video_main must be boolean')
        if any(type(row.get(k))is not int or row[k]<0 for k in ('task_index','initial_state','seed','env_seed')):
            raise WorkflowError('Explicit task/state/randomness settings required')


def _scene_eval_parameters(p):
    _eval_parameters(p, arms=('base',))
    if any('scene' in row for row in p['cases']):
        raise WorkflowError('Scene evaluation uses the connected bundle, not a case path')


def runtime_profile(path):
    path=Path(path).resolve();doc=read_json(path)
    if doc.get('schema')!='gen2sim_oft_runtime_v1':raise WorkflowError('Expected OFT runtime profile')
    from .image_schedule import validate_schedule
    validate_schedule(doc.get('observation_schedule','explicit'))
    for name in ('python','checkpoint_dir','hf_metadata','openvla_root','libero_root','pipeline_root'):
        if not isinstance(doc.get(name),str):raise WorkflowError('Runtime path missing: '+name)
        # Preserve virtual-environment entry symlinks.
        doc[name]=str((path.parent/doc[name]).absolute())
    return doc


def _worker(python,mode,request,context,env=None):
    from .policy_pool import ACTIVE
    pool=ACTIVE.get()
    if pool is not None:
        if mode=='evaluate' and not request.get('head') and not request.get('projection'):
            pool.evaluate(request,context,env)
            return
        pool.release()
    write_json(context.output/'request.json',request)
    with (context.output/'worker.log').open('w')as log:
        result=subprocess.run([python,'-m','workflow.consumer_worker',mode,str(context.output/'request.json')],
                              stdout=log,stderr=subprocess.STDOUT,env=env,timeout=7200)
    if result.returncode:raise WorkflowError(f'{mode} worker failed; see {context.output / "worker.log"}')


def train(p,inputs,context):
    source=inputs['features'];python=str((context.base/p['python']).absolute())
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='')
    _worker(python,'train',{'source':str(source.root),'output':str(context.output),'parameters':p},context,env)
    if read_json(context.output/'training.json')['status']!='PASS':raise WorkflowError('Projection training failed')
    return Artifact('OFTProjection',context.output,source.allowed_uses)


def eval_identity(p,base):
    path=(base/p['runtime']).resolve();profile=runtime_profile(path)
    return {'profile':sha256(path),'model_metadata':sha256(Path(profile['hf_metadata']))}


def evaluate(p,inputs,context):
    source=inputs['projection'];profile=runtime_profile(context.base/p['runtime'])
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(profile['device_index']),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    env['PYTHONPATH']=os.pathsep.join([profile['pipeline_root'],profile['openvla_root'],profile['libero_root']])
    cases=[]
    for row in p['cases']:
        case=dict(row)
        if case.get('scene'):case['scene']=str((context.base/case['scene']).resolve())
        cases.append(case)
    _worker(profile['python'],'evaluate',{'projection':str(source.root),'output':str(context.output),
            'runtime':profile,'cases':cases},context,env)
    if read_json(context.output/'evaluation.json')['status']not in('COMPLETED','PARTIAL'):
        raise WorkflowError('Evaluation consumer did not finish its cases')
    return Artifact('PolicyEvaluation',context.output,source.allowed_uses)


def evaluate_scene(p, inputs, context):
    from .evaluation_contract import validate_scene_task
    from .nodes import _bundle
    source=inputs['bundle'];bundle=_bundle(source,context.use)
    for row in p['cases']:
        validate_scene_task(bundle,row['suite'],row['task_index'])
        if row.get('observation_backend')=='gaussian_mixed' and not bundle.get('gaussian_appearance'):
            raise WorkflowError('Gaussian observation requires a scene attachment')
        if row.get('observation_backend')=='gaussian_room' and not bundle.get('room_gaussian'):
            raise WorkflowError('Room Gaussian observation requires a static room attachment')
    profile=runtime_profile(context.base/p['runtime'])
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(profile['device_index']),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    env['PYTHONPATH']=os.pathsep.join([profile['pipeline_root'],profile['openvla_root'],profile['libero_root']])
    cases=[dict(row,scene=str(source.root)) for row in p['cases']]
    _worker(profile['python'],'evaluate',{'output':str(context.output),'runtime':profile,'cases':cases},context,env)
    report=read_json(context.output/'evaluation.json')
    if report['status']not in('COMPLETED','PARTIAL'):
        raise WorkflowError('Scene evaluation consumer did not finish its cases')
    return Artifact('PolicyEvaluation',context.output,source.allowed_uses)


def _extract_parameters(p):
    if set(p)!={'dataset','runtime'}or any(not isinstance(v,str)for v in p.values()):
        raise WorkflowError('Captured-feature extraction requires dataset and runtime paths')


def extraction_identity(p,base):
    dataset=(base/p['dataset']).resolve();doc=read_json(dataset)
    if doc.get('schema')!='gen2sim_action_chunk_dataset_v1':raise WorkflowError('Expected captured action-chunk dataset')
    samples=read_json_list(dataset.parent/'samples.json')
    if not samples or any(not row.get('query_rgb_file')for row in samples):
        raise WorkflowError('All selected samples need materialized query RGB')
    return {'dataset':sha256(dataset),'arrays':sha256(dataset.parent/'action-chunks.npz'),
            'samples':sha256(dataset.parent/'samples.json'),
            'rgb':{path:sha256((dataset.parent/path).resolve())for path in sorted({r['query_rgb_file']for r in samples})},
            'runtime':eval_identity({'runtime':p['runtime']},base)}


def read_json_list(path):
    value=json.loads(Path(path).read_text())
    if not isinstance(value,list):raise WorkflowError('Expected sample list')
    return value


def extract(p,inputs,context):
    extraction_identity(p,context.base)
    if context.use!='learning_diagnostic':raise WorkflowError('Captured features support explicit learning_diagnostic scope')
    profile=runtime_profile(context.base/p['runtime'])
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(profile['device_index']),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    env['PYTHONPATH']=os.pathsep.join([profile['pipeline_root'],profile['openvla_root'],profile['libero_root']])
    _worker(profile['python'],'extract',{'dataset':str((context.base/p['dataset']).resolve()),'output':str(context.output),
            'runtime':profile},context,env)
    if read_json(context.output/'extraction.json')['status']!='PASS':raise WorkflowError('Feature extraction failed')
    return Artifact('FrozenOFTFeatures',context.output,('learning_diagnostic',))


def registry():
    return {'extract_captured_oft_features':NodeType({},'FrozenOFTFeatures',extract,_extract_parameters,extraction_identity),
            'import_oft_features':NodeType({},'FrozenOFTFeatures',import_features,_source_parameters,source_identity),
            'train_oft_output':NodeType({'features':'FrozenOFTFeatures'},'OFTProjection',train,_train_parameters),
            'evaluate_oft_output':NodeType({'projection':'OFTProjection'},'PolicyEvaluation',evaluate,_eval_parameters,eval_identity,cacheable=False),
            'evaluate_scene_policy':NodeType({'bundle':'SceneBundle'},'PolicyEvaluation',evaluate_scene,_scene_eval_parameters,eval_identity,cacheable=False)}
