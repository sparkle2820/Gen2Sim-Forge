"""Connected policy-rollout datasets, complete OFT heads and original-scene evaluation."""
import json
import os
from pathlib import Path
import shutil
import subprocess

from .engine import Artifact, NodeType, WorkflowError, member, read_json, sha256, write_json
from .consumer_nodes import runtime_profile, eval_identity, _eval_parameters, _worker


def _source_parameters(p):
    if set(p) != {'source'} or not isinstance(p['source'], str):
        raise WorkflowError('Recorded evaluation requires a source path')


def _evaluation_files(path):
    report = read_json(path)
    if report.get('schema') != 'gen2sim_policy_evaluation_v1' or not isinstance(report.get('cases'), list):
        raise WorkflowError('Expected a recorded policy evaluation')
    files = {path.name: path}
    for case in report['cases']:
        if case['execution_status'] != 'COMPLETED':
            continue
        result_path = member(path.parent, case['result'])
        result = read_json(result_path)
        for name in ['result.json', 'queries.json', 'trajectory.npz', result.get('query_rgb_file', '')]:
            if not name:
                raise WorkflowError('Recorded evaluation needs actual pre-action RGB')
            source = member(result_path.parent, name)
            if not source.is_file():
                raise WorkflowError('Recorded evaluation member is missing: ' + name)
            files[source.relative_to(path.parent).as_posix()] = source
    return report, files


def recorded_identity(p, base):
    _, files = _evaluation_files((base/p['source']).resolve())
    return {name: sha256(path) for name, path in files.items()}


def import_recorded(p, inputs, context):
    path = (context.base/p['source']).resolve()
    report, files = _evaluation_files(path)
    for name, source in files.items():
        target = context.output/('evaluation.json' if name == path.name else name)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    write_json(context.output/'import.json', {'source_evaluation_sha256':sha256(path),
        'scope':'Recorded actual policy trajectories for explicit engineering learning diagnostics'})
    return Artifact('PolicyEvaluation', context.output, ('learning_diagnostic',))


def _dataset_parameters(p):
    required={'case_splits', 'training_selection', 'conditioning_group'}
    if set(p) not in (required,required|{'scene_annotations','family_splits'}):
        raise WorkflowError('Explicit episode roles, training selection and source conditioning group required')
    if 'scene_annotations'in p:
        from .annotation_bridge import check_options
        check_options(p)
    if p['training_selection'] not in ('successful_only', 'all_outcomes'):
        raise WorkflowError('Unsupported training selection')
    if not isinstance(p['conditioning_group'], str) or not p['conditioning_group']:
        raise WorkflowError('Source conditioning group required')
    splits = p['case_splits']
    if not isinstance(splits, dict) or 'train' not in splits or not set(splits).issubset({'train','validation','test','engineering_evaluation'}):
        raise WorkflowError('Explicit supported trajectory roles required')
    seen = set()
    for rows in splits.values():
        if not isinstance(rows,list) or any(not isinstance(x,str) or x in seen for x in rows):
            raise WorkflowError('Trajectory split IDs must be distinct strings')
        for value in rows:
            if value in seen: raise WorkflowError('Trajectory split IDs overlap')
            seen.add(value)


def export_dataset(p, inputs, context):
    from .data_bridge import export
    source = inputs['evaluation']
    report = read_json(source.root/'evaluation.json')
    ids = [row['id'] for row in report['cases']]
    selected = [x for values in p['case_splits'].values() for x in values]
    if len(ids) != len(set(ids)) or set(selected) != set(ids):
        raise WorkflowError('Episode roles must cover the exact upstream evaluation cases')
    rows = []
    for case in report['cases']:
        available = case['execution_status'] == 'COMPLETED'
        result_path = member(source.root,case['result']) if available else None
        value = read_json(result_path) if available else {}
        rows.append({'case':case['id'],'initial_state':case['initial_state'],
            'controls':value.get('controls',0),'success':value.get('success'),
            'execution_status':case['execution_status'],'conditioning_group':p['conditioning_group'],
            'training_eligible':available and (p['training_selection']=='all_outcomes' or value['success']),
            'episode_directory':str(result_path.parent) if available else None})
    manifest = {'schema':'gen2sim_supervision_sources_v1','control_frequency_hz':20,'action_horizon':8,
        'split_unit':'episode','episode_split':p['case_splits'],'episodes':rows,
        'supervision_type':report.get('supervision_type','policy_rollout'),'training_selection':p['training_selection']}
    write_json(context.output/'source-plan.json',manifest)
    result = export(context.output/'source-plan.json',context.output,allow_empty=True)
    result.update(source_evaluation_sha256=sha256(source.root/'evaluation.json'),
        split_scope='Explicit trajectory roles; conditioning family is retained and may be shared across roles',
        supervision_scope=report.get('supervision_scope','Executed teacher policy commands in this scene; independent expert evidence is separate'))
    write_json(context.output/'dataset.json',result)
    if 'scene_annotations'in p:
        from .annotation_bridge import link
        link(context.output,p['scene_annotations'],p['family_splits'],context.base)
    return Artifact('ActionChunkDataset',context.output,source.allowed_uses)


def _runtime_parameters(p):
    if set(p) != {'runtime'} or not isinstance(p['runtime'],str):
        raise WorkflowError('Explicit runtime profile required')


def runtime_identity(p,base):
    profile = runtime_profile(base/p['runtime'])
    return {**eval_identity(p,base),'action_head_code':sha256(Path(profile['openvla_root'])/'prismatic/models/action_heads.py')}


def _environment(profile):
    env = dict(os.environ,CUDA_VISIBLE_DEVICES=str(profile['device_index']),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    env['PYTHONPATH'] = os.pathsep.join([profile['pipeline_root'],profile['openvla_root'],profile['libero_root']])
    return env


def _learning_worker(mode, request, context, profile):
    write_json(context.output/'request.json',request)
    with (context.output/'worker.log').open('w') as stream:
        result = subprocess.run([profile['python'],'-m','workflow.learning_worker',mode,str(context.output/'request.json')],
            stdout=stream,stderr=subprocess.STDOUT,env=_environment(profile),timeout=7200)
    if result.returncode:
        raise WorkflowError(f'{mode} worker failed; see {context.output / "worker.log"}')


def extract_features(p, inputs, context):
    source = inputs['dataset']
    data = read_json(source.root/'dataset.json')
    profile = runtime_profile(context.base/p['runtime'])
    if data.get('training_eligible_samples',0) == 0:
        write_json(context.output/'features.json',{'schema':'gen2sim_oft_action_features_v1',
            'status':'SKIPPED_NO_TRAINING_DATA','training_eligible_samples':0,
            'source_dataset_sha256':sha256(source.root/'dataset.json'),'base_ref':profile['base_ref'],
            'unnorm_key':profile['unnorm_key'],'image_transform':profile['image_transform'],
            'new_policy_queries':0,'reason':'Configured training selection contains no available eligible train windows'})
    else:
        _learning_worker('extract',{'dataset':str(source.root/'dataset.json'),'runtime':profile,'output':str(context.output)},context,profile)
        if read_json(context.output/'features.json')['status']!='PASS':raise WorkflowError('Full-head feature extraction failed')
    return Artifact('FrozenOFTActionFeatures',context.output,source.allowed_uses)


def _train_parameters(p):
    from .consumer_nodes import _train_parameters as check
    if set(p) != {'runtime','seed','updates','batch_size','learning_rate','weight_decay','gradient_clip'}:
        raise WorkflowError('Explicit full-head training runtime and bounded optimizer settings required')
    check({k:v for k,v in p.items() if k not in ('runtime','weight_decay')} | {'python':'runtime-profile'})
    if not isinstance(p['runtime'],str) or type(p['weight_decay']) not in (int,float) or not 0<=p['weight_decay']<1:
        raise WorkflowError('Invalid runtime or weight decay')


def train_head(p, inputs, context):
    source = inputs['features']
    basis = read_json(source.root/'features.json')
    profile = runtime_profile(context.base/p['runtime'])
    for name in ('base_ref','unnorm_key','image_transform'):
        if basis[name] != profile[name]:raise WorkflowError('Full-head training runtime differs from feature basis: '+name)
    if basis['status'] == 'SKIPPED_NO_TRAINING_DATA':
        write_json(context.output/'training.json',{'status':basis['status'],'updates':0,'model_loads':0,
            'reason':basis['reason'],'source_feature_status':basis['status']})
        write_json(context.output/'basis.json',{k:basis[k] for k in ('base_ref','unnorm_key','image_transform')})
    else:
        _learning_worker('train',{'source':str(source.root),'runtime':profile,'parameters':p,'output':str(context.output)},context,profile)
        if read_json(context.output/'training.json')['status']!='PASS':raise WorkflowError('Full action-head training failed')
    return Artifact('OFTActionHead',context.output,source.allowed_uses)


def _evaluation_parameters(p):
    _eval_parameters(p,arms=('base','candidate'))
    if any('scene' in row for row in p['cases']):
        raise WorkflowError('Trained scene evaluation uses its connected bundle')


def evaluate_head(p, inputs, context):
    from .nodes import _bundle
    from .evaluation_contract import validate_scene_task
    scene,head = inputs['bundle'],inputs['head']
    bundle = _bundle(scene,context.use)
    for row in p['cases']:validate_scene_task(bundle,row['suite'],row['task_index'])
    training = read_json(head.root/'training.json')
    if training['status'] == 'SKIPPED_NO_TRAINING_DATA':
        write_json(context.output/'evaluation.json',{'schema':'gen2sim_policy_evaluation_v1','status':'PARTIAL',
            'task_success':None,'attempted_cases':0,'completed_cases':0,'successful_cases':0,'failed_task_cases':0,
            'cases':[],'model_loads':0,'skip_reason':training['reason'],
            'training_status':training['status'],'scope':'Candidate evaluation skipped; upstream teacher outcomes remain exported'})
    else:
        profile = runtime_profile(context.base/p['runtime'])
        _worker(profile['python'],'evaluate',{'head':str(head.root),'runtime':profile,'output':str(context.output),
            'cases':[dict(row,scene=str(scene.root)) for row in p['cases']]},context,_environment(profile))
        if read_json(context.output/'evaluation.json')['status'] not in ('COMPLETED','PARTIAL'):
            raise WorkflowError('Trained-scene evaluator did not finish')
    return Artifact('PolicyEvaluation',context.output,tuple(u for u in scene.allowed_uses if u in head.allowed_uses))


def registry():
    from .annotation_bridge import identity as annotation_identity
    return {
        'import_policy_evaluation':NodeType({},'PolicyEvaluation',import_recorded,_source_parameters,recorded_identity),
        'export_policy_supervision':NodeType({'evaluation':'PolicyEvaluation'},'ActionChunkDataset',export_dataset,_dataset_parameters,annotation_identity),
        'extract_oft_action_features':NodeType({'dataset':'ActionChunkDataset'},'FrozenOFTActionFeatures',extract_features,_runtime_parameters,runtime_identity),
        'train_oft_action_head':NodeType({'features':'FrozenOFTActionFeatures'},'OFTActionHead',train_head,_train_parameters,runtime_identity),
        'evaluate_trained_scene_policy':NodeType({'bundle':'SceneBundle','head':'OFTActionHead'},'PolicyEvaluation',evaluate_head,_evaluation_parameters,eval_identity,cacheable=False)}
