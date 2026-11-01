import hashlib
import json
import shutil

import numpy as np
import pytest

from workflow.engine import Artifact, Context, WorkflowError, execute, read_json, sha256, write_json
from workflow import learning_nodes as learning


def recorded(tmp_path, success=False):
    root=tmp_path/'recorded';folder=root/'episodes/case_a';folder.mkdir(parents=True)
    main=np.zeros((1,256,256,3),np.uint8);wrist=np.full_like(main,45);prop=np.zeros((1,8),np.float32)
    write_json(folder/'result.json',{'case':'case_a','init_state_id':0,'controls':1,'success':success,
        'language':'put the object in the basket','suite':'libero_object','task_index':7,
        'checkpoint':{'base_ref':'model@revision','unnorm_key':'libero_object_no_noops'},
        'scene_bundle_sha256':'a'*64,'query_rgb_file':'query-observations.npz'})
    query={'control':0,'proprio':prop[0].tolist(),'main_sha256':hashlib.sha256(main[0].tobytes()).hexdigest(),
        'wrist_sha256':hashlib.sha256(wrist[0].tobytes()).hexdigest()}
    (folder/'queries.json').write_text(json.dumps([query]))
    np.savez_compressed(folder/'trajectory.npz',actions=np.array([[0,0,0,0,0,0,-1]],np.float32))
    np.savez_compressed(folder/'query-observations.npz',main=main,wrist=wrist,proprio=prop,controls=np.array([0]))
    write_json(root/'evaluation.json',{'schema':'gen2sim_policy_evaluation_v1','status':'COMPLETED',
        'task_success':success,'cases':[{'id':'case_a','execution_status':'COMPLETED','initial_state':0,
        'task_success':success,'result':'episodes/case_a/result.json'}]})
    return root


def test_recorded_rollout_and_failed_training_selection_are_relocatable(tmp_path):
    from workflow.nodes import registry
    source=recorded(tmp_path)
    spec={'schema':'gen2sim_workflow_v1','use':'learning_diagnostic','nodes':[
        {'id':'recorded','op':'import_policy_evaluation','inputs':{},'parameters':{'source':str(source/'evaluation.json')}},
        {'id':'dataset','op':'export_policy_supervision','inputs':{'evaluation':'recorded'},'parameters':{
            'case_splits':{'train':['case_a']},'training_selection':'successful_only','conditioning_group':'same_user_asset'}}]}
    write_json(tmp_path/'graph.json',spec)
    result=execute(tmp_path/'graph.json',tmp_path/'work',registry());out=__import__('pathlib').Path(result['nodes'][-1]['artifact']['root'])
    dataset=read_json(out/'dataset.json');samples=json.loads((out/'samples.json').read_text())
    assert dataset['samples']==1 and dataset['training_eligible_samples']==0
    assert samples[0]['source_success'] is False and samples[0]['training_eligible'] is False
    assert samples[0]['supervision_type']=='policy_rollout'
    assert samples[0]['teacher']['base_ref']=='model@revision'
    assert samples[0]['scene_bundle_sha256']=='a'*64 and samples[0]['split_unit']=='episode'
    moved=tmp_path/'moved';shutil.copytree(out,moved);shutil.rmtree(source)
    with np.load(moved/samples[0]['query_rgb_file']) as rgb:assert rgb['main'].shape==(1,256,256,3)
    with np.load(moved/'action-chunks.npz') as arrays:assert arrays['valid_action_mask'].sum()==1


def test_successful_training_selection_and_conditioning_identity(tmp_path):
    source=recorded(tmp_path,success=True);out=tmp_path/'out';out.mkdir()
    artifact=Artifact('PolicyEvaluation',source,('learning_diagnostic',))
    learning.export_dataset({'case_splits':{'train':['case_a']},'training_selection':'successful_only',
        'conditioning_group':'one_physical_input'}, {'evaluation':artifact},Context(tmp_path,out,'learning_diagnostic'))
    assert read_json(out/'dataset.json')['training_eligible_samples']==1
    sample=json.loads((out/'samples.json').read_text())[0]
    assert sample['conditioning_group']=='one_physical_input' and sample['split']=='train'


def test_episode_roles_reject_overlap_unknown_and_uncovered_cases(tmp_path):
    with pytest.raises(WorkflowError,match='overlap|distinct'):
        learning._dataset_parameters({'case_splits':{'train':['case_a'],'validation':['case_a']},
            'training_selection':'successful_only','conditioning_group':'input'})
    source=recorded(tmp_path);out=tmp_path/'out';out.mkdir()
    with pytest.raises(WorkflowError,match='exact upstream'):
        learning.export_dataset({'case_splits':{'train':['different']},'training_selection':'successful_only',
            'conditioning_group':'input'},{'evaluation':Artifact('PolicyEvaluation',source,('learning_diagnostic',))},
            Context(tmp_path,out,'learning_diagnostic'))


def test_no_available_rollout_retains_execution_failure(tmp_path):
    source=tmp_path/'source';source.mkdir();out=tmp_path/'out';out.mkdir()
    write_json(source/'evaluation.json',{'schema':'gen2sim_policy_evaluation_v1','status':'PARTIAL',
        'cases':[{'id':'failed_exec','initial_state':0,'execution_status':'FAILED','error_type':'RuntimeError'}]})
    learning.export_dataset({'case_splits':{'train':['failed_exec']},'training_selection':'successful_only',
        'conditioning_group':'input'},{'evaluation':Artifact('PolicyEvaluation',source,('learning_diagnostic',))},
        Context(tmp_path,out,'learning_diagnostic'))
    report=read_json(out/'dataset.json');assert report['samples']==report['training_eligible_samples']==0
    assert report['missing_supervision_episodes']==1
    assert read_json(out/'sources.json')['episodes'][0]['execution_status']=='FAILED'


def test_no_training_rows_skip_gpu_work_and_updates(tmp_path,monkeypatch):
    profile={'base_ref':'m@r','unnorm_key':'suite','image_transform':'libero_rot180'}
    monkeypatch.setattr(learning,'runtime_profile',lambda path:profile)
    monkeypatch.setattr(learning,'_learning_worker',lambda *args:pytest.fail('No GPU worker should be launched'))
    source=tmp_path/'data';source.mkdir();write_json(source/'dataset.json',{'training_eligible_samples':0})
    f=tmp_path/'features';f.mkdir();context=Context(tmp_path,f,'learning_diagnostic')
    features=learning.extract_features({'runtime':'runtime.json'},
        {'dataset':Artifact('ActionChunkDataset',source,('learning_diagnostic',))},context)
    assert read_json(f/'features.json')['status']=='SKIPPED_NO_TRAINING_DATA'
    t=tmp_path/'trained';t.mkdir()
    learning.train_head({'runtime':'runtime.json'},{'features':features},Context(tmp_path,t,'learning_diagnostic'))
    assert read_json(t/'training.json')['updates']==0 and not (t/'action-head.pt').exists()


def test_trained_scene_evaluation_uses_graph_bundle_and_keeps_skips(tmp_path,monkeypatch):
    import workflow.nodes as nodes
    monkeypatch.setattr(nodes,'_bundle',lambda source,use:{'task':{'suite':'libero_object','index':7},'allowed_uses':['physics_diagnostic',use]})
    monkeypatch.setattr(learning,'_worker',lambda *args:pytest.fail('Skipped training must not evaluate a candidate'))
    scene=tmp_path/'scene';scene.mkdir();head=tmp_path/'head';head.mkdir();out=tmp_path/'out';out.mkdir()
    write_json(head/'training.json',{'status':'SKIPPED_NO_TRAINING_DATA','reason':'no successful train trajectory'})
    cases=[{'id':'candidate','suite':'libero_object','task_index':7,'initial_state':1,'seed':7,'env_seed':0,'arm':'candidate'}]
    learning.evaluate_head({'runtime':'r','cases':cases},{'bundle':Artifact('SceneBundle',scene,('learning_diagnostic',)),
        'head':Artifact('OFTActionHead',head,('learning_diagnostic',))},Context(tmp_path,out,'learning_diagnostic'))
    report=read_json(out/'evaluation.json');assert report['task_success'] is None and report['attempted_cases']==0
    with pytest.raises(WorkflowError,match='connected bundle'):
        learning._evaluation_parameters({'runtime':'r','cases':[dict(cases[0],scene='other')]})


def test_all_outcomes_training_is_explicit(tmp_path):
    source=recorded(tmp_path,success=False);out=tmp_path/'out';out.mkdir()
    learning.export_dataset({'case_splits':{'train':['case_a']},'training_selection':'all_outcomes',
        'conditioning_group':'input'},{'evaluation':Artifact('PolicyEvaluation',source,('learning_diagnostic',))},
        Context(tmp_path,out,'learning_diagnostic'))
    assert read_json(out/'dataset.json')['training_eligible_samples']==1
