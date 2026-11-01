import numpy as np
import pytest
from workflow.data_bridge import action_chunks
from workflow.engine import WorkflowError


def test_pre_action_query_selects_exact_future_actions_and_masks_tail():
    actions=np.arange(10*7,dtype=np.float32).reshape(10,7)
    queries=[{'control':0,'proprio':list(range(8))},{'control':8,'proprio':list(range(8,16))}]
    state,chunks,mask=action_chunks(queries,actions)
    np.testing.assert_array_equal(chunks[0],actions[:8])
    np.testing.assert_array_equal(chunks[1,:2],actions[8:])
    np.testing.assert_array_equal(state[1],np.arange(8,16))
    assert mask.sum()==10 and not mask[1,2:].any() and not chunks[1,2:].any()


def test_post_action_index_or_missing_query_is_rejected():
    actions=np.ones((10,7),dtype=np.float32)
    for indices in ([1,9],[0],[0,8,16]):
        with pytest.raises(WorkflowError,match='pre-action'):
            action_chunks([{'control':i,'proprio':[0]*8}for i in indices],actions)


def test_captured_dataset_moves_without_its_episode_workspace(tmp_path):
    import hashlib,json,shutil
    from workflow.data_bridge import export
    from workflow.engine import write_json
    source=tmp_path/'episode';source.mkdir()
    main=np.zeros((1,256,256,3),np.uint8);wrist=np.full_like(main,90);state=np.zeros((1,8),np.float32)
    result={'case':'input_a','init_state_id':0,'controls':1,'success':False,'language':'put the item in the basket',
            'suite':'libero_object','task_index':7,'query_rgb_file':'query-observations.npz'}
    write_json(source/'result.json',result)
    query={'control':0,'proprio':state[0].tolist(),'main_sha256':hashlib.sha256(main[0].tobytes()).hexdigest(),
           'wrist_sha256':hashlib.sha256(wrist[0].tobytes()).hexdigest()}
    (source/'queries.json').write_text(json.dumps([query]))
    np.savez_compressed(source/'trajectory.npz',actions=np.zeros((1,7),np.float32))
    np.savez_compressed(source/'query-observations.npz',main=main,wrist=wrist,proprio=state,controls=np.array([0]))
    write_json(tmp_path/'sources.json',{'schema':'gen2sim_supervision_sources_v1','control_frequency_hz':20,'action_horizon':8,
        'conditioning_group_split':{'engineering_evaluation':['a']},'episodes':[{'case':'input_a','initial_state':0,'controls':1,
            'success':False,'conditioning_group':'a','episode_directory':str(source)}]})
    report=export(tmp_path/'sources.json',tmp_path/'dataset')
    assert report['rgb_materialized_samples']==1 and report['successful_episode_samples']==0
    shutil.move(str(tmp_path/'dataset'),tmp_path/'relocated');shutil.rmtree(source)
    samples=json.loads((tmp_path/'relocated/samples.json').read_text())
    assert not __import__('pathlib').Path(samples[0]['query_rgb_file']).is_absolute()
    with np.load(tmp_path/'relocated'/samples[0]['query_rgb_file']) as rgb:
        np.testing.assert_array_equal(rgb['main'],main)
        np.testing.assert_array_equal(rgb['wrist'],wrist)
