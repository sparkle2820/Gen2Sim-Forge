import copy
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from .engine import Artifact,Context,WorkflowError,read_json,sha256,write_json
from .data_bridge import ActionChunkReader
from .learning_nodes import export_dataset,_dataset_parameters
from .annotation_bridge import identity
from .test_learning_nodes import recorded


def fixture(tmp_path,*,backend='native_mujoco',changed_pixels=False):
    source=recorded(tmp_path);out=tmp_path/'out';out.mkdir();r=source/'episodes/case_a'
    a=tmp_path/'annotations';a.mkdir();rgb=np.zeros((256,256,3),np.uint8)
    if changed_pixels:rgb[0,0]=[1,2,3]
    Image.fromarray(rgb).save(a/'rgb.png');mask=np.zeros((256,256),bool);mask[20,3]=True
    np.savez_compressed(a/'labels.npz',instance_map=mask.astype(np.int16),semantic_map=mask.astype(np.int16),
        target_mask=mask,depth_m=np.ones((256,256),np.float32),depth_valid=np.ones((256,256),bool))
    f={'id':'frame','rgb':'rgb.png','labels':'labels.npz','control':0,'camera':{'name':'agentview',
        'K_top_left':[[100,0,128],[0,100,128],[0,0,1]]},'T_camera_opengl_asset':np.eye(4).tolist(),
        'uniform_asset_scale':.8,'bbox_xyxy_visible':[3,20,4,21],
        'depth_role':'native_geometric_camera_z','rgb_sha256':hashlib.sha256(rgb.tobytes()).hexdigest(),
        'policy_raw_rgb_sha256':hashlib.sha256(np.ascontiguousarray(rgb[::-1]).tobytes()).hexdigest()}
    d={'schema':'gen2sim_scene_annotations_v1','status':'PASS','frames':[f],
        'files':{p.name:{'bytes':p.stat().st_size,'sha256':sha256(p)}for p in a.iterdir()},'backend':backend,
        'task':{'suite':'libero_object','index':7,'initial_state_index':0},'target_slot':'target','scene_bundle_sha256':'b'*64,
        'commands':{'kind':'recorded','contract':'libero_osc_pose_7d_20hz','sha256':sha256(r/'trajectory.npz')}}
    write_json(a/'annotations.json',d)
    p={'case_splits':{'engineering_evaluation':['case_a'],'train':[]},'training_selection':'all_outcomes','conditioning_group':'family_a',
        'family_splits':{'engineering_evaluation':['family_a'],'train':[]},'scene_annotations':[{'source':str(a/'annotations.json'),'case':'case_a'}]}
    return source,out,a,p


def run(source,out,p):
    _dataset_parameters(p)
    export_dataset(p,{'evaluation':Artifact('PolicyEvaluation',source,('learning_diagnostic',))},Context(out.parent,out,'learning_diagnostic'))
    return read_json(out/'dataset.json'),json.loads((out/'samples.json').read_text())


def test_optional_sidecars_preserve_teacher_and_action_role_and_flip_labels(tmp_path):
    source,out,a,p=fixture(tmp_path);report,rows=run(source,out,p)
    assert report['training_eligible_samples']==0 and report['scene_annotations']['samples_with_labels']==1
    assert rows[0]['source_success']is False and rows[0]['teacher']['base_ref']=='model@revision'
    assert rows[0]['split']=='engineering_evaluation'and rows[0]['scene_bundle_sha256']=='a'*64
    reader=ActionChunkReader(out,include_scene_labels=True);s=reader[0];labels=s['scene_labels']
    np.testing.assert_array_equal(s['main_images'],np.zeros((256,256,3),np.uint8))
    assert labels['available'].tolist()==[True,False]and labels['depth_kind'].tolist()==[1,0]
    assert labels['target_mask'][0,235,3]and labels['instance_map'][1].min()==-1
    np.testing.assert_array_equal(labels['bbox_xyxy_visible'][0],[3,235,4,236])
    np.testing.assert_array_equal(labels['K_policy_raw'][0],[[100,0,128],[0,-100,128],[0,0,1]])
    assert 'scene_labels'not in ActionChunkReader(out)[0]


@pytest.mark.parametrize('backend,changed,reason',[('gaussian_mixed',False,'observation_backend_differs'),
    ('native_mujoco',True,'query_RGB_pixels_differ')])
def test_unmatched_labels_are_retained_without_becoming_background_or_training(tmp_path,backend,changed,reason):
    source,out,a,p=fixture(tmp_path,backend=backend,changed_pixels=changed);report,rows=run(source,out,p)
    annotations=report['scene_annotations'];assert annotations['matched_frames']==0 and annotations['unmatched_frames']==1
    assert annotations['packets'][0]['events'][0]['reason']==reason
    assert (out/annotations['packets'][0]['manifest']).is_file()
    s=ActionChunkReader(out,include_scene_labels=True)[0]
    assert not s['scene_labels']['available'].any()and not s['training_eligible']
    assert np.all(s['scene_labels']['instance_map']==-1)


def test_declared_family_cannot_cross_roles_or_relabel_existing_data(tmp_path):
    source,out,a,p=fixture(tmp_path)
    bad=copy.deepcopy(p);bad['family_splits']['train']=['family_a']
    with pytest.raises(WorkflowError,match='overlap'):_dataset_parameters(bad)
    p['family_splits']={'train':['family_a']}
    with pytest.raises(WorkflowError,match='existing sample split'):run(source,out,p)


def test_annotation_command_source_and_file_identity_are_checked(tmp_path):
    source,out,a,p=fixture(tmp_path);doc=read_json(a/'annotations.json');doc['commands']['sha256']='0'*64
    write_json(a/'annotations.json',doc)
    with pytest.raises(WorkflowError,match='action trajectory'):run(source,out,p)
    (a/'labels.npz').write_bytes(b'changed')
    with pytest.raises(WorkflowError,match='identity differs'):identity(p,tmp_path)


def test_packet_pixel_declarations_cannot_override_actual_image(tmp_path):
    _,_,a,p=fixture(tmp_path);doc=read_json(a/'annotations.json');doc['frames'][0]['policy_raw_rgb_sha256']='0'*64
    write_json(a/'annotations.json',doc)
    with pytest.raises(WorkflowError,match='pixel identities'):identity(p,tmp_path)


def test_reader_keeps_old_format_and_detects_image_control_drift(tmp_path):
    source,out,a,p=fixture(tmp_path);p.pop('scene_annotations');p.pop('family_splits');run(source,out,p)
    assert ActionChunkReader(out)[0]['actions'].shape==(8,7)
    rows=json.loads((out/'samples.json').read_text());rows[0]['query_control']=8
    (out/'samples.json').write_text(json.dumps(rows))
    with pytest.raises(WorkflowError,match='query control'):ActionChunkReader(out)[0]


def test_reader_preserves_legacy_absolute_RGB_references(tmp_path):
    source,out,a,p=fixture(tmp_path);p.pop('scene_annotations');p.pop('family_splits');run(source,out,p)
    rows=json.loads((out/'samples.json').read_text());rows[0]['query_rgb_file']=str(out/rows[0]['query_rgb_file'])
    (out/'samples.json').write_text(json.dumps(rows))
    assert ActionChunkReader(out)[0]['wrist_images'][0,0,0]==45


def test_relocated_label_corruption_is_detected_by_reader(tmp_path):
    source,out,a,p=fixture(tmp_path);run(source,out,p)
    rows=json.loads((out/'samples.json').read_text());packet=out/rows[0]['scene_annotations']['main']['packet']
    doc=read_json(packet);target=packet.parent/doc['frames'][0]['labels'];target.write_bytes(b'corrupt')
    with pytest.raises(WorkflowError,match='label file identity'):ActionChunkReader(out,include_scene_labels=True)[0]
