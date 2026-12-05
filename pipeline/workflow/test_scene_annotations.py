import copy
import numpy as np
import pytest
from .engine import WorkflowError
from .annotation_nodes import parameters,environment
from .scene_annotations import visible_bbox,appearance_labels,asset_pose,project_world


def test_visible_bbox_halfopen_and_empty():
    mask=np.zeros((5,8),bool);assert visible_bbox(mask)is None
    mask[1:4,3:7]=True
    assert visible_bbox(mask)==[3,1,7,4]


def test_gaussian_alpha_fringe_and_occluded_target():
    ids,soft=appearance_labels(np.array([[0.,.2,.5,.9]]),np.array([[True,True,True,False]]),.5)
    np.testing.assert_array_equal(ids,[[0,-1,1,0]])
    np.testing.assert_allclose(soft,[[0,.2,.5,0]])


def test_asset_pose_composes_rotation_translation_without_scale_in_rotation():
    # Independently compose a point under noncommuting world-Z and body-X rotations.
    Rz=np.array([[0,-1,0],[1,0,0],[0,0,1.]])
    Rx=np.array([[1,0,0],[0,0,-1],[0,1,0.]])
    body=np.eye(4);body[:3,:3]=Rz;body[:3,3]=[2,3,4]
    binding={'R_body_asset':Rx.tolist(),'translation_body_m':[.1,.2,.3],'fit_scale':.8}
    pose,scale=asset_pose(body,binding);point=np.array([.2,.4,.6])
    expected=Rz@(Rx@(point*.8)+[.1,.2,.3])+[2,3,4]
    np.testing.assert_allclose(pose[:3,:3]@(point*scale)+pose[:3,3],expected)
    np.testing.assert_allclose(pose[:3,:3].T@pose[:3,:3],np.eye(3))
    assert np.linalg.det(pose[:3,:3])==pytest.approx(1)


def test_projection_opengl_forward_right_up_and_world_translation():
    camera={'T_world_camera_opengl':[[1,0,0,4],[0,1,0,5],[0,0,1,6],[0,0,0,1]],
            'K_top_left':[[100,0,128],[0,100,128],[0,0,1]]}
    uv,z=project_world(np.array([[4,5,4],[5,5,4],[4,6,4]]),camera)
    np.testing.assert_allclose(uv,[[128,128],[178,128],[128,78]])
    np.testing.assert_allclose(z,[2,2,2])


def valid():
    return {'python':'installed-python','backend':'native_mujoco','target_slot':'mug',
            'capture_controls':[0,8,64],'commands':{'kind':'noop'},'seed':7,'alpha_threshold':.5}


@pytest.mark.parametrize('key,value',[('capture_controls',[0,8,8]),('capture_controls',[8]),('alpha_threshold',0),
    ('commands',{'kind':'recorded','path':'a.npz','sha256':'0'*64,'contract':'eef_deltas'}),('backend','unknown')])
def test_annotation_parameters_reject_ambiguous_inputs(key,value):
    p=valid();p[key]=value
    with pytest.raises(WorkflowError):parameters(p)


def test_annotation_parameters_and_runtime_keep_external_libraries(monkeypatch):
    parameters(valid());monkeypatch.setenv('PYTHONPATH','/external/LIBERO:/external/OFT')
    assert environment()['PYTHONPATH'].endswith('/external/LIBERO:/external/OFT')


def test_category_uses_selected_binding_card_and_native_keeps_own_label(tmp_path):
    from .engine import write_json
    from .scene_annotations import binding_category
    def card(label):
        return {'semantics':{'category':{'status':'declared','value':label,'source_kind':'user_declared'}}}
    write_json(tmp_path/'asset.metadata.json',card('first-generated-cup'))
    write_json(tmp_path/'second.json',card('second-generated-bottle'))
    first={'slot':'cup','asset_metadata':'asset.metadata.json'}
    second={'slot':'bottle','asset_metadata':'second.json'}
    document={'asset_bindings':[first,second],'asset_metadata':'asset.metadata.json'}
    assert binding_category(tmp_path,document,second,'NativeBottle')['label']=='second-generated-bottle'
    assert binding_category(tmp_path,document,first,'NativeCup')['label']=='first-generated-cup'
    assert binding_category(tmp_path,document,None,'NativeBasket')=={
        'label':'NativeBasket','source_kind':'benchmark_nominal_label'}
    # No implicit first-card fallback is allowed when several slots are bound.
    legacy={'slot':'cup'}
    assert binding_category(tmp_path,document,legacy,'NativeCup')['label']=='NativeCup'
    assert binding_category(tmp_path,{'asset_bindings':[legacy]},legacy,'NativeCup')['label']=='first-generated-cup'
    with pytest.raises(WorkflowError,match='escapes'):
        binding_category(tmp_path,document,{'slot':'bottle','asset_metadata':'../outside.json'},'NativeBottle')
