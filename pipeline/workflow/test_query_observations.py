import hashlib
import numpy as np
import pytest
from workflow.engine import WorkflowError
from workflow.query_observations import QueryCapture
from workflow.action_targets import commands_to_targets


def test_query_capture_preserves_pixels_and_pre_action_indices(tmp_path):
    image=np.arange(256*256*3,dtype=np.uint8).reshape(256,256,3);wrist=255-image
    capture=QueryCapture();record=capture.append(8,image,wrist,np.arange(8,dtype=np.float32))
    original=image.copy();image[:]=0
    capture.save(tmp_path/'queries.npz')
    with np.load(tmp_path/'queries.npz')as result:
        np.testing.assert_array_equal(result['main'][0],original)
        np.testing.assert_array_equal(result['wrist'][0],wrist)
        assert result['controls'].tolist()==[8]
        assert result['main_sha256'][0]==hashlib.sha256(original.tobytes()).hexdigest()
    assert record['rgb_index']==0
    assert not(tmp_path/'queries.npz.partial').exists()


def test_query_capture_rejects_post_order_or_wrong_image_shape():
    c=QueryCapture();x=np.zeros((256,256,3),np.uint8);c.append(0,x,x,np.zeros(8))
    with pytest.raises(WorkflowError,match='increasing'):c.append(0,x,x,np.zeros(8))
    with pytest.raises(WorkflowError,match='uint8'):c.append(8,x.astype(float),x,np.zeros(8))


def test_oft_target_conversion_preserves_motion_and_binary_gripper():
    stats={'q01':[-2]*6+[0],'q99':[2]*6+[1],'mask':[True]*6+[False]}
    commands=np.array([[0,1,-1,2,-2,.5,1],[0,0,0,0,0,0,-1]],np.float32)
    result=commands_to_targets(commands,stats)
    np.testing.assert_allclose(result[0],[0,.5,-.5,1,-1,.25,0],atol=1e-7)
    np.testing.assert_allclose(result[1],[0,0,0,0,0,0,1],atol=1e-7)


def test_official_midpoint_gripper_is_executed_and_keeps_its_target():
    import ast
    from pathlib import Path
    from workflow.evaluation_contract import validate_policy_actions
    import os
    upstream=Path(os.environ.get('OPENVLA_ROOT',str(Path(__file__).resolve().parents[2]/'upstream/openvla-oft')))
    official=upstream/'experiments/robot/robot_utils.py'
    if not official.is_file():pytest.skip('Official OFT source requires configured OPENVLA_ROOT')
    function=next(n for n in ast.parse(official.read_text()).body if isinstance(n,ast.FunctionDef)and n.name=='normalize_gripper_action')
    namespace={'np':np};exec(compile(ast.Module(body=[function],type_ignores=[]),str(official),'exec'),namespace)
    raw=np.zeros((8,7),np.float32);raw[:,6]=[0.,.5,1.,.5,0.,1.,.5,0.]
    commands=namespace['normalize_gripper_action'](raw,binarize=True);commands[:,6]*=-1
    validate_policy_actions(commands[None])
    stats={'q01':[-1]*6+[0],'q99':[1]*7,'mask':[True]*6+[False]}
    np.testing.assert_array_equal(commands_to_targets(commands,stats)[:,6],raw[:,6])
    commands[0,6]=.25
    with pytest.raises(ValueError,match='official'):validate_policy_actions(commands[None])
