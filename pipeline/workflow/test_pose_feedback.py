import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from workflow.pose_feedback import PoseFeedbackCommands
from workflow.proposal_nodes import feedback_parameters
from workflow.engine import WorkflowError

SETTINGS={'input_min':-1,'input_max':1,'output_min':[-.05]*3+[-.5]*3,'output_max':[.05]*3+[.5]*3}


def source(actions,pos,rot):
    return PoseFeedbackCommands(np.asarray(actions),np.asarray(pos),Rotation.from_rotvec(rot).as_quat(),{},SETTINGS)


def test_nominal_pose_reproduces_the_original_command_in_world_coordinates():
    a=np.array([[.1,-.2,.3,.25,-.3,.2,-1.]])
    p=np.array([[.1,.2,.8]]);r=np.array([[1.,.5,-.2]])
    s=source(a,p,r)
    actual=s.refine(0,a[0],np.r_[p[0],Rotation.from_rotvec(r[0]).as_quat()])
    np.testing.assert_allclose(actual,a[0],atol=1e-14)


def test_feedback_uses_current_pose_and_matches_the_same_absolute_goal():
    a=np.array([[.1,-.2,.3,.25,-.3,.2,1.]])
    p=np.array([[.1,.2,.8]]);r=np.array([[1.,.5,-.2]])
    s=source(a,p,r);cur_pos=p[0]+[.005,-.003,.002]
    cur=Rotation.from_rotvec([.03,-.02,.01])*Rotation.from_rotvec(r[0])
    actual=s.refine(0,a[0],np.r_[cur_pos,cur.as_quat()])
    np.testing.assert_allclose(cur_pos+actual[:3]*.05,p[0]+a[0,:3]*.05,atol=1e-14)
    expected=Rotation.from_rotvec(a[0,3:6]*.5)*Rotation.from_rotvec(r[0])
    result=Rotation.from_rotvec(actual[3:6]*.5)*cur
    assert (result*expected.inv()).magnitude()<1e-13
    assert actual[-1]==1 and s.feedback_trace[0]['position_error_m']>0


def test_saturation_and_exhausted_reference_have_explicit_behavior():
    a=np.array([[0.,0,0,0,0,0,-1]])
    s=source(a,[[0.,0,0]],[[0.,0,0]])
    actual=s.refine(0,a[0],np.r_[[-1.,0,0],[0,0,0,1]])
    assert actual[0]==1 and s.feedback_trace[0]['saturated_dimensions']==1
    hold=s.chunk(1)[0,0]
    np.testing.assert_array_equal(s.refine(1,hold,np.array([0,0,0,0,0,0,1.])),hold)
    assert not s.feedback_trace[-1]['reference_active']


def test_feedback_requires_an_explicit_bounded_gain_and_unit_quaternions():
    p={'runtime':'r','source':'s','cases':[{'id':'d0','demo_id':0,'seed':7,'env_seed':0,'observation_backend':'native_mujoco'}],'feedback_gain':1.}
    feedback_parameters(p)
    for v in [0,2,float('inf'),float('nan')]:
        with pytest.raises(WorkflowError):feedback_parameters(dict(p,feedback_gain=v))
    with pytest.raises(WorkflowError,match='unit xyzw'):
        PoseFeedbackCommands(np.zeros((1,7)),np.zeros((1,3)),np.zeros((1,4)),{},SETTINGS)
