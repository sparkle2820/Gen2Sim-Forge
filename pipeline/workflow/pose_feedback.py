"""World-frame reference-pose feedback, evaluated once per actual control."""
import numpy as np

from .command_sources import RecordedCommands
from .engine import WorkflowError


class PoseFeedbackCommands(RecordedCommands):
    def __init__(self, actions, positions, quaternions_xyzw, metadata, controller, gain=1.):
        super().__init__(actions,metadata,controller)
        from scipy.spatial.transform import Rotation
        self.positions=np.asarray(positions,dtype=float)
        quats=np.asarray(quaternions_xyzw,dtype=float)
        if self.positions.shape!=(len(self.actions),3) or quats.shape!=(len(self.actions),4):
            raise WorkflowError('One pre-action reference pose per recorded command required')
        if not np.isfinite(self.positions).all() or not np.isfinite(quats).all() or not np.allclose(np.linalg.norm(quats,axis=1),1,atol=1e-4,rtol=0):
            raise WorkflowError('Finite positions and unit xyzw reference quaternions required')
        if type(gain)not in (int,float)or not np.isfinite(gain)or not 0<gain<=1:
            raise WorkflowError('Feedback gain must be finite in(0,1]')
        self.rotations=Rotation.from_quat(quats)
        self.gain=gain
        self.feedback_trace=[]
        self.metadata.update(source_kind='recorded_pose_reference_feedback',feedback_gain=gain,
            feedback_frequency_hz=20,supervision_type='pose_feedback_proposal_rollout',
            reference_frame='right-handed world; positions m; rotations active; quaternions xyzw',
            reference_scope='Recorded pre-action end-effector poses; current simulator states are never overwritten')

    def validate_environment(self,env):
        super().validate_environment(env)
        c=env.robots[0].controller
        if not getattr(c,'use_ori',False)or getattr(c,'impedance_mode',None)!='fixed':
            raise WorkflowError('Pose feedback requires fixed-impedance six-axis OSC')
        for name in ['position_limits','orientation_limits']:
            if getattr(c,name,None)is not None:
                raise WorkflowError('Pose feedback requires the declared unrestricted OSC workspace')

    def refine(self,control,proposed,pose):
        from scipy.spatial.transform import Rotation
        action=np.asarray(proposed,dtype=float).copy()
        current=np.asarray(pose,dtype=float)
        if current.shape!=(7,)or not np.isfinite(current).all():
            raise WorkflowError('Feedback needs current world position and xyzw quaternion')
        if control>=len(self.actions):
            self.feedback_trace.append({'control':control,'reference_active':False})
            return action
        c=self.controller
        lo,hi=np.broadcast_to(c['input_min'],(6,)),np.broadcast_to(c['input_max'],(6,))
        out_lo,out_hi=np.asarray(c['output_min']),np.asarray(c['output_max'])
        scale=(out_hi-out_lo)/(hi-lo)
        delta=(np.clip(self.actions[control,:6],lo,hi)-(hi+lo)/2)*scale+(out_hi+out_lo)/2
        pos_error=self.positions[control]-current[:3]
        ref=self.rotations[control];cur=Rotation.from_quat(current[3:])
        rot_error=(ref*cur.inv()).as_rotvec()
        # Robosuite OSC composes the world-aligned delta on the left.
        target_delta=Rotation.from_rotvec(delta[3:])*Rotation.from_rotvec(self.gain*rot_error)
        physical=np.r_[delta[:3]+self.gain*pos_error,target_delta.as_rotvec()]
        raw=(physical-(out_hi+out_lo)/2)/scale+(hi+lo)/2
        action[:6]=np.clip(raw,lo,hi)
        action[-1]=self.actions[control,-1]
        self.feedback_trace.append({'control':control,'reference_active':True,
            'position_error_m':float(np.linalg.norm(pos_error)),
            'orientation_error_rad':float(np.linalg.norm(rot_error)),
            'saturated_dimensions':int(np.count_nonzero((raw<lo)|(raw>hi))),
            'eef_position_world_m':current[:3].tolist(),'eef_quaternion_xyzw':current[3:].tolist(),
            'executed_command':action.tolist()})
        return action
