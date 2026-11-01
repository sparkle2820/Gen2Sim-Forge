"""Recorded commands are proposals executed in the current scene, not copied state labels."""
from pathlib import Path

import numpy as np

from .engine import WorkflowError, member, read_json, sha256

CONTRACT='libero_osc_pose_7d_20hz'


def load_source(path):
    path=Path(path);doc=read_json(path)
    if doc.get('schema') not in ('gen2sim_recorded_command_source_v1','gen2sim_pose_reference_source_v1') or doc.get('command_contract')!=CONTRACT:
        raise WorkflowError('Expected recorded LIBERO OSC command source')
    identity=doc['files']['proposals.npz'];payload=member(path.parent,'proposals.npz')
    if payload.stat().st_size!=identity['bytes'] or sha256(payload)!=identity['sha256']:
        raise WorkflowError('Recorded proposal member identity differs')
    return doc,payload


class RecordedCommands:
    def __init__(self,actions,metadata,controller):
        self.actions=np.asarray(actions).copy()
        if self.actions.ndim!=2 or self.actions.shape[1]!=7 or not len(self.actions) or not np.isfinite(self.actions).all():
            raise WorkflowError('Recorded proposals require finite Tx7 actions')
        if not np.isin(self.actions[:,-1],[-1.,0.,1.]).all():
            raise WorkflowError('Recorded gripper commands must be original signed commands')
        self.metadata=dict(metadata,command_contract=CONTRACT,proposal_actions=len(self.actions),
            after_proposal='zero motion and last signed gripper through original task horizon')
        self.controller=controller

    def validate_environment(self,env):
        if env.action_dim!=7 or env.env.control_freq!=20:
            raise WorkflowError('Recorded proposal controller dimension/frequency differs')
        c=env.robots[0].controller
        if not getattr(c,'use_delta',getattr(c,'control_delta',False)):
            raise WorkflowError('Recorded proposal requires relative OSC pose control')
        for key in ['input_min','input_max','output_min','output_max']:
            expected=np.asarray(self.controller[key],dtype=float)
            actual=np.asarray(getattr(c,key),dtype=float)
            if not np.allclose(actual,expected,rtol=0,atol=1e-12):
                raise WorkflowError('Recorded proposal controller range differs: '+key)

    def chunk(self,control,horizon=8,observation=None):
        result=np.zeros((1,horizon,7),dtype=self.actions.dtype)
        result[:,:,-1]=self.actions[-1,-1]
        available=max(0,min(horizon,len(self.actions)-control))
        result[0,:available]=self.actions[control:control+available]
        return result
