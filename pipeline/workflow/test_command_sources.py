import hashlib
import inspect
from types import SimpleNamespace

import numpy as np
import pytest

from workflow.command_sources import CONTRACT,RecordedCommands,load_source
from workflow.engine import WorkflowError,write_json,sha256
from workflow.proposal_nodes import parameters


def test_fixed_proposal_chunks_preserve_commands_and_declared_terminal_hold():
    actions=np.zeros((10,7));actions[:8,6]=-1;actions[8:,6]=1;actions[:,0]=np.arange(10)/20
    source=RecordedCommands(actions,{'source_kind':'recorded'}, {})
    np.testing.assert_array_equal(source.chunk(0)[0],actions[:8])
    tail=source.chunk(8)[0]
    np.testing.assert_array_equal(tail[:2],actions[8:])
    assert not tail[2:,:6].any() and np.all(tail[2:,6]==1)
    assert not source.chunk(20)[0,:,:6].any()
    assert source.metadata['proposal_actions']==10 and source.metadata['command_contract']==CONTRACT


def test_controller_ranges_frequency_and_delta_mode_are_checked():
    settings={'input_min':-1,'input_max':1,'output_min':[-.05]*3+[-.5]*3,'output_max':[.05]*3+[.5]*3}
    controller=SimpleNamespace(use_delta=True,**{k:np.asarray(v)for k,v in settings.items()})
    env=SimpleNamespace(action_dim=7,env=SimpleNamespace(control_freq=20),robots=[SimpleNamespace(controller=controller)])
    source=RecordedCommands(np.array([[0,0,0,0,0,0,-1]]),{},settings);source.validate_environment(env)
    controller.output_max=np.array([.1]*3+[.5]*3)
    with pytest.raises(WorkflowError,match='range differs'):source.validate_environment(env)
    controller.output_max=np.asarray(settings['output_max']);controller.use_delta=False
    with pytest.raises(WorkflowError,match='relative'):source.validate_environment(env)


def test_recorded_source_identity_is_bound(tmp_path):
    np.savez_compressed(tmp_path/'proposals.npz',actions_0=np.zeros((1,7)),initial_0=np.ones(5))
    p=tmp_path/'proposals.npz';write_json(tmp_path/'source.json',{'schema':'gen2sim_recorded_command_source_v1',
        'command_contract':CONTRACT,'files':{'proposals.npz':{'bytes':p.stat().st_size,'sha256':sha256(p)}}})
    load_source(tmp_path/'source.json');p.write_bytes(b'changed')
    with pytest.raises(WorkflowError,match='identity differs'):load_source(tmp_path/'source.json')


def test_existing_policy_initialization_and_new_source_settings_are_explicit():
    from workflow.policy_evaluation import episode
    signature=inspect.signature(episode)
    assert signature.parameters['command_source'].default is None
    assert signature.parameters['initial_state'].default is None
    assert signature.parameters['wait_controls'].default==10
    p={'runtime':'r','source':'s','cases':[{'id':'demo0','demo_id':0,'seed':7,'env_seed':0,'observation_backend':'native_mujoco'}]}
    parameters(p)
    with pytest.raises(WorkflowError,match='Distinct'):parameters(dict(p,cases=p['cases']*2))
