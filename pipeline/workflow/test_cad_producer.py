import copy
import json
from pathlib import Path

import numpy as np
import pytest

from workflow.cad_plan import validate
from workflow.cad_producer import prepare_plan
from workflow.engine import WorkflowError, read_json, sha256, write_json
from workflow.providers import ProducerBlocked, ProducerPending
from workflow.test_mesh_nodes import mesh_source


@pytest.fixture
def plan():
    return {'schema':'cad_camera_plan_v1','planner':'fixture_model','units':'m','assets':[
        {'id':'mug','kind':'handled_mug','radius':.04,'height':.1,'wall':.005,
         'handle_radius':.025,'handle_tube':.006,'color':[.1,.3,.7,1]}],
        'camera':{'frames':24,'fps':8,'resolution':256,'vertical_fov_degrees':45,
                  'radius_bbox_diagonals':1.8,'schemes':['arc90','orbit360','multi_elevation'],
                  'holdout_seed':7,'holdout_frames':48},'scope':'contract fixture'}


@pytest.fixture
def source():
    return {'kind':'vlm_blender','action':'create','asset_id':'mug','blender':'blender',
            'quote_usd':.003,'allowed_uses':['physics_diagnostic'],
            'request':{'model':'fixture_model','messages':[{'role':'user','content':'bounded CAD JSON'}],
                       'max_tokens':2048,'response_format':{'type':'json_object'}}}


class Fake:
    def __init__(self,*replies):self.replies=list(replies);self.calls=0
    def key(self):return 'fixture-key'
    def request(self,body):
        self.calls+=1
        value=self.replies.pop(0)
        if isinstance(value,Exception):raise value
        return value


def response(plan):
    return 200,{'choices':[{'finish_reason':'stop','message':{'content':json.dumps(plan)}}]}


def invoke(tmp_path,source,client,*,execute=True):
    return prepare_plan(source,tmp_path,tmp_path/'plans',tmp_path/'ledger.sqlite3',
                        {'max_plan_requests':1,'max_reserved_usd':.01},execute,{},client)


def test_plan_ready_and_replay_without_second_paid_call(plan,source,tmp_path):
    client=Fake(response(plan))
    first,meta=invoke(tmp_path,source,client)
    assert validate(read_json(first))['assets'][0]['id']=='mug'
    assert invoke(tmp_path,source,client,execute=False)[0]==first
    assert client.calls==1


def test_uncertain_planner_does_not_resubmit(source,tmp_path):
    client=Fake(TimeoutError('ambiguous outcome'))
    for _ in range(2):
        with pytest.raises(ProducerPending):invoke(tmp_path,source,client)
    assert client.calls==1


def test_planner_budget_and_disabled_network(plan,source,tmp_path):
    client=Fake(response(plan))
    with pytest.raises(ProducerPending,match='EXECUTION_DISABLED'):invoke(tmp_path,source,client,execute=False)
    assert client.calls==0
    invoke(tmp_path,source,client)
    changed=copy.deepcopy(source);changed['request']['messages'][0]['content']='different request'
    with pytest.raises(ProducerBlocked,match='BUDGET_EXHAUSTED'):invoke(tmp_path,changed,client)
    assert client.calls==1


def test_saved_plan_receipt_binds_the_original_api_output(plan,source,tmp_path):
    write_json(tmp_path/'plan.json',plan)
    write_json(tmp_path/'receipt.json',{'status':'COMPLETED','spec_sha256':sha256(tmp_path/'plan.json'),'model_requested':'fixture_model'})
    source.update(action='reuse',plan={'path':'plan.json','sha256':sha256(tmp_path/'plan.json')},
                  receipt={'path':'receipt.json','sha256':sha256(tmp_path/'receipt.json')})
    assert invoke(tmp_path,source,Fake(),execute=False)[1]['plan_origin']=='completed_api_response'
    changed=read_json(tmp_path/'receipt.json');changed['spec_sha256']='0'*64;write_json(tmp_path/'receipt.json',changed)
    source['receipt']['sha256']=sha256(tmp_path/'receipt.json')
    with pytest.raises(WorkflowError,match='RECEIPT_DIFFERS'):invoke(tmp_path,source,Fake(),execute=False)


def test_changed_or_missing_ready_plan_is_not_recreated(plan,source,tmp_path):
    client=Fake(response(plan));path,_=invoke(tmp_path,source,client);path.unlink()
    with pytest.raises(ProducerBlocked,match='MISSING_OR_CHANGED'):invoke(tmp_path,source,client)
    assert client.calls==1


def test_local_builder_failure_preserves_the_paid_planner(plan,source,tmp_path,monkeypatch):
    import workflow.cad_producer as module
    client=Fake(response(plan));monkeypatch.setattr(module,'DeepSeekTransport',lambda *args:client)
    def broken(*args):raise WorkflowError('local Blender resource failure')
    monkeypatch.setattr(module,'build_asset',broken)
    for _ in range(2):
        with pytest.raises(WorkflowError,match='local Blender'):
            module.prepare(source,tmp_path,tmp_path/'out',tmp_path/'ledger.sqlite3',
                           {'max_plan_requests':1,'max_reserved_usd':.01},True,{})
    assert client.calls==1


def test_schema_rejects_executable_asset_fields(plan):
    plan['assets'][0]['python']='import os'
    with pytest.raises(ValueError,match='ASSET_FIELDS'):validate(plan)


def test_actual_solid_mesh_observations_use_shared_known_cameras(mesh_source,tmp_path):
    from workflow.engine import Context
    from workflow.mesh_nodes import import_mesh
    from workflow.asset_observation_nodes import render
    imported=tmp_path/'mesh';imported.mkdir()
    transform=[[1,0,0,0],[0,0,-1,0],[0,1,0,0],[0,0,0,1]]
    mesh=import_mesh({'source':str(mesh_source/'source.json'),'scale':1,'T_asset_source':transform},{},
                     Context(tmp_path,imported,'physics_diagnostic'))
    output=tmp_path/'observations';output.mkdir()
    result=render({}, {'mesh':mesh},Context(tmp_path,output,'physics_diagnostic'))
    doc=read_json(result.root/'observations.json');contract=read_json(result.root/'render-contract.json')
    assert len(doc['train'])==24 and len(doc['heldout'])==8
    assert contract['source_texture_sha256'] is None
    assert contract['source_rgba']==[.1,.4,.7,1]
    assert all(row['mask_pixels']>50 for row in contract['checks'])
