import copy
from pathlib import Path
import sys

import pytest

from workflow.engine import WorkflowError,read_json,write_json
from workflow.submission import compile_submission,publish_submission
from workflow.queue_worker import publish
from workflow.test_engine import scene
from workflow.test_job import job


def inputs(tmp_path,scene):
    template=job(scene);item=template.pop('items')[0]
    template['resources']['steps']={'$binding':'steps'}
    item['inputs']['scene']['path']={'$data':['scenes','source.json']}
    plan={'schema':'gen2sim_submission_v1','id':'demo','templates':{'physics':template},'tasks':[
        {'id':'first','template':'physics','items':[item],'depends_on':[],'requires':['native'],'memory_mib':0},
        {'id':'after','template':'physics','items':[copy.deepcopy(item)],'depends_on':['first'],'requires':['native'],'memory_mib':0}]}
    slots=[{'id':f'gpu{i}','transport':'local','python':sys.executable,'pipeline_root':str(tmp_path/'pipeline'),
        'workspace_root':str(tmp_path/'workers'),'device_index':i,'capabilities':['native'],
        'bindings':{'steps':2},'data_roots':{'scenes':str(scene)}}for i in range(2)]
    site={'schema':'gen2sim_deployment_v1','slots':slots}
    a,b=tmp_path/'submission.json',tmp_path/'deployment.json';write_json(a,plan);write_json(b,site)
    return a,b,plan,site


def test_one_manifest_compiles_to_existing_job_contract_without_changing_graph_or_items(tmp_path,scene):
    a,b,_,_=inputs(tmp_path,scene);out=tmp_path/'compiled';index=compile_submission(a,b,out)
    assert index['source_manifest']==str(a.resolve())
    assert index['deployment_manifest']==str(b.resolve())
    assert read_json(out/'compilation.json')==index
    assert index['tasks']==2 and index['variants']==4
    assert index['job_files']==2
    for sid in ['gpu0','gpu1']:
        doc=read_json(out/'slots'/sid/'jobs/first.json')
        assert doc==job(scene)
    queue=read_json(out/'queue.json');assert queue['tasks'][1]['depends_on']==['first']
    assert queue['tasks'][0]['variants']['gpu0']==str(out/'slots/gpu0/jobs/first.json')
    receipt=publish_submission(out)
    assert receipt['status']=='PASS'and all(r['written']==0 for r in receipt['slots'])
    assert not(tmp_path/'workers').exists()


def test_missing_binding_preserves_diagnostic_and_removes_only_that_slot_variant(tmp_path,scene):
    a,b,_,site=inputs(tmp_path,scene);site['slots'][1]['data_roots']={};write_json(b,site)
    index=compile_submission(a,b,tmp_path/'one_slot')
    assert index['variants']==2
    assert len([x for x in index['diagnostics']if x['status']=='UNBOUND'])==2
    plan=read_json(a);plan['tasks'][0]['slots']=['gpu1'];write_json(a,plan)
    with pytest.raises(WorkflowError,match='no bound Job'):compile_submission(a,b,tmp_path/'none')
    assert read_json(tmp_path/'none/compilation.json')['status']=='FAILED'


def test_data_path_escape_and_nonzero_producer_budget_fail_before_execution(tmp_path,scene):
    a,b,plan,_=inputs(tmp_path,scene)
    plan['tasks'][0]['items'][0]['inputs']['scene']['path']={'$data':['scenes','../secret.json']};write_json(a,plan)
    with pytest.raises(WorkflowError,match='escapes'):compile_submission(a,b,tmp_path/'escape')
    a,b,plan,_=inputs(tmp_path,scene);plan['templates']['physics']['producer_budget']={'max_create_requests':1};write_json(a,plan)
    with pytest.raises(WorkflowError,match='zero create/plan'):compile_submission(a,b,tmp_path/'paid')


def test_unknown_operator_is_a_job_error_and_is_not_treated_as_missing_binding(tmp_path,scene):
    a,b,plan,_=inputs(tmp_path,scene);plan['templates']['physics']['workflow']['nodes'][0]['op']='unsupported';write_json(a,plan)
    with pytest.raises(WorkflowError):compile_submission(a,b,tmp_path/'bad_job')
    assert read_json(tmp_path/'bad_job/compilation.json')['status']=='FAILED'


def test_json_publication_is_idempotent_and_different_or_escaping_content_is_preserved(tmp_path):
    root=tmp_path/'published';request={'root':str(root),'files':{'jobs/one.json':{'value':1}}}
    assert publish(request)['written']==1
    assert publish(request)['existing']==1
    with pytest.raises(WorkflowError,match='identity differs'):publish({'root':str(root),'files':{'jobs/one.json':{'value':2}}})
    assert read_json(root/'jobs/one.json')=={'value':1}
    other=tmp_path/'other'
    with pytest.raises(WorkflowError,match='escapes'):publish({'root':str(other),'files':{'first.json':{},'../escape.json':{}}})
    assert not(other/'first.json').exists()
