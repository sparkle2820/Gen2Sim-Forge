import copy
import pytest
from workflow.engine import WorkflowError, execute, read_json, write_json
from workflow.proxy_selection import choose
from workflow.nodes import registry


def fixture():
    catalog={'schema':'gen2sim_proxy_catalog_v1','allowed_uses':['physics_diagnostic'],'candidates':[
        {'id':f'c{i}','cost':1.,'features':{'parameter':v,'contact':v},'visual_distance':i/10}
        for i,v in enumerate([0.,.5,1.])]}
    plan={'method':'contact_coverage','count':1,'budget':1.,'seed':19,'parameter_features':['parameter'],
          'contact_features':['contact'],'bounds':{'parameter':[0,1],'contact':[0,1]}}
    return catalog,plan


def test_representation_choice_has_a_known_independent_solution():
    catalog,plan=fixture()
    assert choose(catalog,plan)['selected_ids']==['c1']
    assert choose(catalog,dict(plan,method='silhouette_priority'))['selected_ids']==['c0']
    catalog['candidates'].reverse()
    assert choose(catalog,plan)['selected_ids']==['c1']


def test_budget_denominator_and_no_outcome_leakage():
    catalog,plan=fixture();result=choose(catalog,dict(plan,count=3,budget=2.))
    assert result['spent']==2. and result['selected_count']==2 and result['status']=='BUDGET_LIMITED'
    catalog['candidates'][0]['task_success']=False
    with pytest.raises(WorkflowError,match='Outcome'):choose(catalog,plan)


def test_input_change_invalidates_the_cached_selection(tmp_path):
    catalog,plan=fixture();write_json(tmp_path/'catalog.json',catalog)
    graph={'schema':'gen2sim_workflow_v1','use':'physics_diagnostic','nodes':[
        {'id':'selected','op':'select_proxy_candidates','inputs':{},'parameters':{'source':'catalog.json','plan':plan}}]}
    write_json(tmp_path/'graph.json',graph)
    first=execute(tmp_path/'graph.json',tmp_path/'run',registry());assert first['executed']==1
    assert execute(tmp_path/'graph.json',tmp_path/'run',registry())['cached']==1
    catalog['candidates'][1]['features']['contact']=.99;write_json(tmp_path/'catalog.json',catalog)
    changed=execute(tmp_path/'graph.json',tmp_path/'run',registry());assert changed['executed']==1
    assert read_json(__import__('pathlib').Path(changed['nodes'][0]['artifact']['root'])/'selection.json')['selected_count']==1
