import json
from pathlib import Path
import pytest
from workflow.engine import WorkflowError, execute, read_json, sha256, write_json
from workflow.consumer_nodes import _eval_parameters, _train_parameters
from workflow.nodes import registry
from workflow.policy_evaluation import sha


def test_evaluation_digest_accepts_serialized_file_paths(tmp_path):
    p=tmp_path/'source.txt';p.write_text('original predicate implementation')
    assert sha(str(p))==sha256(p)


def test_imported_features_are_bound_and_relocatable(tmp_path):
    source=tmp_path/'source';source.mkdir()
    for name in ['features.pt','initial-projection.pt','samples.json']:(source/name).write_text('{}')
    doc={'schema':'gen2sim_frozen_oft_features_v1','base_ref':'fixed@revision','unnorm_key':'suite',
         'image_transform':'libero_rot180','allowed_uses':['learning_diagnostic'],
         'files':{p.name:{'bytes':p.stat().st_size,'sha256':sha256(p)}for p in source.iterdir()}}
    write_json(source/'source.json',doc)
    spec={'schema':'gen2sim_workflow_v1','use':'learning_diagnostic','nodes':[
        {'id':'features','op':'import_oft_features','inputs':{},'parameters':{'source':'source/source.json'}}]}
    write_json(tmp_path/'graph.json',spec)
    first=execute(tmp_path/'graph.json',tmp_path/'run',registry());assert first['executed']==1
    assert execute(tmp_path/'graph.json',tmp_path/'run',registry())['cached']==1
    (source/'features.pt').write_text('changed')
    with pytest.raises(WorkflowError,match='identity differs'):execute(tmp_path/'graph.json',tmp_path/'run',registry())


def test_consumer_case_and_optimization_contracts():
    with pytest.raises(WorkflowError,match='distinct'):_eval_parameters({'runtime':'r.json','cases':[{'id':'../escape'}]})
    with pytest.raises(WorkflowError,match='seed'):
        _train_parameters({'python':'python','seed':True,'updates':20,'batch_size':4,'learning_rate':.001,'gradient_clip':1.})


def test_scene_policy_requires_a_connected_scene_and_base_arm():
    from workflow.consumer_nodes import _scene_eval_parameters
    case={'id':'new_input','arm':'base','suite':'libero_object','task_index':7,'initial_state':0,'seed':7,'env_seed':0}
    _scene_eval_parameters({'runtime':'r.json','cases':[case]})
    with pytest.raises(WorkflowError,match='connected bundle'):
        _scene_eval_parameters({'runtime':'r.json','cases':[dict(case,scene='/another/scene')]})
    with pytest.raises(WorkflowError,match='arm'):
        _scene_eval_parameters({'runtime':'r.json','cases':[dict(case,arm='candidate')]})


def test_scene_policy_binds_graph_artifact_and_validates_task(tmp_path, monkeypatch):
    import workflow.consumer_nodes as module
    import workflow.nodes as nodes
    from workflow.engine import Artifact, Context
    folder=tmp_path/'connected';folder.mkdir();out=tmp_path/'out';out.mkdir()
    source=Artifact('SceneBundle',folder,('physics_diagnostic',))
    monkeypatch.setattr(nodes,'_bundle',lambda artifact,use:{'task':{'suite':'libero_object','index':7},'allowed_uses':[use]})
    profile={'python':'python','device_index':0,'pipeline_root':'pipeline','openvla_root':'oft','libero_root':'libero'}
    monkeypatch.setattr(module,'runtime_profile',lambda path:profile)
    requests=[]
    def worker(python,mode,request,context,env):
        requests.append(request)
        write_json(context.output/'evaluation.json',{'status':'COMPLETED','task_success':False})
    monkeypatch.setattr(module,'_worker',worker)
    case={'id':'new_input','arm':'base','suite':'libero_object','task_index':7,'initial_state':0,'seed':7,'env_seed':0}
    result=module.evaluate_scene({'runtime':'r.json','cases':[case]},{'bundle':source},Context(tmp_path,out,'physics_diagnostic'))
    assert result.kind=='PolicyEvaluation' and requests[0]['cases'][0]['scene']==str(folder)
    assert 'projection' not in requests[0]
    with pytest.raises(ValueError,match='task differ'):
        module.evaluate_scene({'runtime':'r.json','cases':[dict(case,task_index=9)]},{'bundle':source},Context(tmp_path,out,'physics_diagnostic'))
    assert len(requests)==1


def test_original_subgoals_match_the_official_global_conjunction():
    import ast
    from workflow.evaluation_contract import original_goal_diagnostics
    import os
    upstream=Path(os.environ.get('LIBERO_ROOT',str(Path(__file__).resolve().parents[2]/'upstream/LIBERO')))
    source=upstream/'libero/libero/envs/problems/libero_living_room_tabletop_manipulation.py'
    if not source.is_file():pytest.skip('Official LIBERO source requires configured LIBERO_ROOT')
    tree=ast.parse(source.read_text());method=next(n for n in ast.walk(tree)if isinstance(n,ast.FunctionDef)and n.name=='_check_success')
    namespace={};exec(compile(ast.Module(body=[method],type_ignores=[]),str(source),'exec'),namespace)
    class Domain:
        parsed_problem={'goal_state':[['on','generated_mug','plate'],['up','pudding']]}
        def _eval_predicate(self,state):return state[0]=='on'
    domain=Domain();expected=bool(namespace['_check_success'](domain))
    rows=original_goal_diagnostics(domain,expected)
    assert expected is False and [x['value']for x in rows]==[True,False]
    with pytest.raises(ValueError,match='global success'):original_goal_diagnostics(domain,True)
