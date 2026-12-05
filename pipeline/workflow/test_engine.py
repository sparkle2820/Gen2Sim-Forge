"""Contract regressions; the small physics fixture uses the installed MuJoCo."""
from pathlib import Path
import json
import sqlite3

import mujoco
import numpy as np
import pytest

from workflow.engine import WorkflowError, execute, read_json, sha256, validate
from workflow.nodes import registry


@pytest.fixture
def scene(tmp_path):
    root = tmp_path/'source'
    root.mkdir()
    xml = '<mujoco><worldbody><body><joint name="joint" type="slide" damping="10"/><geom type="box" size=".01 .01 .01" mass=".1"/></body></worldbody><actuator><motor joint="joint"/></actuator></mujoco>'
    (root/'scene.xml').write_text(xml)
    model = mujoco.MjModel.from_xml_path(str(root/'scene.xml'))
    data = mujoco.MjData(model)
    flag = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(model,flag))
    mujoco.mj_getState(model,data,state,flag)
    np.savez(root/'state.npz',integration=state,qacc=data.qacc)
    np.save(root/'bank.npy',np.zeros(3))
    (root/'task.bddl').write_text('contract-fixture; not a LIBERO task')
    document = {'schema':'gen2sim_scene_source_v1','allowed_uses':['physics_diagnostic'],
                'units':'m','frame':'MuJoCo world, +Z up',
                'source_runtime':{'mujoco':mujoco.__version__},
                'mjcf':'scene.xml','initial_state':'state.npz','initial_bank_state':'bank.npy','bddl':'task.bddl',
                'files':{p.name:{'bytes':p.stat().st_size,'sha256':sha256(p)} for p in root.iterdir()}}
    (root/'source.json').write_text(json.dumps(document))
    return root


def spec(scene, *, use='physics_diagnostic'):
    return {'schema':'gen2sim_workflow_v1','use':use,'nodes':[
        {'id':'source','op':'import_scene','inputs':{},'parameters':{'source':str(scene/'source.json')}},
        {'id':'packet','op':'package_scene','inputs':{'source':'source'},'parameters':{}},
        {'id':'physics','op':'check_mujoco','inputs':{'bundle':'packet'},'parameters':{'physics_substeps':2}},
    ]}


def run_spec(tmp_path,value):
    p = tmp_path/'workflow.json'
    p.write_text(json.dumps(value))
    return execute(p,tmp_path/'work',registry())


def test_real_consumer_and_resume(scene,tmp_path):
    first = run_spec(tmp_path,spec(scene))
    assert (first['executed'],first['cached']) == (3,0)
    report = read_json(Path(first['nodes'][-1]['artifact']['root'])/'report.json')
    assert report['nu'] == 1 and report['physics_substeps'] == 2
    second = run_spec(tmp_path,spec(scene))
    assert [n['status'] for n in second['nodes']] == ['CACHED','CACHED','SUCCEEDED']
    with sqlite3.connect(tmp_path/'work/state.sqlite3') as db:
        assert db.execute('SELECT COUNT(*) FROM runs WHERE status="SUCCEEDED"').fetchone()[0] == 2


def test_source_manifest_change_invalidates_downstream(scene,tmp_path):
    run_spec(tmp_path,spec(scene))
    source = read_json(scene/'source.json')
    source['variant'] = 'changed-input-contract'
    (scene/'source.json').write_text(json.dumps(source))
    result = run_spec(tmp_path,spec(scene))
    assert result['executed'] == 3 and result['cached'] == 0


def test_corrupt_cached_member_is_rebuilt(scene,tmp_path):
    initial = run_spec(tmp_path,spec(scene))
    root = Path(initial['nodes'][0]['artifact']['root'])
    (root/'task.bddl').write_text('changed cached bytes')
    result = run_spec(tmp_path,spec(scene))
    assert result['executed'] == 3
    assert (Path(result['nodes'][0]['artifact']['root'])/'task.bddl').read_text() == 'contract-fixture; not a LIBERO task'


def test_changed_original_member_fails_loudly(scene,tmp_path):
    (scene/'task.bddl').write_text('changed original bytes')
    with pytest.raises(WorkflowError,match='identity differs'):
        run_spec(tmp_path,spec(scene))
    with sqlite3.connect(tmp_path/'work/state.sqlite3') as db:
        assert db.execute('SELECT status FROM runs').fetchone()[0] == 'FAILED'
    assert read_json(tmp_path/'work/latest.json')['status'] == 'FAILED'


def test_source_use_cannot_be_promoted(scene,tmp_path):
    with pytest.raises(WorkflowError,match='use is not admitted'):
        run_spec(tmp_path,spec(scene,use='policy_training'))


def test_old_replay_contract_is_rejected(scene,tmp_path):
    d = read_json(scene/'source.json')
    d['schema'] = 'gen2sim2real_private_replay_bundle_v1'
    (scene/'source.json').write_text(json.dumps(d))
    with pytest.raises(WorkflowError,match='gen2sim_scene_source_v1'):
        run_spec(tmp_path,spec(scene,use='training_input_smoke'))


@pytest.mark.parametrize('mutation,pattern',[
    (lambda x:x['nodes'][1]['inputs'].update(source='missing'),'Missing dependency'),
    (lambda x:x['nodes'][2]['inputs'].update(bundle='source'),'Type mismatch'),
    (lambda x:x['nodes'][2]['parameters'].update(physics_substeps=0),'integer in'),
    (lambda x:x['nodes'][2]['parameters'].update(physics_substeps=True),'integer in'),
    (lambda x:x['nodes'][0].update(op='unregistered'),'Unknown node'),
    (lambda x:x['nodes'][1].update(id='source'),'Duplicate node'),
])
def test_preflight_rejects_invalid_graphs(scene,mutation,pattern):
    value = spec(scene)
    mutation(value)
    with pytest.raises(WorkflowError,match=pattern):
        validate(value,registry())


def test_dependency_cycle_rejected_with_compatible_ports():
    from workflow.engine import NodeType
    from workflow.nodes import package_scene
    identity_type = NodeType({'source':'SceneBundle'},'SceneBundle',package_scene,lambda p:None)
    value = {'schema':'gen2sim_workflow_v1','use':'physics_diagnostic','nodes':[
        {'id':'a','op':'copy','inputs':{'source':'b'},'parameters':{}},
        {'id':'b','op':'copy','inputs':{'source':'a'},'parameters':{}},
    ]}
    with pytest.raises(WorkflowError,match='cycle'):
        validate(value,{'copy':identity_type})


def test_workspace_rejects_parallel_writer(scene,tmp_path):
    work = tmp_path/'work'
    work.mkdir()
    (work/'execution.lock').write_text('{"pid":1}')
    with pytest.raises(WorkflowError,match='active or interrupted'):
        run_spec(tmp_path,spec(scene))
    assert not (work/'state.sqlite3').exists()


def test_relative_member_escape_rejected(scene,tmp_path):
    d = read_json(scene/'source.json')
    d['files']['../escape'] = next(iter(d['files'].values()))
    (scene/'source.json').write_text(json.dumps(d))
    with pytest.raises(WorkflowError,match='escapes'):
        run_spec(tmp_path,spec(scene))


def test_uncanonicalized_units_rejected(scene,tmp_path):
    d = read_json(scene/'source.json')
    d['units'] = 'mm'
    (scene/'source.json').write_text(json.dumps(d))
    with pytest.raises(WorkflowError,match='units/frame'):
        run_spec(tmp_path,spec(scene))


def test_relocated_bundle_import_runs_real_consumer(scene,tmp_path):
    import shutil
    first = run_spec(tmp_path,spec(scene))
    original = Path(first['nodes'][1]['artifact']['root'])
    relocated = tmp_path/'independent-location'
    shutil.copytree(original,relocated)
    value = {'schema':'gen2sim_workflow_v1','use':'physics_diagnostic','nodes':[
        {'id':'source','op':'import_bundle','inputs':{},'parameters':{'source':str(relocated/'bundle.json')}},
        {'id':'physics','op':'check_mujoco','inputs':{'bundle':'source'},'parameters':{'physics_substeps':2}},
    ]}
    second = run_spec(tmp_path,value)
    assert second['executed'] == 2
    report = read_json(Path(second['nodes'][-1]['artifact']['root'])/'report.json')
    assert report['nu'] == 1
