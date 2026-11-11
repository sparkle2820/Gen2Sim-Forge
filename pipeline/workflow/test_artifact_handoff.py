"""Typed data availability across partial Jobs; full task dependencies stay strict."""
import copy
from pathlib import Path

import pytest

from workflow.engine import WorkflowError, read_json, write_json, sha256
from workflow.job import run_job
from workflow.artifact_handoff import available_exports, checked
from workflow.ready_queue import run_queue, document
from workflow.test_engine import scene
from workflow.test_job import job
from workflow.test_ready_queue import Backend, slots, task, config


def partial_job(scene, tmp_path):
    doc = job(scene)
    doc['workflow']['failure_policy'] = 'continue_independent'
    doc['workflow']['nodes'].insert(0, {'id': 'bad', 'op': 'import_scene', 'inputs': {},
        'parameters': {'source': str(tmp_path / 'absent.json')}})
    path = tmp_path / 'parent.json'; write_json(path, doc)
    work = tmp_path / 'parent'
    batch = run_job(path, work)
    assert batch['status'] == 'PARTIAL'
    return work, batch, available_exports(work, batch)['first']['scene']


def child_document():
    return {'schema': 'gen2sim_job_v1', 'producer_budget': {'max_create_requests': 0},
        'workflow': {'schema': 'gen2sim_workflow_v1', 'use': 'physics_diagnostic', 'nodes': [
            {'id': 'scene', 'op': 'import_job_scene', 'inputs': {},
             'parameters': {'source': {'$input': 'scene'}}},
            {'id': 'physics', 'op': 'check_mujoco', 'inputs': {'bundle': 'scene'},
             'parameters': {'physics_substeps': 2}}]},
        'items': [{'id': 'child', 'inputs': {'scene': {'kind': 'queue_artifact', 'binding': 'usable_scene'}}}],
        'outputs': {'scene': 'scene', 'physics': 'physics'}}


def test_partial_job_export_drives_real_consumer_and_keeps_frozen_payload(scene, tmp_path):
    work, batch, ref = partial_job(scene, tmp_path)
    path = tmp_path / 'child.json'; write_json(path, child_document())
    before = {r['path']: sha256(Path(ref['root']) / r['path']) for r in ref['files']}
    run = run_job(path, tmp_path / 'child', artifact_bindings={'usable_scene': ref})
    assert run['status'] == 'COMPLETED' and run['new_api_calls'] == 0
    row = read_json(tmp_path / 'child' / run['items'][0]['result'])
    root = (tmp_path / 'child' / run['items'][0]['result']).parent / row['artifacts']['scene']['path']
    assert {name: sha256(root / name) for name in before} == before
    assert list((root / 'upstream_exports').glob('*.json'))
    assert checked(ref, 'SceneBundle', 'physics_diagnostic') == Path(ref['root'])
    repeated = run_job(path, tmp_path / 'child', artifact_bindings={'usable_scene': ref})
    assert repeated['items'][0]['cached'] == 1
    assert {name: sha256(Path(ref['root']) / name) for name in before} == before


@pytest.mark.parametrize('case,pattern', [
    ('payload', 'payload identity'), ('receipt', 'receipt identity'),
    ('root', 'receipt identity'), ('type', 'type differs'), ('use', 'use is not admitted')])
def test_handoff_rejects_changed_or_incompatible_source(scene, tmp_path, case, pattern):
    _, _, ref = partial_job(scene, tmp_path)
    expected, use = 'SceneBundle', 'physics_diagnostic'
    if case == 'payload': (Path(ref['root']) / ref['files'][0]['path']).write_bytes(b'changed')
    elif case == 'receipt':
        path = Path(ref['workspace']) / 'batches' / ref['batch_id'] / ref['item_id'] / 'result.json'
        d = read_json(path); d['task_success'] = False; write_json(path, d)
    elif case == 'root': ref['root'] = str(tmp_path)
    elif case == 'type': expected = 'CalibratedObservations'
    else: use = 'training_input_smoke'
    with pytest.raises(WorkflowError, match=pattern): checked(ref, expected, use)


def test_unbound_artifact_input_is_a_blocked_item_without_consuming_scene(tmp_path):
    path = tmp_path / 'child.json'; write_json(path, child_document())
    batch = run_job(path, tmp_path / 'run')
    assert batch['blocked'] == 1 and batch['new_api_calls'] == 0
    row = read_json(tmp_path / 'run' / batch['items'][0]['result'])
    assert row['artifacts'] == {} and row['workflow_result']['phase'] == 'prepare_inputs'


def test_worker_preserves_scene_exports_when_selected_evaluation_is_partial(scene, tmp_path, monkeypatch):
    from workflow import queue_worker, job as job_module
    original = job_module.run_job
    def incomplete_evaluation(path, workspace, **options):
        batch = original(path, workspace, **options)
        item_path = workspace / batch['items'][0]['result']
        row = read_json(item_path); row['evaluation_status'] = 'PARTIAL'; write_json(item_path, row)
        return batch
    monkeypatch.setattr(job_module, 'run_job', incomplete_evaluation)
    monkeypatch.setattr(queue_worker, 'probe', lambda slot: {'status': 'READY', 'free_mib': 16000})
    path = tmp_path / 'job.json'; write_json(path, job(scene))
    work = tmp_path / 'worker'; work.mkdir()
    queue_worker.run({'work': str(work), 'job': str(path), 'slot': slots(tmp_path)[0], 'memory_mib': 0})
    result = read_json(work / 'receipt.json')
    assert result['status'] == 'PARTIAL' and result['exports']['first']['scene']['kind'] == 'SceneBundle'


class ArtifactBackend(Backend):
    def __init__(self, **kwargs):
        super().__init__(**kwargs); self.bindings = []
    def __call__(self, slot, op, request=None):
        value = super().__call__(slot, op, request)
        if op == 'launch' and request['task_id'] == 'consumer':
            self.bindings.append(copy.deepcopy(request.get('artifact_bindings')))
        if op != 'probe' and request['task_id'] == 'producer' and value.get('status') == 'COMPLETED':
            return {**value, 'status': 'PARTIAL', 'exports': {
                'first': {'scene': {'schema': 'test_reference', 'kind': 'SceneBundle'}}}}
        return value


def dependency(kind='SceneBundle', output='scene'):
    return {'usable_scene': {'task': 'producer', 'item': 'first', 'output': output, 'kind': kind}}


def tasks():
    producer = task('producer'); producer['variants'] = {'gpu0': '/jobs/producer.json'}
    consumer = task('consumer'); consumer['artifact_dependencies'] = dependency()
    consumer['variants'] = {'gpu1': '/jobs/consumer.json'}
    strict = task('strict', ['producer'])
    missing = task('missing'); missing['artifact_dependencies'] = dependency(output='absent')
    wrong = task('wrong'); wrong['artifact_dependencies'] = dependency(kind='CalibratedObservations')
    return [producer, consumer, strict, missing, wrong]


def test_only_named_export_dependency_releases_after_partial_parent(tmp_path):
    path = config(tmp_path, tasks()); backend = ArtifactBackend()
    state = run_queue(path, tmp_path / 'state', call=backend)
    assert state['status'] == 'PARTIAL'
    assert {k: v['status'] for k, v in state['tasks'].items()} == {
        'producer': 'PARTIAL', 'consumer': 'COMPLETED', 'strict': 'BLOCKED',
        'missing': 'BLOCKED', 'wrong': 'BLOCKED'}
    assert backend.bindings == [{'usable_scene': {'schema': 'test_reference', 'kind': 'SceneBundle'}}]
    before = list(backend.started)
    run_queue(path, tmp_path / 'state', call=backend)
    assert backend.started == before


def test_unknown_parent_receipt_waits_for_recovery_without_relaunch(tmp_path):
    path = config(tmp_path, tasks()[:2]); backend = ArtifactBackend(uncertain=['producer'])
    one = run_queue(path, tmp_path / 'state', call=backend)
    assert one['tasks']['producer']['status'] == 'UNKNOWN'
    assert one['tasks']['consumer']['status'] == 'BLOCKED'
    two = run_queue(path, tmp_path / 'state', call=backend)
    assert two['tasks']['producer']['status'] == 'PARTIAL'
    assert two['tasks']['consumer']['status'] == 'COMPLETED'
    assert [n for _, n in backend.started].count('producer') == 1


def test_artifact_dependency_does_not_assume_cross_host_file_visibility(tmp_path):
    path = config(tmp_path, tasks()[:2]); d = read_json(path)
    d['slots'][1].update(transport='ssh', ssh_host='other_host')
    write_json(path, d); backend = ArtifactBackend()
    state = run_queue(path, tmp_path / 'state', call=backend)
    assert state['tasks']['consumer']['status'] == 'UNSCHEDULABLE'
    assert 'host' in state['tasks']['consumer']['reason']
    assert [n for _, n in backend.started] == ['producer']


def test_artifact_edges_participate_in_cycle_and_unknown_parent_validation(tmp_path):
    path = config(tmp_path, tasks()[:2]); d = read_json(path)
    d['tasks'][0]['artifact_dependencies'] = {
        'back': {'task': 'consumer', 'item': 'first', 'output': 'scene', 'kind': 'SceneBundle'}}
    write_json(path, d)
    with pytest.raises(WorkflowError, match='cycle'): document(path)
    d['tasks'][0]['artifact_dependencies']['back']['task'] = 'unknown'
    write_json(path, d)
    with pytest.raises(WorkflowError, match='Unknown queue dependency'): document(path)


def test_submission_compiles_artifact_binding_and_rejects_undeclared_binding(tmp_path, scene):
    from workflow.submission import compile_submission
    from workflow.test_submission import inputs
    source, deployment, plan, _ = inputs(tmp_path, scene)
    child = child_document(); item = child.pop('items')[0]
    plan['templates']['consumer'] = child
    plan['tasks'][1].update(template='consumer', depends_on=[], items=[item],
        artifact_dependencies={'usable_scene': {'task': 'first', 'item': 'first',
                                               'output': 'scene', 'kind': 'SceneBundle'}})
    write_json(source, plan)
    result = compile_submission(source, deployment, tmp_path / 'compiled')
    queue = read_json(tmp_path / 'compiled/queue.json')
    assert result['status'] == 'PASS' and queue['tasks'][1]['artifact_dependencies']
    plan['tasks'][1]['artifact_dependencies'] = {}; write_json(source, plan)
    with pytest.raises(WorkflowError, match='no declared dependency binding'):
        compile_submission(source, deployment, tmp_path / 'unbound')
