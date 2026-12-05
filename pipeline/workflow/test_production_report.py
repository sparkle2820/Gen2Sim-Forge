"""Observable batch yields, branch isolation, and unchanged fail-fast behavior."""
import copy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from workflow.engine import WorkflowError, read_json, write_json
from workflow.job import run_job
from workflow.production_report import summarize, summarize_workspace
from workflow.test_engine import scene
from workflow.test_job import job


def run(tmp_path, doc, folder='work'):
    path = tmp_path / 'job.json'
    write_json(path, doc)
    return run_job(path, tmp_path / folder)


def test_actual_job_reports_missing_input_and_keeps_task_false_separate(scene, tmp_path):
    doc = job(scene)
    bad = copy.deepcopy(doc['items'][0])
    bad['id'] = 'missing'
    bad['inputs']['scene']['path'] = str(tmp_path / 'absent.json')
    doc['items'].append(bad)
    batch = run(tmp_path, doc)
    report = read_json(tmp_path / 'work' / batch['production_summary'])
    assert report['planned_items'] == report['observed_items'] == 2
    assert report['execution_counts']['COMPLETED'] == report['execution_counts']['FAILED'] == 1
    assert report['task_result_counts'] == {'true': 0, 'false': 0, 'unobserved': 2}
    assert report['stages']['physics_consumer']['requested_items'] == 2
    assert report['stages']['physics_consumer']['completed_items'] == 1
    assert report['stages']['physics_consumer']['not_run_items'] == 1
    assert report['exported_artifacts_by_kind'] == {'SceneBundle': 1, 'PhysicsReport': 1}
    assert 'gaussian_fit' not in report['stages']
    assert report['performance_eligible'] is False and report['new_api_calls'] == 0
    assert summarize_workspace(tmp_path / 'work')['stages'] == report['stages']
    results = [read_json(tmp_path / 'work' / r['result']) for r in batch['items']]
    results[0]['task_success'] = False
    assert summarize(doc, batch, results)['task_result_counts'] == {
        'true': 0, 'false': 1, 'unobserved': 1}


def test_cached_batch_and_frozen_earlier_batch_have_distinct_denominators(scene, tmp_path):
    doc = job(scene)
    first = run(tmp_path, doc)
    second = run(tmp_path, doc)
    old = summarize_workspace(tmp_path / 'work', 'batches/' + first['run_id'] + '/result.json')
    new = summarize_workspace(tmp_path / 'work')
    assert old['observed_items'] == new['observed_items'] == 1
    assert old['stages']['physics_consumer']['executed_nodes'] == 1
    assert new['stages']['scene_import']['cached_nodes'] == 1
    assert new['stages']['physics_consumer']['executed_nodes'] == 1
    assert old['batch_run_id'] != second['run_id']
    frozen = tmp_path / 'work' / 'batches' / first['run_id'] / 'result.json'
    before = frozen.read_bytes()
    completed = subprocess.run([sys.executable, '-m', 'workflow', 'summarize-job',
        str(tmp_path / 'work'), '--result', 'batches/' + first['run_id'] + '/result.json',
        '--output', str(tmp_path / 'summary.json')], capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    assert read_json(tmp_path / 'summary.json')['source'] == old['source']
    assert frozen.read_bytes() == before


def branched(scene, tmp_path):
    doc = job(scene)
    doc['workflow']['nodes'] = [
        {'id': 'bad', 'op': 'import_scene', 'inputs': {},
         'parameters': {'source': str(tmp_path / 'unavailable.json')}},
        {'id': 'after_bad', 'op': 'package_scene', 'inputs': {'source': 'bad'}, 'parameters': {}},
        *doc['workflow']['nodes']]
    doc['outputs']['blocked_scene'] = 'after_bad'
    return doc


def test_independent_real_physics_survives_failed_branch_and_caches(scene, tmp_path):
    doc = branched(scene, tmp_path)
    doc['workflow']['failure_policy'] = 'continue_independent'
    first = run(tmp_path, doc)
    assert first['status'] == 'PARTIAL' and first['partial'] == 1
    result = read_json(tmp_path / 'work' / first['items'][0]['result'])
    states = {row['id']: row['status'] for row in result['workflow_result']['nodes']}
    assert states == {'bad': 'FAILED', 'source': 'SUCCEEDED', 'after_bad': 'BLOCKED',
                      'scene': 'SUCCEEDED', 'physics': 'SUCCEEDED'}
    assert result['task_success'] is None
    assert set(result['artifacts']) == {'scene', 'physics'}
    report = read_json(tmp_path / 'work' / first['production_summary'])
    assert report['stages']['scene_import']['failed_items'] == 1
    assert report['stages']['scene_packaging']['partial_items'] == 1
    assert report['stages']['physics_consumer']['completed_items'] == 1
    second = run(tmp_path, doc)
    assert second['items'][0]['cached'] == 2
    repeated = summarize_workspace(tmp_path / 'work')
    assert repeated['stages']['scene_packaging']['cached_nodes'] == 1
    assert repeated['items'][0]['stages']['scene_import']['nodes'][0]['status'] == 'FAILED'


def test_default_failure_stops_independent_branch_and_cli_partial_is_nonzero(scene, tmp_path):
    doc = branched(scene, tmp_path)
    batch = run(tmp_path, doc)
    assert batch['failed'] == 1 and batch['partial'] == 0
    result = read_json(tmp_path / 'work' / batch['items'][0]['result'])
    assert result['artifacts'] == {}
    assert result['workflow_result']['node'] == 'bad'
    report = summarize_workspace(tmp_path / 'work')
    assert report['stages']['physics_consumer']['not_run_items'] == 1
    graph = doc['workflow']
    graph['nodes'] = graph['nodes'][:2]
    graph['failure_policy'] = 'continue_independent'
    path = tmp_path / 'graph.json'
    write_json(path, graph)
    command = subprocess.run([sys.executable, '-m', 'workflow', 'run', str(path),
        '--workspace', str(tmp_path / 'graph-work')], capture_output=True, text=True)
    assert command.returncode == 2
    assert json.loads(command.stdout)['status'] == 'PARTIAL'


@pytest.mark.parametrize('change,pattern', [
    ('status', 'statuses differ'), ('configuration', 'configuration differs'),
    ('timing', 'finite nonnegative'), ('operation', 'operation or node state'),
    ('cross_batch', 'batch identity'), ('escape', 'escapes')])
def test_tampered_receipts_are_rejected_without_executing_consumers(scene, tmp_path, change, pattern):
    batch = run(tmp_path, job(scene))
    folder = tmp_path / 'work'
    path = folder / batch['items'][0]['result']
    row = read_json(path)
    if change == 'status': row['status'] = 'FAILED'
    elif change == 'configuration': row['input_configuration']['parameters'] = {'different': True}
    elif change == 'timing': row['timing']['prepare_s'] = float('nan')
    elif change == 'operation': row['workflow_result']['nodes'][0]['op'] = 'fit_gaussian'
    else:
        batch['items'][0]['result'] = ('batches/other/' + row['item_id'] + '/result.json'
                                      if change == 'cross_batch' else '../outside.json')
        write_json(folder / 'latest.json', batch)
    write_json(path, row)
    with pytest.raises(WorkflowError, match=pattern): summarize_workspace(folder)


def test_summary_counts_unobserved_items_in_an_interrupted_batch(scene, tmp_path):
    doc = job(scene)
    batch = run(tmp_path, doc)
    row = read_json(tmp_path / 'work' / batch['items'][0]['result'])
    extra = copy.deepcopy(doc['items'][0]); extra['id'] = 'second'
    doc['items'].append(extra)
    report = summarize(doc, batch, [row])
    assert report['planned_items'] == 2 and report['unobserved_items'] == 1
    assert report['stages']['physics_consumer']['requested_items'] == 2
    assert report['stages']['physics_consumer']['unobserved_items'] == 1


def test_existing_template_bindings_and_optional_source_notes_remain_accepted(scene, tmp_path):
    doc = job(scene)
    doc['resources']['source_operation'] = 'import_scene'
    doc['workflow']['nodes'][0]['op'] = {'$resource': 'source_operation'}
    doc['items'][0]['inputs']['scene']['generator'] = 'legacy user note'
    batch = run(tmp_path, doc)
    assert batch['status'] == 'COMPLETED'
    report = summarize_workspace(tmp_path / 'work')
    assert report['stages']['scene_import']['completed_items'] == 1
    assert report['items'][0]['producers'][0]['model_family'] == 'undeclared'
