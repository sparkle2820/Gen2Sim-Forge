"""Real child-process contracts for local CPU preparation and recovery."""
import copy
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest

from workflow.cpu_batch import cpu_document, run_cpu_batch
from workflow.engine import WorkflowError, read_json, write_json
from workflow.job import run_job
from workflow.test_engine import scene

pytestmark = pytest.mark.skipif(os.name != 'posix', reason='CPU preparation uses POSIX process groups')


def document(source, names=('first', 'second', 'third')):
    return {'schema': 'gen2sim_job_v1', 'workflow': {
        'schema': 'gen2sim_workflow_v1', 'use': 'physics_diagnostic', 'nodes': [
            {'id': 'source', 'op': 'import_scene', 'inputs': {}, 'parameters': {'source': {'$input': 'scene'}}},
            {'id': 'packet', 'op': 'package_scene', 'inputs': {'source': 'source'}, 'parameters': {}},
            {'id': 'physics', 'op': 'check_mujoco', 'inputs': {'bundle': 'packet'}, 'parameters': {'physics_substeps': 2}}]},
        'producer_budget': {'max_create_requests': 0, 'max_plan_requests': 0},
        'outputs': {'scene': 'packet', 'physics': 'physics'},
        'items': [{'id': name, 'inputs': {'scene': {'kind': 'manifest', 'path': str(source / 'source.json')}}}
                  for name in names]}


def write(tmp_path, value):
    path = tmp_path / 'job.json'; write_json(path, value); return path


def test_real_parallel_items_keep_order_bound_GPU_mask_and_named_exports(scene, tmp_path, monkeypatch):
    """Three small native scene consumers overlap while only two workers live.

    Their real immutable SceneBundle exports must remain consumable, and the
    child environment must hide the parent's configured GPU.
    """
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0')
    result = run_cpu_batch(write(tmp_path, document(scene)), tmp_path / 'batch', max_workers=2)
    assert result['status'] == 'COMPLETED' and result['peak_workers'] == 2
    assert [row['id'] for row in result['items']] == ['first', 'second', 'third']
    assert all(row['cuda_visible_devices'] == '-1' for row in result['items'])
    assert all(row['executed'] == 3 for row in result['items'])
    assert list(result['exports']) == ['first', 'second', 'third']
    from workflow.artifact_handoff import checked
    for outputs in result['exports'].values():
        assert checked(outputs['scene'], 'SceneBundle', 'physics_diagnostic').is_dir()
    active = peak = 0
    for event in result['events']:
        active += 1 if event['event'] == 'started' else -1
        peak = max(peak, active)
    assert active == 0 and peak == 2


def test_missing_input_failure_keeps_other_items_and_original_denominator(scene, tmp_path):
    """An actual missing source is a failed item, never a batch-wide retry.

    Independent real scenes still execute and retain their named outputs.
    """
    doc = document(scene); doc['items'][1]['inputs']['scene']['path'] = 'absent.json'
    result = run_cpu_batch(write(tmp_path, doc), tmp_path / 'batch', max_workers=2)
    assert result['status'] == 'PARTIAL'
    assert result['counts'] == {'COMPLETED': 2, 'FAILED': 1}
    assert [r['status'] for r in result['items']] == ['COMPLETED', 'FAILED', 'COMPLETED']
    assert set(result['exports']) == {'first', 'third'}
    assert result['new_api_calls'] == 0


def test_partial_graph_keeps_ready_named_scene_export(scene, tmp_path):
    """A missing independent branch leaves the valid scene available.

    The parent preserves the underlying PARTIAL outcome and its original item
    denominator while exposing only an actually produced named export.
    """
    doc = document(scene, ('first',))
    doc['workflow']['failure_policy'] = 'continue_independent'
    doc['workflow']['nodes'] = doc['workflow']['nodes'][:2] + [
        {'id': 'absent', 'op': 'import_scene', 'inputs': {}, 'parameters': {'source': 'missing.json'}}]
    doc['outputs'] = {'scene': 'packet', 'absent': 'absent'}
    result = run_cpu_batch(write(tmp_path, doc), tmp_path / 'batch')
    assert result['status'] == 'PARTIAL' and result['counts'] == {'PARTIAL': 1}
    assert set(result['exports']['first']) == {'scene'}


def test_explicit_resume_reuses_engine_cache_and_rechecks_changed_input(scene, tmp_path):
    """A new controller run consults engine identities, not old success flags.

    Scene import/package cache; the native noncacheable consumer still runs.
    A source change invalidates the cached graph under the same item identity.
    """
    path = write(tmp_path, document(scene, ('first',)))
    first = run_cpu_batch(path, tmp_path / 'batch')
    again = run_cpu_batch(path, tmp_path / 'batch')
    assert first['run_id'] != again['run_id']
    assert (again['items'][0]['cached'], again['items'][0]['executed']) == (2, 1)
    source = read_json(scene / 'source.json'); source['variant'] = 'new-declared-source'
    write_json(scene / 'source.json', source)
    changed = run_cpu_batch(path, tmp_path / 'batch')
    assert (changed['items'][0]['cached'], changed['items'][0]['executed']) == (0, 3)


def test_relative_source_paths_keep_original_job_base_and_selection_order(scene, tmp_path):
    """Child workspaces sit elsewhere; relative inputs retain the original base.

    Explicit selection also preserves the original Job's ordering.
    """
    doc = document(scene)
    for item in doc['items']:
        item['inputs']['scene']['path'] = 'source/source.json'
    path = write(tmp_path, doc)
    result = run_cpu_batch(path, tmp_path / 'elsewhere/batch', max_workers=2)
    assert result['status'] == 'COMPLETED'
    selected = run_job(path, tmp_path / 'selected', item_ids=['third', 'first'])
    assert [row['id'] for row in selected['items']] == ['first', 'third']


@pytest.mark.parametrize('selection', [[], ['unknown'], ['first', 'first']])
def test_invalid_item_selection_is_explicit(scene, tmp_path, selection):
    path = write(tmp_path, document(scene))
    with pytest.raises(WorkflowError, match='item_ids'):
        run_job(path, tmp_path / 'batch', item_ids=selection)


def test_selection_validates_only_selected_graphs_but_default_validates_full_job(scene, tmp_path):
    """A standalone selection has one graph-validation scope.

    CPU batch admission still validates the complete original configuration first;
    selected child calls avoid repeatedly validating unrelated item graphs.
    """
    doc = document(scene)
    doc['workflow']['nodes'][-1]['parameters']['physics_substeps'] = {'$parameter': 'steps'}
    for item in doc['items']:
        item['parameters'] = {'steps': 2}
    doc['items'][1]['parameters']['steps'] = 1000
    path = write(tmp_path, doc)
    assert run_job(path, tmp_path / 'selected', item_ids=['first'])['status'] == 'COMPLETED'
    with pytest.raises(WorkflowError, match='physics_substeps'):
        cpu_document(path)


def test_GPU_operations_nonlocal_sources_and_nonzero_budget_are_rejected(scene, tmp_path):
    """Unsafe execution routes are rejected before allocating a batch workspace."""
    path = write(tmp_path, document(scene))
    for mutate in ['op', 'source', 'budget']:
        doc = document(scene)
        if mutate == 'op':
            doc['workflow']['nodes'] = [
                {'id': 'bundle', 'op': 'import_bundle', 'inputs': {}, 'parameters': {'source': {'$input': 'scene'}}},
                {'id': 'appearance', 'op': 'check_gaussian_scene', 'inputs': {'bundle': 'bundle'}, 'parameters': {'python': '/REPLACE/python'}}]
            doc['outputs'] = {'appearance': 'appearance'}
        elif mutate == 'source':
            doc['items'][0]['inputs']['scene'] = {'kind': 'queue_artifact', 'binding': 'existing'}
        else:
            doc['producer_budget']['max_plan_requests'] = 1
        write_json(path, doc)
        with pytest.raises(WorkflowError, match='CPU preparation'):
            run_cpu_batch(path, tmp_path / 'batch')
    assert not (tmp_path / 'batch').exists()


def _sleeping_interpreter(tmp_path):
    script = tmp_path / 'slow-python'
    script.write_text('#!' + sys.executable + '''
import os,subprocess,sys,time
from pathlib import Path
out=Path(sys.argv[sys.argv.index('--output')+1]);out.mkdir(parents=True,exist_ok=True)
child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'])
Path(os.environ['CPU_TEST_PID_FILE']).write_text(str(child.pid))
Path(os.environ['CPU_TEST_MASK_FILE']).write_text(os.environ.get('CUDA_VISIBLE_DEVICES','missing'))
time.sleep(60)
''')
    script.chmod(0o755)
    return script


def _slow_job(tmp_path):
    script = _sleeping_interpreter(tmp_path)
    doc = {'schema': 'gen2sim_job_v1', 'workflow': {'schema': 'gen2sim_workflow_v1',
        'use': 'physics_diagnostic', 'nodes': [
            {'id': 'source', 'op': 'import_scene', 'inputs': {}, 'parameters': {'source': {'$input': 'task'}}}]},
        'outputs': {'source': 'source'}, 'items': [{'id': 'slow', 'inputs': {'task': {
            'kind': 'libero_task', 'semantic_object': 'mug', 'python': str(script),
            'settings': {'suite': 'libero_10', 'index': 6, 'initial_state_index': 0, 'env_seed': 0}}}}]}
    return write(tmp_path, doc)


def _alive(pid):
    path = Path('/proc') / str(pid) / 'stat'
    return path.exists() and path.read_text().split()[2] != 'Z'


def test_timeout_reclaims_owned_helper_process_group_and_lock(tmp_path, monkeypatch):
    """A slow external task interpreter creates a real descendant process.

    A deadline must terminate that owned group and free its known Job lock.
    """
    pidfile, maskfile = tmp_path / 'pid', tmp_path / 'mask'
    monkeypatch.setenv('CPU_TEST_PID_FILE', str(pidfile)); monkeypatch.setenv('CPU_TEST_MASK_FILE', str(maskfile))
    result = run_cpu_batch(_slow_job(tmp_path), tmp_path / 'batch', item_timeout_s=1.5)
    assert result['status'] == 'FAILED' and 'deadline' in result['items'][0]['error']
    assert pidfile.is_file() and maskfile.read_text() == '-1'
    pid = int(pidfile.read_text()); deadline = time.monotonic() + 2
    while _alive(pid) and time.monotonic() < deadline:
        time.sleep(.02)
    assert not _alive(pid)
    assert not (tmp_path / 'batch/items/slow/job/job.lock').exists()


@pytest.mark.parametrize('signum', [signal.SIGINT, signal.SIGTERM])
@pytest.mark.parametrize('entry', ['module', 'public_cli'])
def test_controller_interrupt_reclaims_active_process_group(tmp_path, monkeypatch, signum, entry):
    """Both CLI entries reclaim owned workers on real SIGINT and SIGTERM.

    The external helper's descendant and both known locks must be gone before
    the command returns, allowing an explicit later resume of cached work.
    """
    pidfile, maskfile = tmp_path / 'pid', tmp_path / 'mask'
    monkeypatch.setenv('CPU_TEST_PID_FILE', str(pidfile)); monkeypatch.setenv('CPU_TEST_MASK_FILE', str(maskfile))
    path = _slow_job(tmp_path)
    command = ([sys.executable, '-B', '-m', 'workflow.cpu_batch'] if entry == 'module' else
               [sys.executable, '-B', '-m', 'workflow', 'run-cpu-batch'])
    controller = subprocess.Popen([*command, str(path),
        '--workspace', str(tmp_path / 'batch')], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.monotonic() + 5
        while not pidfile.exists() and time.monotonic() < deadline:
            time.sleep(.02)
        assert pidfile.exists()
        controller.send_signal(signum)
        controller.communicate(timeout=5)
        assert controller.returncode != 0
        assert not _alive(int(pidfile.read_text()))
        assert not (tmp_path / 'batch/job.lock').exists()
        assert not (tmp_path / 'batch/items/slow/job/job.lock').exists()
        assert read_json(tmp_path / 'batch/latest.json')['status'] == 'INTERRUPTED'
    finally:
        if controller.poll() is None:
            controller.kill(); controller.communicate(timeout=5)
