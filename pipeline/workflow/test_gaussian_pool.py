"""Lifecycle tests with a fixture process; numerical CUDA parity uses the local experiment."""
import os
from pathlib import Path
import sys

import pytest

from workflow.engine import WorkflowError, read_json, write_json
from workflow.gaussian_pool import ACTIVE, GaussianWorker, gaussian_workers
from workflow.test_engine import scene


@pytest.fixture
def worker(tmp_path):
    package = tmp_path / 'fixture-code/workflow'; package.mkdir(parents=True)
    (package / '__init__.py').write_text('')
    (package / 'gaussian_worker.py').write_text('''import sys,json,os
from pathlib import Path
for line in sys.stdin:
 m=json.loads(line);r=json.loads(Path(m['request']).read_text());out=Path(r['output'])
 response={'status':'FAILED','error':'fixture failure'}if r.get('fail')else{'status':'PASS','memory_after':{'allocated_bytes':0,'reserved_bytes':0}}
 (out/'fixture.json').write_text(json.dumps({'pid':os.getpid(),'mode':m['mode'],'device':os.environ.get('CUDA_VISIBLE_DEVICES')}))
 target=Path(m['receipt']);temp=target.with_suffix('.tmp');temp.write_text(json.dumps(response));temp.replace(target)
''')
    env = dict(os.environ, PYTHONPATH=str(package.parent), CUDA_VISIBLE_DEVICES='0')
    def request(pool, name, mode='fit', extra=None, environment=None):
        output = tmp_path / name; output.mkdir()
        pool.fit(sys.executable, mode, {'output': str(output), **(extra or {})}, output,
                 environment or env, 5)
        return read_json(output / 'fixture.json')
    return env, request


def test_same_runtime_reuses_process_and_exclusive_operation_releases(worker, tmp_path):
    _, request = worker
    with gaussian_workers('job', tmp_path / 'workers') as pool:
        first = request(pool, 'first'); process = pool.process
        second = request(pool, 'second', 'fit_generated')
        assert first['pid'] == second['pid'] and ACTIVE.get() is pool
        pool.before_operation('evaluate_scene_policy')
        assert process.poll() == 0 and pool.process is None
        third = request(pool, 'third')
        assert third['pid'] != first['pid']
    assert ACTIVE.get() is None and pool.process is None


def test_runtime_change_and_failure_do_not_retain_the_previous_worker(worker, tmp_path):
    env, request = worker
    with gaussian_workers('job', tmp_path / 'workers') as pool:
        first = request(pool, 'first')
        second = request(pool, 'second', environment=dict(env, CUDA_VISIBLE_DEVICES='1'))
        assert first['pid'] != second['pid'] and second['device'] == '1'
        with pytest.raises(WorkflowError, match='fixture failure'):
            request(pool, 'failed', extra={'fail': True})
        assert pool.process is None
        request(pool, 'next')
    events = read_json(tmp_path / 'workers/workers.json')['events']
    assert all(e['returncode'] == 0 for e in events if e['event'] == 'stopped')


def test_job_exception_and_request_default_have_bounded_lifetimes(worker, tmp_path):
    _, request = worker
    with pytest.raises(RuntimeError):
        with gaussian_workers('job', tmp_path / 'workers') as pool:
            request(pool, 'first'); process = pool.process
            raise RuntimeError('caller interrupted')
    assert process.poll() == 0 and ACTIVE.get() is None
    with gaussian_workers('request', tmp_path / 'unused') as pool: assert pool is None
    assert not (tmp_path / 'unused').exists()


def test_gaussian_lifetime_is_explicit_and_cpu_only_job_starts_no_worker(tmp_path, scene):
    from workflow.test_job import job
    from workflow.job import job_document, run_job
    doc = job(scene); doc['execution'] = {'gaussian_worker_lifetime': 'job'}
    path = tmp_path / 'job.json'; write_json(path, doc)
    batch = run_job(path, tmp_path / 'run')
    assert batch['status'] == 'COMPLETED' and batch['gaussian_worker_lifetime'] == 'job'
    assert not list((tmp_path / 'run').rglob('workers.json'))
    doc['execution']['gaussian_worker_lifetime'] = 'forever'; write_json(path, doc)
    with pytest.raises(WorkflowError, match='request or job'): job_document(path)


def test_physical_parameter_renderer_uses_saved_values_without_inverse_activation(monkeypatch):
    import numpy as np
    from types import SimpleNamespace
    from workflow.gaussian_worker import rasterize_activated, rasterize_with_background
    scales=np.array([[.01,.02,.03]],dtype=np.float32)
    opacity=np.array([1.],dtype=np.float32)
    calls=[]
    def rasterize(*args,**kwargs):
        calls.append(args)
        return np.zeros((1,256,256,4),np.float32),np.zeros((1,256,256,1),np.float32),{}
    monkeypatch.setitem(sys.modules,'gsplat',SimpleNamespace(rasterization=rasterize))
    direct=[object(),object(),scales,opacity,object()]
    rasterize_activated(direct,[object(),object()],None)
    assert calls[-1][2]is scales and calls[-1][3]is opacity
    latent=[direct[0],direct[1],SimpleNamespace(exp=lambda:scales),
            SimpleNamespace(sigmoid=lambda:opacity),direct[4]]
    rasterize_with_background(latent,[object(),object()],None)
    assert calls[-1][2]is scales and calls[-1][3]is opacity
