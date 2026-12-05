"""Bounded CPU preparation over independent, existing single-item Jobs."""
from __future__ import annotations

import argparse
import collections
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from uuid import uuid4

from .artifact_handoff import available_exports
from .engine import WorkflowError, read_json, write_json
from .job import job_document, job_lock, run_job


CPU_OPERATIONS = frozenset({
    'import_scene', 'package_scene', 'import_bundle', 'import_mesh', 'import_textured_mesh',
    'simplify_textured_collision', 'decompose_mesh', 'decompose_textured_mesh',
    'render_mesh_observations', 'render_textured_observations', 'materialize_controlled_video',
    'bind_mesh', 'bind_textured_mesh', 'check_mujoco', 'configure_scene_physics',
    'import_job_observations', 'import_job_scene',
})
CPU_SOURCES = frozenset({'manifest', 'solid_glb', 'textured_glb', 'libero_task'})


def _cpu_only(document: dict) -> None:
    for name in ('max_create_requests', 'max_plan_requests'):
        if document.get('producer_budget', {}).get(name, 0) != 0:
            raise WorkflowError('CPU preparation requires zero create/plan budgets')
    unsupported = {node['op'] for node in document['workflow']['nodes']} - CPU_OPERATIONS
    if unsupported:
        raise WorkflowError('CPU preparation operation is not admitted: ' + ', '.join(sorted(unsupported)))
    for item in document['items']:
        if any(source['kind'] not in CPU_SOURCES for source in item['inputs'].values()):
            raise WorkflowError('CPU preparation inputs must be local manifests, GLBs or LIBERO tasks')


def cpu_document(path: str | Path) -> dict:
    """Validate the existing Job, then admit only known local CPU preparation."""
    document = job_document(Path(path).resolve())
    _cpu_only(document)
    return document


def _environment() -> dict[str, str]:
    root = str(Path(__file__).resolve().parents[1])
    return dict(os.environ, CUDA_VISIBLE_DEVICES='-1', GEN2SIM_CODE_ROOT=root,
                PYTHONPATH=root + os.pathsep + os.environ.get('PYTHONPATH', ''),
                PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                MKL_NUM_THREADS='1', LP_NUM_THREADS='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')


def _release_lock(workspace: Path, pid: int) -> None:
    lock = workspace / 'job.lock'
    if lock.exists():
        try:
            owner = read_json(lock).get('pid')
        except (OSError, ValueError):
            return
        if owner == pid:
            lock.unlink()


def _terminate(process: subprocess.Popen, workspace: Path) -> None:
    """Terminate this worker's session, including active helper subprocesses."""
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=3)
    _release_lock(workspace, process.pid)


def _child(job: Path, item_id: str, workspace: Path, receipt: Path) -> int:
    try:
        _cpu_only(read_json(job))
        summary = run_job(job, workspace, execute_producers=False, item_ids=[item_id])
        item = summary['items'][0]
        result = {'status': item['status'], 'job_status': summary['status'],
                  'job_result': str(workspace / 'latest.json'), 'item_result': str(workspace / item['result']),
                  'executed': item['executed'], 'cached': item['cached'],
                  'new_api_calls': summary['new_api_calls'], 'exports': available_exports(workspace, summary),
                  'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES')}
        write_json(receipt, result)
        return 0 if item['status'] == 'COMPLETED' else 1
    except Exception as exc:
        write_json(receipt, {'status': 'FAILED', 'error_type': type(exc).__name__, 'error': str(exc),
                             'exports': {}, 'new_api_calls': 0})
        return 1


def run_cpu_batch(path: str | Path, workspace: str | Path, *, max_workers: int = 1,
                  item_timeout_s: float = 7200.) -> dict:
    """Run a zero-create CPU preparation batch, preserving per-item outcomes.

    Each item executes the original Job with a selection, so relative inputs and
    resources retain their original base. Fresh receipts wrap the engine's existing
    persistent per-item workspace and immutable named exports.
    """
    started = time.monotonic()
    if os.name != 'posix':
        raise WorkflowError('CPU preparation currently requires POSIX process groups')
    if type(max_workers) is not int or max_workers < 1:
        raise WorkflowError('max_workers must be a positive integer')
    if (type(item_timeout_s) not in (int, float) or not 0 < item_timeout_s <= 86400):
        raise WorkflowError('item_timeout_s must be in (0,86400]')
    path, workspace = Path(path).resolve(), Path(workspace).resolve()
    document = cpu_document(path)
    with job_lock(workspace):
        run_id = uuid4().hex
        batch = workspace / 'batches' / run_id
        batch.mkdir(parents=True)
        write_json(batch / 'job.json', document)
        rows = {item['id']: {'id': item['id'], 'status': 'PENDING'} for item in document['items']}
        state = {'schema': 'gen2sim_cpu_batch_result_v1', 'run_id': run_id, 'status': 'RUNNING',
                 'job': str(path), 'max_workers': max_workers, 'peak_workers': 0, 'items': list(rows.values()),
                 'exports': {}, 'events': [], 'new_api_calls': 0}
        pending = collections.deque(rows)
        active: dict[str, dict] = {}

        def save() -> None:
            state['wall_s'] = time.monotonic() - started
            state['items'] = list(rows.values())
            state['exports'] = {name: state['exports'][name] for name in rows if name in state['exports']}
            state['counts'] = dict(collections.Counter(row['status'] for row in rows.values()))
            write_json(batch / 'result.json', state)
            write_json(workspace / 'latest.json', state)

        def close(name: str, error: str | None = None) -> None:
            worker = active.pop(name)
            process = worker['process']
            if error is not None or process.returncode not in (0, 1):
                _terminate(process, worker['workspace'])
                value = {'status': 'FAILED', 'error': error or 'CPU worker exited without a valid status',
                         'exports': {}, 'new_api_calls': 0}
            elif worker['receipt'].is_file():
                try:
                    value = read_json(worker['receipt'])
                    if value.get('job_result'):
                        summary = read_json(Path(value['job_result']))
                        actual = read_json(worker['workspace'] / 'batches' / summary['run_id'] / 'job.json')
                        expected = dict(document, items=[item for item in document['items'] if item['id'] == name])
                        if actual != expected:
                            raise WorkflowError('Child Job configuration differs from the frozen CPU batch')
                except (OSError, KeyError, TypeError, ValueError, WorkflowError) as exc:
                    value = {'status': 'FAILED', 'error_type': type(exc).__name__, 'error': str(exc),
                             'exports': {}, 'new_api_calls': 0}
            else:
                value = {'status': 'FAILED', 'error': 'CPU worker terminal receipt is absent',
                         'exports': {}, 'new_api_calls': 0}
            worker['out'].close(); worker['err'].close()
            rows[name] = dict(value, id=name, pid=process.pid, returncode=process.returncode,
                              workspace=str(worker['workspace']),
                              elapsed_s=time.monotonic() - worker['started'],
                              receipt=str(worker['receipt'].relative_to(workspace)))
            state['exports'].update(value.get('exports', {}))
            state['new_api_calls'] += value.get('new_api_calls', 0)
            state['events'].append({'event': 'finished', 'item': name, 'pid': process.pid,
                                    'at_s': time.monotonic() - started, 'status': value['status']})

        save()
        try:
            while pending or active:
                while pending and len(active) < max_workers:
                    name = pending.popleft()
                    folder = batch / name; folder.mkdir()
                    work = workspace / 'items' / name / 'job'
                    receipt = folder / 'receipt.json'
                    out, err = (folder / 'worker.stdout').open('w'), (folder / 'worker.stderr').open('w')
                    try:
                        process = subprocess.Popen([sys.executable, '-B', '-m', 'workflow.cpu_batch',
                            '--child', str(path), '--item', name, '--workspace', str(work), '--receipt', str(receipt)],
                            env=_environment(), stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                            start_new_session=True)
                    except OSError as exc:
                        out.close(); err.close()
                        rows[name] = {'id': name, 'status': 'FAILED', 'error_type': type(exc).__name__, 'error': str(exc)}
                        save(); continue
                    active[name] = {'process': process, 'workspace': work, 'receipt': receipt,
                                    'started': time.monotonic(), 'out': out, 'err': err}
                    rows[name] = {'id': name, 'status': 'RUNNING', 'pid': process.pid}
                    state['peak_workers'] = max(state['peak_workers'], len(active))
                    state['events'].append({'event': 'started', 'item': name, 'pid': process.pid,
                                            'at_s': time.monotonic() - started})
                    save()
                for name, worker in list(active.items()):
                    process = worker['process']
                    if process.poll() is not None:
                        close(name); save()
                    elif time.monotonic() - worker['started'] >= item_timeout_s:
                        close(name, 'CPU preparation item deadline exceeded'); save()
                if active:
                    time.sleep(.025)
        except BaseException:
            for name in list(active):
                close(name, 'CPU preparation controller interrupted')
            state['status'] = 'INTERRUPTED'; save()
            raise
        statuses = [row['status'] for row in rows.values()]
        state['status'] = ('COMPLETED' if all(status == 'COMPLETED' for status in statuses) else
                           ('PARTIAL' if any(status in ('COMPLETED', 'PARTIAL') for status in statuses) else 'FAILED'))
        save()
        return state


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', nargs='?', type=Path)
    parser.add_argument('--workspace', required=True, type=Path)
    parser.add_argument('--max-workers', type=int, default=1)
    parser.add_argument('--item-timeout-s', type=float, default=7200.)
    parser.add_argument('--child', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--item', help=argparse.SUPPRESS)
    parser.add_argument('--receipt', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        return _child(args.child.resolve(), args.item, args.workspace.resolve(), args.receipt.resolve())
    if args.job is None:
        parser.error('A Job path is required')
    previous = signal.getsignal(signal.SIGTERM)
    def interrupted(signum, frame):
        raise KeyboardInterrupt('CPU preparation controller received SIGTERM')
    signal.signal(signal.SIGTERM, interrupted)
    try:
        result = run_cpu_batch(args.job, args.workspace, max_workers=args.max_workers,
                               item_timeout_s=args.item_timeout_s)
    finally:
        signal.signal(signal.SIGTERM, previous)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result['status'] == 'COMPLETED' else 1


if __name__ == '__main__':
    raise SystemExit(main())
