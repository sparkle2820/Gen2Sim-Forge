"""Opt-in Job-scoped Gaussian process; each fit retains its independent numerical recipe."""
from contextlib import contextmanager
from contextvars import ContextVar
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from .engine import WorkflowError, read_json, write_json

ACTIVE = ContextVar('gen2sim_gaussian_worker', default=None)
SAFE_OPERATIONS = {'fit_gaussian', 'fit_generated_gaussian', 'import_job_observations',
                   'import_video', 'import_generated_observations', 'import_job_gaussian'}


class GaussianWorker:
    def __init__(self, root):
        self.root = Path(root); self.root.mkdir(parents=True, exist_ok=True)
        self.process = self.log = self.key = None
        self.events = []

    def record(self, event):
        self.events.append(event); write_json(self.root / 'workers.json', {'events': self.events})

    def release(self):
        if self.process is None: return
        process = self.process
        try:
            if process.stdin: process.stdin.close()
            try: process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                if os.name == 'posix': os.killpg(process.pid, signal.SIGTERM)
                else: process.terminate()
                try: process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    if os.name == 'posix': os.killpg(process.pid, signal.SIGKILL)
                    else: process.kill()
                    process.wait(timeout=5)
        finally:
            self.record({'event': 'stopped', 'pid': process.pid, 'returncode': process.returncode})
            if self.log: self.log.close()
            self.process = self.log = self.key = None

    def before_operation(self, operation):
        if operation not in SAFE_OPERATIONS: self.release()

    def fit(self, python, mode, request, output, env, timeout):
        key = (python, tuple(sorted(env.items())))
        if self.process is not None and (self.key != key or self.process.poll() is not None): self.release()
        if self.process is None:
            index = sum(e['event'] == 'started' for e in self.events)
            self.log = (self.root / f'worker-{index}.log').open('w')
            self.process = subprocess.Popen([python, '-B', '-m', 'workflow.gaussian_worker', 'serve'],
                stdin=subprocess.PIPE, stdout=self.log, stderr=subprocess.STDOUT,
                text=True, env=env, start_new_session=True)
            self.key = key
            self.record({'event': 'started', 'pid': self.process.pid,
                         'cuda_visible_devices': env.get('CUDA_VISIBLE_DEVICES'), 'python': python})
        request_path = output / 'request.json'; write_json(request_path, request)
        receipt = output / 'worker-receipt.json'; started = time.monotonic()
        try:
            self.process.stdin.write(json.dumps({'mode': mode, 'request': str(request_path),
                'receipt': str(receipt)}) + '\n'); self.process.stdin.flush()
            while not receipt.exists():
                if self.process.poll() is not None: raise WorkflowError('Resident Gaussian worker exited; see ' + str(self.root))
                if time.monotonic() - started > timeout: raise WorkflowError('Resident Gaussian request deadline exceeded')
                time.sleep(.01)
            response = read_json(receipt)
            if response['status'] != 'PASS': raise WorkflowError('Gaussian worker failed: ' + response.get('error', 'unknown'))
            self.record({'event': 'request_completed', 'pid': self.process.pid, 'mode': mode,
                         'output': str(output), 'wall_s': time.monotonic() - started,
                         'memory_after': response.get('memory_after')})
            (output / 'worker.stdout').write_text('Job-scoped worker log: ' + str(self.log.name) + '\n')
            (output / 'worker.stderr').write_text('')
        except BaseException:
            self.release(); raise


@contextmanager
def gaussian_workers(lifetime, root):
    pool = GaussianWorker(root) if lifetime == 'job' else None
    token = ACTIVE.set(pool)
    try: yield pool
    finally:
        try:
            if pool is not None: pool.release()
        finally: ACTIVE.reset(token)
