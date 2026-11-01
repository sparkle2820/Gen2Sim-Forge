"""Job-scoped, single-resident frozen policy worker; no network service."""
from contextlib import contextmanager
from contextvars import ContextVar
import json
from pathlib import Path
import subprocess
import time

from .engine import WorkflowError,read_json,write_json

ACTIVE=ContextVar('gen2sim_policy_worker',default=None)
SAFE_OPERATIONS={'import_bundle','evaluate_scene_policy','export_policy_supervision','check_mujoco'}


class PolicyWorker:
    def __init__(self,root):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True)
        self.process=None;self.profile=None;self.log=None;self.events=[]

    def record(self,event):
        self.events.append(event);write_json(self.root/'workers.json',{'events':self.events})

    def release(self):
        if self.process is None:return
        process=self.process
        try:
            if process.stdin:process.stdin.close()
            try:process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:process.wait(timeout=10)
                except subprocess.TimeoutExpired:process.kill();process.wait(timeout=5)
        finally:
            self.record({'event':'stopped','pid':process.pid,'returncode':process.returncode})
            if self.log:self.log.close()
            self.process=None;self.profile=None;self.log=None

    def before_operation(self,name):
        if name not in SAFE_OPERATIONS:self.release()

    def evaluate(self,request,context,env):
        profile=request['runtime']
        if self.process is not None and (self.profile!=profile or self.process.poll()is not None):self.release()
        if self.process is None:
            number=sum(e['event']=='started'for e in self.events)
            self.log=(self.root/f'worker-{number}.log').open('w')
            self.process=subprocess.Popen([profile['python'],'-m','workflow.resident_policy_worker'],
                stdin=subprocess.PIPE,stdout=self.log,stderr=subprocess.STDOUT,text=True,env=env)
            self.profile=dict(profile)
            self.record({'event':'started','pid':self.process.pid,'device_index':profile['device_index'],
                'base_ref':profile['base_ref'],'log':str(self.root/f'worker-{number}.log')})
        path=context.output/'request.json';write_json(path,request)
        receipt=context.output/'worker-receipt.json'
        started=time.monotonic()
        try:
            self.process.stdin.write(json.dumps({'request':str(path),'receipt':str(receipt)})+'\n');self.process.stdin.flush()
            while not receipt.exists():
                if self.process.poll()is not None:raise WorkflowError('Resident policy worker exited; see '+str(self.root))
                if time.monotonic()-started>7200:raise WorkflowError('Resident policy request deadline exceeded')
                time.sleep(.1)
            result=read_json(receipt)
            if result['status']!='PASS':raise WorkflowError('Resident request failed: '+result.get('error','unknown'))
            self.record({'event':'request_completed','pid':self.process.pid,'output':str(context.output),
                'wall_s':time.monotonic()-started,'model_loads':result['model_loads']})
            (context.output/'worker.log').write_text('Job-scoped worker log: '+str(self.root)+'\n')
            if result['evaluation_status']!='COMPLETED':self.release()
        except BaseException:
            self.release()
            raise


@contextmanager
def policy_workers(lifetime,root):
    pool=PolicyWorker(root)if lifetime=='job'else None
    token=ACTIVE.set(pool)
    try:yield pool
    finally:
        try:
            if pool is not None:pool.release()
        finally:ACTIVE.reset(token)
