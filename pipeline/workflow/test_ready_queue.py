"""Bounded scheduling, failure/dependency semantics and real idempotent worker launch."""
import json
import os
from pathlib import Path
import sys
import threading
import time

import pytest

from workflow.engine import WorkflowError,read_json,write_json
from workflow.ready_queue import document,run_queue


def slots(tmp_path):
    return [{'id':f'gpu{i}','transport':'local','python':sys.executable,'pipeline_root':str(tmp_path/'code'),
        'workspace_root':str(tmp_path/'workers'),'device_index':i,'capabilities':['native']}for i in range(2)]


def task(name,deps=(),memory=100,requires=('native',)):
    return {'id':name,'depends_on':list(deps),'requires':list(requires),'memory_mib':memory,
        'variants':{f'gpu{i}':'/jobs/'+name+'.json'for i in range(2)}}


class Backend:
    def __init__(self,delays=None,fail=(),uncertain=()):
        self.delays=delays or {};self.fail=set(fail);self.uncertain=set(uncertain)
        self.jobs={};self.started=[];self.lock=threading.Lock()
    def __call__(self,slot,op,request=None):
        if op=='probe':return {'status':'READY','uuid':slot['id'],'name':'fixture','free_mib':22000,'total_mib':24576}
        key=request['work'];name=request['task_id']
        with self.lock:
            if op=='launch'and key not in self.jobs:
                self.jobs[key]=time.monotonic();self.started.append((slot['id'],name))
                if name in self.uncertain:
                    self.uncertain.remove(name);raise ConnectionError('Lost acknowledgement after registration')
            if key not in self.jobs:return {'status':'NOT_FOUND'}
            if time.monotonic()-self.jobs[key]<self.delays.get(name,.01):return {'status':'RUNNING'}
            return {'status':'FAILED'if name in self.fail else'COMPLETED','task_success':False,'wall_s':.01}


def config(tmp_path,tasks):
    p=tmp_path/'queue.json';write_json(p,{'schema':'gen2sim_ready_queue_v1','slots':slots(tmp_path),
        'tasks':tasks,'poll_s':.01,'resource_wait_s':.01});return p


def test_idle_slot_claims_ready_work_and_false_task_outcome_releases_dependency(tmp_path):
    p=config(tmp_path,[task('slow'),task('fast'),task('after_fast',['fast']),task('after_false',['slow'])])
    backend=Backend({'slow':.12,'fast':.01})
    result=run_queue(p,tmp_path/'state',call=backend)
    assert result['status']=='COMPLETED' and all(v['task_success']is False for v in result['tasks'].values())
    assert ('gpu1','after_fast')in backend.started
    events=result['events'];d=next(i for i,e in enumerate(events)if e['event']=='dispatched'and e.get('task')=='after_fast')
    end=next(i for i,e in enumerate(events)if e['event']=='finished'and e.get('task')=='slow');assert d<end
    busy=set()
    for e in events:
        if e['event']=='dispatched':assert e['slot']not in busy;busy.add(e['slot'])
        elif e['event']=='finished':busy.remove(e['slot'])
    assert not busy


def test_failed_input_blocks_only_its_dependency_and_impossible_memory_is_preserved(tmp_path):
    p=config(tmp_path,[task('bad'),task('dependent',['bad']),task('independent'),task('large',memory=65536),task('wrong',requires=['missing'])])
    backend=Backend(fail=['bad']);result=run_queue(p,tmp_path/'state',call=backend)
    assert result['tasks']['bad']['status']=='FAILED'
    assert result['tasks']['dependent']['status']=='BLOCKED'
    assert result['tasks']['independent']['status']=='COMPLETED'
    assert result['tasks']['large']['status']==result['tasks']['wrong']['status']=='UNSCHEDULABLE'
    assert {n for _,n in backend.started}=={'bad','independent'}


def test_unknown_acknowledgement_resumes_same_identity_and_completed_work_is_not_repeated(tmp_path):
    p=config(tmp_path,[task('first'),task('after',['first'])]);backend=Backend(uncertain=['first'])
    one=run_queue(p,tmp_path/'state',call=backend)
    assert one['tasks']['first']['status']=='UNKNOWN'
    time.sleep(.02)
    two=run_queue(p,tmp_path/'state',call=backend)
    assert two['status']=='COMPLETED' and two['run_id']==one['run_id']
    assert 'reason'not in two['tasks']['first']and'error_type'not in two['tasks']['first']
    starts=list(backend.started);three=run_queue(p,tmp_path/'state',call=backend)
    assert three['status']=='COMPLETED'and backend.started==starts
    assert sum(n=='first'for _,n in backend.started)==1


def test_queue_rejects_cycles_duplicate_devices_and_changed_workspace_config(tmp_path):
    p=config(tmp_path,[task('first',['second']),task('second',['first'])])
    with pytest.raises(WorkflowError,match='cycle'):document(p)
    p=config(tmp_path,[task('first')]);d=read_json(p);d['slots'][1]['device_index']=0;write_json(p,d)
    with pytest.raises(WorkflowError,match='Duplicate'):document(p)
    p=config(tmp_path,[task('first')]);run_queue(p,tmp_path/'state',call=Backend())
    d=read_json(p);d['tasks'][0]['memory_mib']=200;write_json(p,d)
    with pytest.raises(WorkflowError,match='configuration differs'):run_queue(p,tmp_path/'state',call=Backend())


def test_temporary_memory_block_resumes_without_executing_or_repeating_work(tmp_path):
    p=config(tmp_path,[task('first')]);backend=Backend()
    def busy(slot,op,request=None):
        value=backend(slot,op,request)
        if op=='probe':value['free_mib']=0
        return value
    one=run_queue(p,tmp_path/'state',call=busy)
    assert one['tasks']['first']['status']=='BLOCKED_RESOURCE'and not backend.started
    two=run_queue(p,tmp_path/'state',call=backend)
    assert two['status']=='COMPLETED'and len(backend.started)==1


def test_memory_calibration_only_amends_unlaunched_work_and_records_reason(tmp_path):
    from workflow.ready_queue import amend_memory
    p=config(tmp_path,[task('first',memory=23000)]);backend=Backend()
    one=run_queue(p,tmp_path/'state',call=backend)
    assert one['tasks']['first']['status']=='BLOCKED_RESOURCE'
    amend_memory(p,tmp_path/'state',['first'],21000,'Measured runtime peak')
    two=run_queue(p,tmp_path/'state',call=backend);assert two['status']=='COMPLETED'
    assert any(e['event']=='memory_request_amended'for e in two['events'])
    with pytest.raises(WorkflowError,match='unlaunched'):
        amend_memory(p,tmp_path/'state',['first'],20000,'New estimate')


def test_real_worker_launch_is_idempotent_and_preserves_false_benchmark_success(tmp_path):
    from workflow import queue_worker
    package=tmp_path/'code/workflow';package.mkdir(parents=True);(package/'__init__.py').write_text('')
    for name in ['engine.py','queue_worker.py','artifact_handoff.py']:(package/name).write_bytes((Path(__file__).parent/name).read_bytes())
    (package/'job.py').write_text('''from pathlib import Path
from .engine import write_json
def run_job(path,workspace,*,execute_producers):
 assert execute_producers is False
 workspace.mkdir(parents=True)
 with(workspace.parent/'executions.txt').open('a')as f:f.write('once\\n')
 write_json(workspace/'result.json',{'item_id':'one','task_success':False,'evaluation_status':'COMPLETED'})
 result={'status':'COMPLETED','items':[{'result':'result.json'}],'completed':1,'failed':0,'new_api_calls':0}
 write_json(workspace/'latest.json',result)
 return result
''')
    bin_dir=tmp_path/'bin';bin_dir.mkdir();nvidia=bin_dir/'nvidia-smi'
    nvidia.write_text('#!/usr/bin/env python3\nprint("GPU-fixture, fixture, 22000, 24576")\n');nvidia.chmod(0o755)
    slot=slots(tmp_path)[0];slot['env']={'PATH':str(bin_dir)+os.pathsep+os.environ['PATH']}
    job=tmp_path/'job.json';write_json(job,{'resources':{},'producer_budget':{'max_create_requests':0,'max_plan_requests':0}})
    request={'slot':slot,'task_id':'one','memory_mib':100,'job':str(job),'work':str(tmp_path/'work')}
    first=queue_worker.launch(request);queue_worker.launch(request)
    deadline=time.monotonic()+5
    while not(Path(request['work'])/'receipt.json').exists():
        assert time.monotonic()<deadline;time.sleep(.02)
    result=queue_worker.launch(request)
    assert result['status']=='COMPLETED'and result['task_success']is False
    assert(Path(request['work'])/'executions.txt').read_text()=='once\n'
    try:os.waitpid(first['pid'],0)
    except ChildProcessError:pass


def test_worker_rejects_runtime_gpu_affinity_before_loading_model(tmp_path):
    from workflow.queue_worker import run
    slot=slots(tmp_path)[0];profile=tmp_path/'runtime.json'
    write_json(profile,{'schema':'gen2sim_oft_runtime_v1','device_index':1,'python':sys.executable,'pipeline_root':slot['pipeline_root']})
    job=tmp_path/'job.json';write_json(job,{'resources':{'runtime':str(profile)}})
    work=tmp_path/'worker';work.mkdir()
    run({'slot':slot,'task_id':'one','memory_mib':100,'job':str(job),'work':str(work)})
    result=read_json(work/'receipt.json');assert result['status']=='FAILED'and'affinity'in result['error']


def test_same_host_ssh_control_calls_are_serial_but_distinct_gpu_jobs_keep_their_slots(tmp_path,monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace
    from workflow.ready_queue import rpc
    state={'active':0,'peak':0};guard=threading.Lock()
    def execute(*args,**kwargs):
        with guard:state['active']+=1;state['peak']=max(state['peak'],state['active'])
        time.sleep(.02)
        with guard:state['active']-=1
        return SimpleNamespace(returncode=0,stdout='{"status":"READY"}',stderr='')
    monkeypatch.setattr('workflow.ready_queue.subprocess.run',execute)
    devices=[dict(s,transport='ssh',ssh_host='fixture')for s in slots(tmp_path)]
    with ThreadPoolExecutor(max_workers=2)as executor:
        results=list(executor.map(lambda s:rpc(s,'probe'),devices))
    assert state['peak']==1 and all(r['status']=='READY'for r in results)


def cpu_slot(tmp_path, name):
    slot=slots(tmp_path)[0]
    slot.update(id=name, resource='cpu', capabilities=['cpu'])
    slot.pop('device_index')
    return slot


def test_cpu_slots_require_no_nvidia_and_legacy_gpu_stays_valid(tmp_path, monkeypatch):
    from workflow.queue_worker import probe
    cpus=[cpu_slot(tmp_path,'cpu1'),cpu_slot(tmp_path,'cpu2')]
    p=config(tmp_path,[task('first')]);doc=read_json(p);doc['slots']+=cpus;write_json(p,doc)
    assert document(p)['slots'][0]['device_index']==0
    monkeypatch.setattr('workflow.queue_worker.subprocess.run',lambda *a,**k: pytest.fail('CPU probe called nvidia-smi'))
    assert all(probe(s)['status']=='READY' for s in cpus)


def test_cpu_worker_hides_gpu_and_runs_without_nvidia(tmp_path):
    from workflow import queue_worker
    package=tmp_path/'code/workflow';package.mkdir(parents=True);(package/'__init__.py').write_text('')
    for name in ['engine.py','queue_worker.py','artifact_handoff.py']:(package/name).write_bytes((Path(__file__).parent/name).read_bytes())
    (package/'job.py').write_text('''import os
from .engine import write_json
def run_job(path,workspace,*,execute_producers):
 assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
 workspace.mkdir(parents=True)
 write_json(workspace/'result.json',{'item_id':'one','task_success':False})
 result={'status':'COMPLETED','items':[{'result':'result.json'}],'completed':1,'failed':0,'new_api_calls':0}
 write_json(workspace/'latest.json',result)
 return result
''')
    slot=cpu_slot(tmp_path,'cpu1');slot['env']={'PATH':'/nonexistent','CUDA_VISIBLE_DEVICES':'0'}
    job=tmp_path/'job.json';write_json(job,{'resources':{}})
    request={'slot':slot,'task_id':'one','memory_mib':0,'job':str(job),'work':str(tmp_path/'work')}
    first=queue_worker.launch(request);deadline=time.monotonic()+5
    while not(Path(request['work'])/'receipt.json').exists():
        assert time.monotonic()<deadline;time.sleep(.02)
    assert queue_worker.status(request)['status']=='COMPLETED'
    try:os.waitpid(first['pid'],0)
    except ChildProcessError:pass


def test_cpu_gpu_typed_handoff_parallelism_and_failure_isolation(tmp_path):
    from workflow.queue_worker import probe
    cpu1,cpu2=cpu_slot(tmp_path,'cpu1'),cpu_slot(tmp_path,'cpu2')
    gpu=slots(tmp_path)[0];gpu['capabilities']=['fit']
    def entry(name,slot,requires,dependencies=None):
        result={'id':name,'depends_on':[],'requires':[requires],'memory_mib':0 if requires=='cpu' else 100,
                'variants':{slot:'/jobs/'+name+'.json'}}
        if dependencies:result['artifact_dependencies']=dependencies
        return result
    selector={'task':'prepare','item':'one','output':'observations','kind':'CalibratedObservations'}
    tasks=[entry('prepare','cpu1','cpu'),entry('other','cpu2','cpu'),entry('bad','cpu2','cpu'),
           entry('fit','gpu0','fit',{'observations':selector}),
           entry('blocked','gpu0','fit',{'observations':dict(selector,task='bad')})]
    p=config(tmp_path,tasks);doc=read_json(p);doc['slots']=[cpu1,cpu2,gpu];write_json(p,doc)
    backend=Backend({'prepare':.02,'other':.15},fail=['bad'])
    reference={'kind':'CalibratedObservations','path':'/fixture/observations.json'}
    bindings=[]
    def call(slot,op,request=None):
        if op=='probe' and slot.get('resource')=='cpu':return probe(slot)
        result=backend(slot,op,request)
        if op!='probe' and request['task_id']=='prepare' and result['status']=='COMPLETED':
            result['exports']={'one':{'observations':reference}}
        if op=='launch' and request['task_id']=='fit':bindings.append(request.get('artifact_bindings'))
        return result
    result=run_queue(p,tmp_path/'state',call=call)
    assert result['tasks']['fit']['status']=='COMPLETED' and bindings==[{'observations':reference}]
    assert result['tasks']['bad']['status']=='FAILED' and result['tasks']['blocked']['status']=='BLOCKED'
    events=result['events']
    assert next(i for i,e in enumerate(events) if e['event']=='dispatched' and e.get('task')=='fit') < next(i for i,e in enumerate(events) if e['event']=='finished' and e.get('task')=='other')
    assert result['gpu_slot_hours']==pytest.approx(result['tasks']['fit']['slot_wall_s']/3600)
