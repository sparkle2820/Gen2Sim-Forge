"""Finite compatible Job scheduling over configured local/SSH CPU and GPU slots."""
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
import base64
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import threading
import time
from uuid import uuid4

from .engine import WorkflowError,read_json,write_json
from .job import job_lock,_identifier

TERMINAL={'COMPLETED','PARTIAL','FAILED','BLOCKED','BLOCKED_RESOURCE','UNSCHEDULABLE','UNKNOWN'}
HOST_TRANSPORT_LOCKS={}


def document(path):
    doc=read_json(Path(path))
    if doc.get('schema')!='gen2sim_ready_queue_v1' or not isinstance(doc.get('slots'),list)or not doc['slots']or not isinstance(doc.get('tasks'),list)or not doc['tasks']:
        raise WorkflowError('Ready queue requires nonempty slots and tasks')
    slots={};devices=set()
    for slot in doc['slots']:
        if not _identifier(slot.get('id'))or slot['id']in slots:raise WorkflowError('Distinct slot identifiers required')
        if slot.get('transport')not in ('local','ssh'):raise WorkflowError('Slot transport must be local or ssh')
        for key in ['python','pipeline_root','workspace_root']:
            if not isinstance(slot.get(key),str)or not Path(slot[key]).is_absolute():raise WorkflowError('Absolute slot paths required: '+key)
        resource=slot.get('resource','gpu')
        if resource not in ('cpu','gpu'):raise WorkflowError('Slot resource must be cpu or gpu')
        if resource=='gpu' and (type(slot.get('device_index'))is not int or slot['device_index']<0):raise WorkflowError('Physical GPU index required')
        if resource=='cpu' and 'device_index'in slot:raise WorkflowError('CPU slot must not specify a GPU index')
        if not isinstance(slot.get('capabilities'),list)or any(not isinstance(x,str)or not x for x in slot['capabilities']):raise WorkflowError('Slot capabilities required')
        if slot['transport']=='ssh'and(not isinstance(slot.get('ssh_host'),str)or not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.@-]*',slot['ssh_host'])):raise WorkflowError('Configured SSH host required')
        if not isinstance(slot.get('env',{}),dict)or any(not isinstance(k,str)or not isinstance(v,str)for k,v in slot.get('env',{}).items()):raise WorkflowError('Public runtime environment strings required')
        if resource=='gpu':
            device=(slot['transport'],slot.get('ssh_host','local'),slot['device_index'])
            if device in devices:raise WorkflowError('Duplicate configured GPU slot')
            devices.add(device)
        slots[slot['id']]=slot
    tasks={}
    for task in doc['tasks']:
        if not _identifier(task.get('id'))or task['id']in tasks:raise WorkflowError('Distinct task identifiers required')
        if not isinstance(task.get('depends_on'),list)or any(not _identifier(v)for v in task['depends_on']):raise WorkflowError('Explicit dependency list required')
        if not isinstance(task.get('requires'),list)or any(not isinstance(v,str)or not v for v in task['requires']):raise WorkflowError('Explicit capability list required')
        if type(task.get('memory_mib'))is not int or task['memory_mib']<0:raise WorkflowError('Declared nonnegative GPU memory required')
        variants=task.get('variants')
        if not isinstance(variants,dict)or not variants or not set(variants).issubset(slots)or any(not isinstance(v,str)or not Path(v).is_absolute()for v in variants.values()):raise WorkflowError('Task variants map known slots to absolute Job paths')
        artifact_dependencies = task.get('artifact_dependencies', {})
        if not isinstance(artifact_dependencies, dict):
            raise WorkflowError('Artifact dependencies must map named bindings to export selectors')
        from .artifact_handoff import KINDS
        for name, source in artifact_dependencies.items():
            if (not _identifier(name) or not isinstance(source, dict)
                    or set(source) != {'task', 'item', 'output', 'kind'}
                    or any(not _identifier(source[k]) for k in ('task', 'item', 'output'))
                    or not isinstance(source['kind'], str)
                    or source['kind'] not in KINDS):
                raise WorkflowError('Artifact dependency needs task/item/output and a supported artifact kind')
        tasks[task['id']]=task
    from graphlib import TopologicalSorter,CycleError
    dependencies={k:set(t['depends_on']) | {s['task'] for s in t.get('artifact_dependencies', {}).values()}
                  for k,t in tasks.items()}
    if any(not parents.issubset(tasks)for parents in dependencies.values()):raise WorkflowError('Unknown queue dependency')
    try:list(TopologicalSorter(dependencies).static_order())
    except CycleError as exc:raise WorkflowError('Queue dependency cycle')from exc
    for name,default in [('poll_s',2.),('resource_wait_s',10.),('task_timeout_s',7200.)]:
        value=doc.get(name,default)
        if type(value)not in(int,float)or not 0<=value<=86400 or(name!='resource_wait_s'and value==0):raise WorkflowError('Invalid queue timing: '+name)
    return doc


def rpc(slot,operation,request=None):
    if slot['transport']=='local':
        from . import queue_worker
        return getattr(queue_worker,operation)(slot if operation=='probe'else request)
    payload=slot if operation=='probe'else request
    encoded=base64.b64encode(json.dumps(payload).encode()).decode()
    code=f"import sys,json,base64\nsys.path.insert(0,{slot['pipeline_root']!r})\nfrom workflow import queue_worker\nvalue=queue_worker.{operation}(json.loads(base64.b64decode({encoded!r})))\nprint(json.dumps(value))\n"
    cmd=['ssh','-o','BatchMode=yes','-o','ClearAllForwardings=yes','-o','RequestTTY=no',
        '-o','ConnectTimeout=12','-o','ServerAliveInterval=10','-o','ServerAliveCountMax=2',
        '-o','ControlMaster=auto','-o','ControlPersist=600','-o','ControlPath='+str(Path.home()/'.ssh/gen2sim-queue-%C'),
        slot['ssh_host'],shlex.quote(slot['python'])+' -']
    # One Cloudflare/SSH control channel per host; GPU workers remain independent.
    lock=HOST_TRANSPORT_LOCKS.setdefault(slot['ssh_host'],threading.Lock())
    with lock:result=subprocess.run(cmd,input=code,capture_output=True,text=True,timeout=30)
    if result.returncode:raise WorkflowError('SSH exit '+str(result.returncode)+': '+result.stderr[-1200:])
    return json.loads(result.stdout)


def execute_slot(slot,task,run_id,stop,call,poll_s,timeout_s):
    request={'slot':slot,'task_id':task['id'],'memory_mib':task['memory_mib'],
        'job':task['variants'][slot['id']],
        'work':str(Path(slot['workspace_root'])/run_id/task['id'])}
    if task.get('artifact_bindings'):
        request['artifact_bindings'] = task['artifact_bindings']
    started=time.monotonic()
    try:
        value=call(slot,'launch',request)
        while value['status']=='RUNNING':
            if stop.wait(poll_s):return {'status':'UNKNOWN','reason':'Controller interrupted; registered worker remains observable','work':request['work']}
            if time.monotonic()-started>timeout_s:return {'status':'UNKNOWN','reason':'Observation deadline; detached work is not retried','work':request['work']}
            value=call(slot,'status',request)
        if value['status']=='NOT_FOUND':return {'status':'UNKNOWN','reason':'Worker registration unavailable','work':request['work']}
        return dict(value,work=request['work'])
    except Exception as exc:
        # Launch is idempotent, but transport failure never authorizes reassignment.
        return {'status':'UNKNOWN','reason':str(exc),'error_type':type(exc).__name__,'work':request['work']}


def amend_memory(path,workspace,task_ids,memory_mib,reason):
    """Adjust only unlaunched resource requests; registered work remains immutable."""
    if type(memory_mib)is not int or memory_mib<0 or not reason or not task_ids:
        raise WorkflowError('Nonnegative memory, task IDs and calibration reason required')
    path=Path(path).resolve();workspace=Path(workspace).resolve()
    with job_lock(workspace):
        doc=document(path);state=read_json(workspace/'latest.json')
        if read_json(workspace/'queue.json')!=doc:raise WorkflowError('Queue configuration differs before resource amendment')
        tasks={t['id']:t for t in doc['tasks']}
        for name in task_ids:
            row=state['tasks'].get(name,{})
            if name not in tasks or row.get('status')not in('PENDING','BLOCKED_RESOURCE')or row.get('slot'):
                raise WorkflowError('Only unlaunched pending/resource-blocked requests can be amended')
        for name in task_ids:
            old=tasks[name]['memory_mib'];tasks[name]['memory_mib']=memory_mib
            state['events'].append({'event':'memory_request_amended','task':name,'before_mib':old,
                'after_mib':memory_mib,'reason':reason,'controller_run':state.get('controller_runs',0)})
        write_json(workspace/'queue.json',doc);write_json(path,doc);write_json(workspace/'latest.json',state)
        return {'status':'PASS','tasks':task_ids,'memory_mib':memory_mib,'reason':reason}


def artifact_state(task, state):
    bindings = {}
    for name, selector in task.get('artifact_dependencies', {}).items():
        parent = state['tasks'][selector['task']]
        if parent['status'] not in TERMINAL:
            return 'WAITING', {}, None
        if parent['status'] not in ('COMPLETED', 'PARTIAL'):
            return 'BLOCKED', {}, 'Artifact parent has no usable terminal receipt: ' + name
        reference = parent.get('exports', {}).get(selector['item'], {}).get(selector['output'])
        if reference is None or reference.get('kind') != selector['kind']:
            return 'BLOCKED', {}, 'Selected export is missing or has a different type: ' + name
        bindings[name] = reference
    return 'READY', bindings, None


def host_key(slot):
    return slot['transport'], slot.get('ssh_host', 'local')


def run_queue(path,workspace,*,call=rpc):
    doc=document(path);workspace=Path(workspace).resolve();started=time.monotonic()
    slots={s['id']:s for s in doc['slots']};tasks={t['id']:t for t in doc['tasks']}
    poll=doc.get('poll_s',2.);resource_wait=doc.get('resource_wait_s',10.);timeout=doc.get('task_timeout_s',7200.)
    with job_lock(workspace):
        config=workspace/'queue.json';latest=workspace/'latest.json'
        if config.exists()and read_json(config)!=doc:raise WorkflowError('Queue workspace configuration differs; use a new workspace')
        write_json(config,doc)
        if latest.exists():
            state=read_json(latest)
            if state.get('schema')!='gen2sim_ready_queue_result_v1':raise WorkflowError('Expected ready queue state in workspace')
            state['prior_controller_wall_s']=state.get('controller_wall_s',0.)
        else:state={'schema':'gen2sim_ready_queue_result_v1','run_id':uuid4().hex,'status':'RUNNING',
            'tasks':{k:{'status':'PENDING'}for k in tasks},'events':[],'prior_controller_wall_s':0.}
        # Resource blockers can be reconsidered; completed/failed tasks are immutable.
        for name,row in state['tasks'].items():
            if row['status']in ('BLOCKED','BLOCKED_RESOURCE'):row['status']='PENDING'
            if row['status']=='COMPLETED'and row.get('reason'):
                state['events'].append({'event':'transport_recovered','task':name,
                    'previous_reason':row['reason'],'controller_run':state.get('controller_runs',0)+1})
                for key in ['reason','error_type','traceback']:row.pop(key,None)
        state['status']='RUNNING';state['controller_runs']=state.get('controller_runs',0)+1
        health={};stop=threading.Event();active={};busy=set()
        def save():
            state['controller_wall_s']=state.get('prior_controller_wall_s',0.)+time.monotonic()-started
            state['counts']={k:sum(v['status']==k for v in state['tasks'].values())for k in ['PENDING','RUNNING',*sorted(TERMINAL)]}
            write_json(latest,state)
        def event(kind,**data):state['events'].append({'event':kind,'controller_run':state['controller_runs'],'at_s':time.monotonic()-started,**data});save()
        def compatible(task,slot):
            if slot['id']not in task['variants'] or not set(task['requires']).issubset(slot['capabilities']):return False
            if slot.get('resource','gpu')=='cpu' and task['memory_mib']!=0:return False
            for source in task.get('artifact_dependencies', {}).values():
                parent=state['tasks'][source['task']]
                if parent.get('slot') in slots and host_key(slots[parent['slot']]) != host_key(slot):
                    return False
            return True
        with ThreadPoolExecutor(max_workers=len(slots))as executor:
            probes={executor.submit(call,s,'probe'):name for name,s in slots.items()}
            for future,name in [(f,n)for f,n in probes.items()]:
                try:health[name]=future.result()
                except Exception as exc:health[name]={'status':'UNAVAILABLE','reason':str(exc)}
            uuids=[v['uuid']for name,v in health.items()if slots[name].get('resource','gpu')=='gpu' and v.get('status')=='READY']
            if len(uuids)!=len(set(uuids)):raise WorkflowError('Two configured slots resolve to the same physical GPU')
            state['slots']=health;save()
            # Restore observations under the same task identity, never a new launch ID.
            for name,row in state['tasks'].items():
                if row['status']in ('RUNNING','UNKNOWN')and row.get('slot')in slots:
                    sid=row['slot'];busy.add(sid);row['status']='RUNNING'
                    restored=dict(tasks[name])
                    if row.get('artifact_bindings'):restored['artifact_bindings']=row['artifact_bindings']
                    future=executor.submit(execute_slot,slots[sid],restored,state['run_id'],stop,call,poll,timeout)
                    active[future]=(sid,name,time.monotonic())
            resource_started=None
            try:
                while True:
                    for name,task in tasks.items():
                        row=state['tasks'][name]
                        if row['status']!='PENDING':continue
                        deps=[state['tasks'][d]['status']for d in task['depends_on']]
                        if any(s in TERMINAL and s!='COMPLETED'for s in deps):
                            row.update(status='BLOCKED',reason='Dependency execution did not complete');event('dependency_blocked',task=name);continue
                        dependency_status,_,reason=artifact_state(task,state)
                        if dependency_status=='BLOCKED':
                            row.update(status='BLOCKED',reason=reason);event('artifact_blocked',task=name);continue
                        if dependency_status=='WAITING':continue
                        candidates=[s for s in slots.values()if compatible(task,s)]
                        if not candidates:
                            row.update(status='UNSCHEDULABLE',reason='No declared compatible data/capability/host variant');event('unschedulable',task=name);continue
                        if all(health[s['id']].get('status')=='READY'and s.get('resource','gpu')=='gpu' and health[s['id']]['total_mib']<task['memory_mib']for s in candidates):
                            row.update(status='UNSCHEDULABLE',reason='Declared memory exceeds compatible GPU capacities');event('unschedulable',task=name)
                    submitted=False
                    for sid,slot in slots.items():
                        if sid in busy:continue
                        ready=[(n,t)for n,t in tasks.items()if state['tasks'][n]['status']=='PENDING'and
                            all(state['tasks'][d]['status']=='COMPLETED'for d in t['depends_on'])and
                            artifact_state(t,state)[0]=='READY'and compatible(t,slot)]
                        if not ready:continue
                        try:health[sid]=call(slot,'probe')
                        except Exception as exc:health[sid]={'status':'UNAVAILABLE','reason':str(exc)}
                        if health[sid].get('status')!='READY':continue
                        eligible=[(n,t)for n,t in ready if slot.get('resource','gpu')=='cpu' or t['memory_mib']<=health[sid]['free_mib']]
                        if not eligible:continue
                        name,task=eligible[0]
                        _,bindings,_=artifact_state(task,state)
                        task=dict(task)
                        if bindings:task['artifact_bindings']=bindings
                        state['tasks'][name].update(status='RUNNING',slot=sid,job=task['variants'][sid])
                        if bindings:state['tasks'][name]['artifact_bindings']=bindings
                        busy.add(sid);event('dispatched',task=name,slot=sid,gpu=health[sid].get('uuid'))
                        future=executor.submit(execute_slot,slot,task,state['run_id'],stop,call,poll,timeout)
                        active[future]=(sid,name,time.monotonic());submitted=True
                    if active:
                        done,_=wait(active,timeout=poll,return_when=FIRST_COMPLETED)
                        for future in done:
                            sid,name,begin=active.pop(future);receipt=future.result();row=state['tasks'][name]
                            observed=row.get('slot_wall_s',0)+time.monotonic()-begin
                            previous_reason=row.get('reason')
                            for key in ['reason','error_type','traceback']:row.pop(key,None)
                            row.update(receipt);row['slot_wall_s']=max(observed,receipt.get('wall_s',0))
                            if receipt['status']!='UNKNOWN':busy.remove(sid)
                            event('finished',task=name,slot=sid,status=receipt['status'],
                                reason=receipt.get('reason'),recovered_reason=previous_reason)
                        resource_started=None
                        continue
                    pending=[n for n,v in state['tasks'].items()if v['status']=='PENDING']
                    if not pending:break
                    if resource_started is None:resource_started=time.monotonic()
                    if time.monotonic()-resource_started>=resource_wait:
                        for name in pending:
                            state['tasks'][name].update(status='BLOCKED_RESOURCE',reason='Compatible resource/data dependency unavailable within finite wait')
                        break
                    stop.wait(poll)
            finally:stop.set()
        state['slots']=health
        state['status']='COMPLETED'if all(v['status']=='COMPLETED'for v in state['tasks'].values())else'PARTIAL'
        state['prior_controller_wall_s']=state.get('prior_controller_wall_s',0.)+time.monotonic()-started
        # Save the cumulative controller duration once, not twice.
        state['controller_wall_s']=state['prior_controller_wall_s'];state['gpu_slot_hours']=sum(v.get('slot_wall_s',0)for v in state['tasks'].values() if v.get('slot') in slots and slots[v['slot']].get('resource','gpu')=='gpu')/3600
        state['counts']={k:sum(v['status']==k for v in state['tasks'].values())for k in sorted(TERMINAL)}
        write_json(latest,state);return state
