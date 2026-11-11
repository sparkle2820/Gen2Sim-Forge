"""Idempotent local/SSH launcher for one existing Job, with detached receipts."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .engine import WorkflowError,read_json,write_json,member


def publish(request):
    """Publish immutable JSON configuration only; starts no GPU/producer work."""
    root=Path(request['root']);files=request.get('files')
    if not root.is_absolute()or not isinstance(files,dict)or not files:
        raise WorkflowError('Configuration publication requires an absolute root and JSON files')
    targets={}
    for name,doc in files.items():
        target=member(root,name)
        if target.suffix!='.json'or not isinstance(doc,dict):raise WorkflowError('Only JSON configuration objects can be published')
        if target.exists()and read_json(target)!=doc:raise WorkflowError('Published configuration identity differs: '+name)
        targets[target]=doc
    written=0
    for target,doc in targets.items():
        if not target.exists():
            target.parent.mkdir(parents=True,exist_ok=True);write_json(target,doc);written+=1
    return {'status':'PASS','root':str(root),'files':len(files),'written':written,'existing':len(files)-written}


def probe(slot):
    if slot.get('resource','gpu')=='cpu':return {'status':'READY','resource':'cpu'}
    result=subprocess.run(['nvidia-smi','-i',str(slot['device_index']),
        '--query-gpu=uuid,name,memory.free,memory.total','--format=csv,noheader,nounits'],
        capture_output=True,text=True,timeout=15,check=True)
    uuid,name,free,total=[v.strip()for v in result.stdout.strip().split(',')]
    return {'status':'READY','uuid':uuid,'name':name,'free_mib':int(free),'total_mib':int(total)}


def status(request):
    root=Path(request['work'])
    if(root/'receipt.json').exists():return read_json(root/'receipt.json')
    if not(root/'request.json').exists():
        return {'status':'UNKNOWN','reason':'Claim initialization has no acknowledgement'}if root.exists()else{'status':'NOT_FOUND'}
    if(root/'launch.json').exists():
        launch=read_json(root/'launch.json');pid=launch['pid']
        try:os.kill(pid,0)
        except ProcessLookupError:return {'status':'UNKNOWN','reason':'Worker stopped without a terminal receipt','pid':pid}
        return {'status':'RUNNING','pid':pid}
    return {'status':'UNKNOWN','reason':'Claim exists; launch acknowledgement is unavailable'}


def launch(request):
    root=Path(request['work']);root.parent.mkdir(parents=True,exist_ok=True)
    try:root.mkdir()
    except FileExistsError:
        if(root/'request.json').exists()and read_json(root/'request.json')!=request:
            raise WorkflowError('Existing queue task identity has a different request')
        return status(request)
    write_json(root/'request.json',request)
    slot=request['slot'];env=dict(os.environ,**slot.get('env',{}))
    env.update(CUDA_VISIBLE_DEVICES='-1' if slot.get('resource','gpu')=='cpu' else str(slot['device_index']),HF_ENDPOINT='https://hf-mirror.com',
        HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    env['PYTHONPATH']=os.pathsep.join([slot['pipeline_root'],env.get('PYTHONPATH','')])
    try:
        with(root/'worker.stdout').open('w')as out,(root/'worker.stderr').open('w')as err:
            child=subprocess.Popen([slot['python'],'-m','workflow.queue_worker',str(root/'request.json')],
                env=env,stdout=out,stderr=err,start_new_session=True)
    except OSError as exc:
        result={'status':'FAILED','error_type':type(exc).__name__,'error':str(exc),'task_success':None}
        write_json(root/'receipt.json',result);return result
    write_json(root/'launch.json',{'pid':child.pid,'task_id':request['task_id'],'created_unix_s':time.time()})
    return {'status':'RUNNING','pid':child.pid}


def run(request):
    root=Path(request['work']);started=time.monotonic()
    try:
        from .job import run_job
        slot=request['slot'];path=Path(request['job']);doc=read_json(path)
        for name in ['max_create_requests','max_plan_requests']:
            if doc.get('producer_budget',{}).get(name,0)!=0:
                raise WorkflowError('Ready queue supports zero-create/zero-plan Job budgets')
        if slot.get('resource','gpu')=='cpu' and request['memory_mib']!=0:
            raise WorkflowError('CPU slots require zero GPU memory')
        for value in doc.get('resources',{}).values():
            if not isinstance(value,str):continue
            p=(path.parent/value).absolute()
            if p.suffix!='.json'or not p.is_file():continue
            resource=json.loads(p.read_text())
            if isinstance(resource,dict)and resource.get('schema')=='gen2sim_oft_runtime_v1':
                if slot.get('resource','gpu')=='cpu':raise WorkflowError('GPU runtime cannot use a CPU slot')
                if(resource['device_index']!=slot['device_index']or
                   (p.parent/resource['python']).absolute()!=Path(slot['python']).absolute()or
                   (p.parent/resource['pipeline_root']).absolute()!=Path(slot['pipeline_root']).absolute()):
                    raise WorkflowError('Job runtime affinity differs from the reserved GPU slot')
        health=probe(slot)
        if slot.get('resource','gpu')=='gpu' and health['free_mib']<request['memory_mib']:
            raise WorkflowError('Free GPU memory changed before worker admission')
        options = {'artifact_bindings': request['artifact_bindings']} if request.get('artifact_bindings') else {}
        summary=run_job(path,root/'job',execute_producers=False,**options)
        items=[read_json(root/'job'/r['result'])for r in summary['items']]
        complete=summary['status']=='COMPLETED'and all(r.get('evaluation_status','COMPLETED')=='COMPLETED'for r in items)
        outcomes={r['item_id']:r.get('task_success')for r in items}
        success=all(outcomes.values())if outcomes and all(type(v)is bool for v in outcomes.values())else None
        from .artifact_handoff import available_exports
        exports=available_exports(root/'job',summary)
        result={'status':'COMPLETED'if complete else('PARTIAL'if summary['status']=='PARTIAL'or exports else'FAILED'),'job_status':summary['status'],
            'job_result':str(root/'job/latest.json'),'task_success':success,'item_outcomes':outcomes,
            'completed_items':summary['completed'],'failed_items':summary['failed'],'new_api_calls':summary['new_api_calls'],
            'partial_items':summary.get('partial',0),
            'gpu':health,'wall_s':time.monotonic()-started,'exports':exports}
    except Exception as exc:
        import traceback
        result={'status':'FAILED','error_type':type(exc).__name__,'error':str(exc),
            'traceback':traceback.format_exc(),'task_success':None,'wall_s':time.monotonic()-started}
    write_json(root/'receipt.json',result)


if __name__=='__main__':run(read_json(Path(sys.argv[1])))
