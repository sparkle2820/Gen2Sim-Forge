"""Bind one user submission to existing per-slot Jobs and a finite ready queue."""
import copy
import json
from pathlib import Path,PurePosixPath
from uuid import uuid4

from .engine import WorkflowError,read_json,write_json,member
from .job import _identifier,job_document
from .ready_queue import document as queue_document,rpc


class MissingBinding(WorkflowError):
    pass


def bind(value,slot):
    if isinstance(value,dict):
        if '$binding'in value:
            key=value['$binding']
            if set(value)!={'$binding'}or not isinstance(key,str):raise WorkflowError('Binding references contain one name')
            if key not in slot.get('bindings',{}):raise MissingBinding('Missing binding: '+key)
            return copy.deepcopy(slot['bindings'][key])
        if '$data'in value:
            data=value['$data']
            if set(value)!={'$data'}or not isinstance(data,list)or len(data)!=2 or not all(isinstance(v,str)for v in data):
                raise WorkflowError('$data requires[data_root,relative_path]')
            root,name=data
            if root not in slot.get('data_roots',{}):raise MissingBinding('Missing data root: '+root)
            relative=PurePosixPath(name)
            if relative.is_absolute()or'..'in relative.parts or'\\'in name:raise WorkflowError('Data reference escapes its declared root')
            return str(PurePosixPath(slot['data_roots'][root])/relative)
        return {k:bind(v,slot)for k,v in value.items()}
    if isinstance(value,list):return [bind(v,slot)for v in value]
    return value


def compile_submission(source,deployment,output):
    source,deployment=Path(source).resolve(),Path(deployment).resolve();output=Path(output).resolve()
    plan,site=read_json(source),read_json(deployment)
    if plan.get('schema')!='gen2sim_submission_v1'or not _identifier(plan.get('id')):
        raise WorkflowError('Expected named gen2sim_submission_v1')
    if site.get('schema')!='gen2sim_deployment_v1'or not isinstance(site.get('slots'),list)or not site['slots']:
        raise WorkflowError('Expected deployment slots')
    if not isinstance(plan.get('templates'),dict)or not isinstance(plan.get('tasks'),list)or not plan['tasks']:
        raise WorkflowError('Submission requires Job templates and tasks')
    slots={};targets={};files={};documents={};compilation=plan['id']+'_'+uuid4().hex[:12]
    for slot in site['slots']:
        sid=slot.get('id')
        if not _identifier(sid)or sid in slots:raise WorkflowError('Distinct deployment slot IDs required')
        if not isinstance(slot.get('bindings',{}),dict)or not isinstance(slot.get('data_roots',{}),dict):
            raise WorkflowError('Deployment bindings/data_roots must be objects')
        if any(not isinstance(v,str)or not PurePosixPath(v).is_absolute()for v in slot.get('data_roots',{}).values()):
            raise WorkflowError('Deployment data roots must be absolute')
        if slot.get('transport')=='local':target=output/'slots'/sid
        else:
            if not isinstance(slot.get('publish_root'),str)or not PurePosixPath(slot['publish_root']).is_absolute():
                raise WorkflowError('Remote slots require an absolute publish_root')
            target=PurePosixPath(slot['publish_root'])/compilation/sid
        slots[sid]=slot;targets[sid]=str(target);files[sid]=[];documents[sid]={}
    output.mkdir(parents=True,exist_ok=False)
    diagnostics=[];tasks=[];seen=set()
    try:
        for task in plan['tasks']:
            name=task.get('id');template=task.get('template')
            if not _identifier(name)or name in seen or template not in plan['templates']:
                raise WorkflowError('Distinct task IDs and known template names required')
            seen.add(name);base=plan['templates'][template]
            if not isinstance(base,dict)or'items'in base:raise WorkflowError('Job templates leave items to submission tasks')
            if not isinstance(task.get('items'),list)or not task['items']:raise WorkflowError('Task needs existing Job items')
            for item in task['items']:
                for input_source in item.get('inputs', {}).values():
                    if input_source.get('kind') == 'queue_artifact' and input_source.get('binding') not in task.get('artifact_dependencies', {}):
                        raise WorkflowError('Queue artifact input has no declared dependency binding')
            selected=task.get('slots',list(slots))
            if not isinstance(selected,list)or not selected or not set(selected).issubset(slots):raise WorkflowError('Task slot selection differs from deployment')
            variants={}
            for sid in selected:
                try:job=bind({**copy.deepcopy(base),'items':task['items']},slots[sid])
                except MissingBinding as exc:
                    diagnostics.append({'task':name,'slot':sid,'status':'UNBOUND','reason':str(exc)});continue
                for key in ['max_create_requests','max_plan_requests']:
                    if job.get('producer_budget',{}).get(key,0)!=0:
                        raise WorkflowError('Submission queue requires zero create/plan budgets; producer reservation uses the existing standalone Job contract')
                for item in job['items']:
                    for material in item['inputs'].values():
                        if material.get('kind')in('manifest','solid_glb','textured_glb')and not Path(material['path']).is_absolute():
                            raise WorkflowError('Submission material paths use absolute bindings or$data roots')
                canonical=json.dumps(job,sort_keys=True,separators=(',',':'))
                if canonical in documents[sid]:relative=documents[sid][canonical]
                else:
                    relative='jobs/'+name+'.json';review=output/'slots'/sid/relative
                    review.parent.mkdir(parents=True,exist_ok=True);write_json(review,job);job_document(review)
                    documents[sid][canonical]=relative;files[sid].append(relative)
                review=output/'slots'/sid/relative
                variants[sid]=str(PurePosixPath(targets[sid])/relative)
                diagnostics.append({'task':name,'slot':sid,'status':'BOUND','review':str(review.relative_to(output))})
            if not variants:raise WorkflowError('Task has no bound Job variant: '+name)
            tasks.append({'id':name,'depends_on':task.get('depends_on',[]),'requires':task.get('requires',[]),
                'memory_mib':task['memory_mib'],'variants':variants,
                **({'artifact_dependencies':copy.deepcopy(task['artifact_dependencies'])} if 'artifact_dependencies'in task else {})})
        public_slots=[{k:copy.deepcopy(v)for k,v in slot.items()if k not in('bindings','data_roots','publish_root')}for slot in slots.values()]
        queue={'schema':'gen2sim_ready_queue_v1','slots':public_slots,'tasks':tasks,
            **{k:plan[k]for k in ['poll_s','resource_wait_s','task_timeout_s']if k in plan}}
        write_json(output/'queue.json',queue);queue_document(output/'queue.json')
        index={'schema':'gen2sim_compiled_submission_v1','status':'PASS','submission_id':plan['id'],'compilation_id':compilation,
            'queue':'queue.json','source_manifest':str(source),'deployment_manifest':str(deployment),
            'tasks':len(tasks),'variants':sum(len(t['variants'])for t in tasks),
            'job_files':sum(len(v)for v in files.values()),'diagnostics':diagnostics,
            'slots':{sid:{'target_root':targets[sid],'local_root':'slots/'+sid,'files':files[sid]}for sid in slots}}
        write_json(output/'compilation.json',index);return index
    except Exception as exc:
        write_json(output/'compilation.json',{'schema':'gen2sim_compiled_submission_v1','status':'FAILED',
            'error_type':type(exc).__name__,'error':str(exc),'diagnostics':diagnostics})
        raise


def publish_submission(output,*,call=rpc):
    output=Path(output).resolve();index=read_json(output/'compilation.json')
    if index.get('schema')!='gen2sim_compiled_submission_v1'or index['status']!='PASS':raise WorkflowError('Expected an accepted compiled submission')
    queue=queue_document(output/index['queue']);slots={s['id']:s for s in queue['slots']};receipts=[]
    for sid,row in index['slots'].items():
        if not row['files']:continue
        documents={name:read_json(member(output/row['local_root'],name))for name in row['files']}
        result=call(slots[sid],'publish',{'root':row['target_root'],'files':documents})
        receipts.append({'slot':sid,**result})
        write_json(output/'publication.json',{'status':'RUNNING','slots':receipts})
    result={'status':'PASS','slots':receipts,'new_api_calls':0};write_json(output/'publication.json',result);return result
