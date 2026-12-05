"""Budgeted, outcome-blind proxy choice; descriptors and ranges come from the plan."""
from pathlib import Path
import math
import numpy as np
from .engine import Artifact, NodeType, WorkflowError, read_json, sha256, write_json


def choose(catalog: dict, plan: dict) -> dict:
    if catalog.get('schema')!='gen2sim_proxy_catalog_v1':raise WorkflowError('Expected proxy catalog')
    rows=sorted(catalog.get('candidates',[]),key=lambda r:r['id'])
    if not rows or len({r['id']for r in rows})!=len(rows):raise WorkflowError('Nonempty distinct candidate IDs required')
    method=plan.get('method');count=plan.get('count');budget=plan.get('budget')
    if method not in ('parameter_coverage','silhouette_priority','contact_coverage','shuffled_contact'):
        raise WorkflowError('Unknown proxy selector')
    if type(count)is not int or not 1<=count<=len(rows):raise WorkflowError('Invalid selected count')
    if type(budget)not in(int,float)or not math.isfinite(budget)or budget<=0:raise WorkflowError('Positive finite selection budget required')
    if type(plan.get('seed'))is not int or plan['seed']<0:raise WorkflowError('Explicit selection seed required')
    costs=np.asarray([r['cost']for r in rows],float)
    if not np.isfinite(costs).all()or np.any(costs<=0):raise WorkflowError('Positive finite candidate costs required')
    if any(set(r)&{'success','task_success','controls','reward'}for r in rows):
        raise WorkflowError('Outcome labels are not selector inputs')
    fields=plan['parameter_features']if method=='parameter_coverage'else plan['contact_features']
    if not fields or len(set(fields))!=len(fields):raise WorkflowError('Distinct explicit descriptor fields required')
    features=np.asarray([[r['features'][k]for k in fields]for r in rows],float)
    bounds=np.asarray([plan['bounds'][k]for k in fields],float)
    if not np.isfinite(features).all()or not np.isfinite(bounds).all()or bounds.shape!=(len(fields),2)or np.any(bounds[:,1]<=bounds[:,0]):
        raise WorkflowError('Finite descriptors and positive normalization ranges required')
    features=(features-bounds[:,0])/(bounds[:,1]-bounds[:,0])
    permutation=np.arange(len(rows))
    if method=='shuffled_contact':
        permutation=np.random.default_rng(plan['seed']).permutation(len(rows));features=features[permutation]
    distances=((features[:,None,:]-features[None,:,:])**2).sum(axis=2)
    similarity=1/(1+distances);covered=np.zeros(len(rows));selected=[];spent=0.;steps=[]
    # Coverage arms use the same facility-location objective; only representation differs.
    for _ in range(count):
        viable=[i for i in range(len(rows))if i not in selected and spent+costs[i]<=budget+1e-12]
        if not viable:break
        if method=='silhouette_priority':
            scores=np.asarray([r['visual_distance']for r in rows],float)
            if not np.isfinite(scores).all()or np.any(scores<0):raise WorkflowError('Finite nonnegative silhouette distances required')
            best=min(viable,key=lambda i:(scores[i],rows[i]['id']));gain=None
        else:
            gains={i:float((np.maximum(covered,similarity[:,i])-covered).mean())/costs[i]for i in viable}
            best=min(viable,key=lambda i:(-gains[i],rows[i]['id']));gain=gains[best]
            covered=np.maximum(covered,similarity[:,best])
        selected.append(best);spent+=float(costs[best]);steps.append({'id':rows[best]['id'],'cost':float(costs[best]),'gain_per_cost':gain})
    return {'schema':'gen2sim_proxy_selection_v1','method':method,'selected_ids':[rows[i]['id']for i in selected],
            'requested_count':count,'selected_count':len(selected),'budget':budget,'spent':spent,'candidate_count':len(rows),
            'status':'COMPLETE'if len(selected)==count else'BUDGET_LIMITED','steps':steps,
            'descriptor_fields':fields,'normalization_bounds':{k:plan['bounds'][k]for k in fields},
            'feature_permutation':permutation.tolist()if method=='shuffled_contact'else None,
            'outcome_fields_used':False,'scope':'Candidate allocation; task utility is measured by an independent consumer'}


def parameters(p):
    if set(p)!={'source','plan'}or not isinstance(p['source'],str)or not isinstance(p['plan'],dict):
        raise WorkflowError('Proxy choice requires catalog source and explicit plan')


def identity(p,base):
    path=(base/p['source']).resolve()
    return {'catalog_sha256':sha256(path)}


def run(p,inputs,context):
    path=(context.base/p['source']).resolve();catalog=read_json(path)
    if context.use not in catalog.get('allowed_uses',[]):raise WorkflowError('Catalog use not admitted')
    result=choose(catalog,p['plan']);result['source_catalog_sha256']=sha256(path)
    write_json(context.output/'selection.json',result)
    return Artifact('ProxySelection',context.output,tuple(catalog['allowed_uses']))


def registry():
    return {'select_proxy_candidates':NodeType({},'ProxySelection',run,parameters,identity)}
