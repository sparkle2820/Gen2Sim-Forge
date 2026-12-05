"""Finite, explicitly sampled scene labels through an installed LIBERO runtime."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess

from .engine import Artifact,Context,NodeType,WorkflowError,read_json,sha256,write_json


def parameters(value: dict) -> None:
    required={'python','backend','target_slot','capture_controls','commands','seed','alpha_threshold'}
    if set(value)!=required:raise WorkflowError('Annotation parameter fields must be '+str(sorted(required)))
    if not isinstance(value['python'],str) or not value['python']:raise WorkflowError('Installed LIBERO Python required')
    if value['backend'] not in ('native_mujoco','gaussian_mixed'):raise WorkflowError('Unsupported annotation backend')
    if not isinstance(value['target_slot'],str) or not value['target_slot']:raise WorkflowError('Explicit annotation target required')
    indices=value['capture_controls']
    if (not isinstance(indices,list) or not 1<=len(indices)<=120 or any(type(i)is not int or not 0<=i<=10000 for i in indices)
            or indices!=sorted(set(indices)) or indices[0]!=0):
        raise WorkflowError('Capture controls must be sorted unique integers starting at0, at most120 samples')
    if type(value['seed'])is not int or not 0<=value['seed']<2**31:raise WorkflowError('Nonnegative31-bit seed required')
    if type(value['alpha_threshold'])not in (int,float) or not 0<value['alpha_threshold']<=1:
        raise WorkflowError('Gaussian alpha threshold must be in(0,1]')
    command=value['commands']
    if not isinstance(command,dict):raise WorkflowError('Command source must be an object')
    if command.get('kind')=='noop':
        if set(command)!={'kind'}:raise WorkflowError('No-op command accepts only kind')
    elif command.get('kind')=='recorded':
        if (set(command)!={'kind','path','sha256','contract'} or not isinstance(command['path'],str) or not command['path']
                or not re.fullmatch('[a-f0-9]{64}',str(command['sha256']))
                or command['contract']!='libero_osc_pose_7d_20hz'):
            raise WorkflowError('Recorded commands require path, SHA256 and libero_osc_pose_7d_20hz contract')
    else:raise WorkflowError('Command kind must be noop or recorded')


def environment() -> dict:
    pipeline=str(Path(__file__).resolve().parents[1])
    return dict(os.environ,PYTHONPATH=pipeline+os.pathsep+os.environ.get('PYTHONPATH',''),
        PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')


def identity(value: dict,base: Path) -> dict:
    result=subprocess.run([value['python'],'-B','-m','workflow.annotation_worker','identity',value['backend']],
        env=environment(),capture_output=True,text=True,timeout=45)
    if result.returncode:raise WorkflowError('Annotation runtime probe failed: '+result.stderr[-1500:])
    record={'runtime':json.loads(result.stdout)}
    if value['commands']['kind']=='recorded':
        path=(base/value['commands']['path']).resolve()
        if sha256(path)!=value['commands']['sha256']:raise WorkflowError('Recorded command identity differs')
        record['commands_sha256']=sha256(path)
    return record


def capture(value: dict,inputs: dict[str,Artifact],context: Context) -> Artifact:
    from .nodes import _bundle
    source=inputs['bundle'];document=_bundle(source,context.use)
    if value['capture_controls'][-1]>document['task']['policy_horizon_controls']:
        raise WorkflowError('Capture prefix exceeds the original task horizon')
    request={'scene':str(source.root),'output':str(context.output),'use':context.use,'parameters':dict(value)}
    if value['commands']['kind']=='recorded':
        request['parameters']['commands']=dict(value['commands'],path=str((context.base/value['commands']['path']).resolve()))
    write_json(context.output/'request.json',request)
    with (context.output/'worker.stdout').open('wb')as out,(context.output/'worker.stderr').open('wb')as err:
        result=subprocess.run([value['python'],'-B','-m','workflow.annotation_worker','capture',str(context.output/'request.json')],
            env=environment(),stdout=out,stderr=err,timeout=900)
    if result.returncode:raise WorkflowError('Annotation worker failed: '+(context.output/'worker.stderr').read_text()[-2200:])
    if read_json(context.output/'annotations.json')['status']!='PASS':raise WorkflowError('Annotation capture contract failed')
    return Artifact('AnnotatedObservations',context.output,source.allowed_uses)


def registry() -> dict[str,NodeType]:
    return {'capture_scene_annotations':NodeType({'bundle':'SceneBundle'},'AnnotatedObservations',capture,parameters,identity)}
