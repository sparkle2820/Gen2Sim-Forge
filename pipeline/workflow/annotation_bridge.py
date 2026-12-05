"""Optional label sidecars for the existing action-chunk format."""
from __future__ import annotations

import json
from pathlib import Path
import shutil

from .engine import WorkflowError,member,read_json,sha256,write_json


def packet(path: Path) -> dict:
    import hashlib
    import numpy as np
    from PIL import Image
    d=read_json(path)
    if d.get('schema')!='gen2sim_scene_annotations_v1' or d.get('status')!='PASS' or not d.get('files'):
        raise WorkflowError('Expected a completed synchronized annotation packet')
    for name,identity in d['files'].items():
        p=member(path.parent,name)
        if not p.is_file() or p.stat().st_size!=identity['bytes'] or sha256(p)!=identity['sha256']:
            raise WorkflowError('Annotation member identity differs: '+name)
    seen=set()
    for f in d['frames']:
        if f['id']in seen:raise WorkflowError('Duplicate annotation frame ID')
        seen.add(f['id'])
        if f['rgb']not in d['files'] or f['labels']not in d['files']:raise WorkflowError('Unbound annotation frame member')
        with Image.open(member(path.parent,f['rgb']))as image:rgb=np.asarray(image)
        if (rgb.shape!=(256,256,3)or rgb.dtype!=np.uint8
                or hashlib.sha256(rgb.tobytes()).hexdigest()!=f['rgb_sha256']
                or hashlib.sha256(np.ascontiguousarray(rgb[::-1]).tobytes()).hexdigest()!=f['policy_raw_rgb_sha256']):
            raise WorkflowError('Annotation RGB raster/pixel identities differ')
    return d


def check_options(parameters: dict) -> None:
    options=parameters['scene_annotations'];families=parameters['family_splits']
    if not isinstance(options,list) or not options:raise WorkflowError('scene_annotations requires source/case entries')
    for row in options:
        if (not isinstance(row,dict)or set(row)!={'source','case'}
                or any(not isinstance(v,str)or not v for v in row.values())):
            raise WorkflowError('Each annotation source requires nonempty source and case')
    if not isinstance(families,dict) or not families or set(families)-{'train','validation','test','engineering_evaluation'}:
        raise WorkflowError('Explicit supported family splits required')
    seen=set()
    for values in families.values():
        if not isinstance(values,list):raise WorkflowError('Family split members must be lists')
        for family in values:
            if not isinstance(family,str) or not family or family in seen:raise WorkflowError('Family splits overlap or contain invalid IDs')
            seen.add(family)


def identity(parameters: dict,base: Path) -> object:
    if 'scene_annotations'not in parameters:return None
    result=[]
    for row in parameters['scene_annotations']:
        path=(base/row['source']).resolve();d=packet(path)
        result.append({'case':row['case'],'manifest':sha256(path),'files':d['files']})
    return result


def link(root: Path,options: list[dict],families: dict,base: Path) -> dict:
    dataset=read_json(root/'dataset.json');samples=json.loads((root/'samples.json').read_text())
    source_cases={r['case']:r for r in read_json(root/'sources.json')['episodes']}
    roles={family:role for role,values in families.items()for family in values}
    actual={r['conditioning_group']for r in samples}
    if actual!=set(roles):raise WorkflowError('Family split IDs must cover the exact dataset conditioning groups')
    for row in samples:
        if roles[row['conditioning_group']]!=row['split']:
            raise WorkflowError('Declared family role differs from existing sample split')
    reports=[]
    for number,option in enumerate(options):
        path=(base/option['source']).resolve();d=packet(path);case=option['case']
        if case not in source_cases:raise WorkflowError('Annotation case is absent from the action sources')
        command=d['commands'];source=source_cases[case]
        if (command.get('kind')!='recorded' or command.get('contract')!='libero_osc_pose_7d_20hz'
                or command.get('sha256')!=source['source_trajectory_sha256']):
            raise WorkflowError('Annotation commands differ from the recorded action trajectory')
        rows={r['query_control']:r for r in samples if r['case']==case}
        if len(rows)!=sum(r['case']==case for r in samples):raise WorkflowError('Duplicate case/control samples')
        folder=f'scene-labels/{number:04d}';destination=root/folder;destination.mkdir(parents=True)
        for name in d['files']:
            target=member(destination,name);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(member(path.parent,name),target)
        shutil.copyfile(path,destination/'annotations.json');events=[]
        for f in d['frames']:
            row=rows.get(f['control']);camera={'agentview':'main','robot0_eye_in_hand':'wrist'}.get(f['camera']['name'])
            reason=None
            if row is None:reason='no_action_query_at_control'
            elif camera is None:reason='unsupported_action_camera'
            elif (row['suite']!=d['task']['suite']or row['task_index']!=d['task']['index']
                    or row['initial_state']!=d['task']['initial_state_index']):
                raise WorkflowError('Annotation task/initial state differs from the action source')
            elif row.get('observation_backend','native_mujoco')!=d['backend']:reason='observation_backend_differs'
            elif row[camera+'_sha256']!=f['policy_raw_rgb_sha256']:reason='query_RGB_pixels_differ'
            if reason is None:
                attached=row.setdefault('scene_annotations',{})
                if camera in attached:raise WorkflowError('Duplicate target annotation for one sample/camera')
                attached[camera]={'packet':folder+'/annotations.json','frame':f['id'],
                    'target_slot':d['target_slot'],'pixel_binding':'exact policy raw RGB SHA256 and query control',
                    'source_scene_bundle_sha256':d['scene_bundle_sha256']}
            events.append({'frame':f['id'],'control':f['control'],'camera':camera,'matched':reason is None,'reason':reason})
        reports.append({'manifest':folder+'/annotations.json','source_manifest_sha256':sha256(path),
            'case':case,'backend':d['backend'],'target_slot':d['target_slot'],'events':events})
    count=sum(bool(r.get('scene_annotations'))for r in samples)
    report={'schema':'gen2sim_action_scene_labels_v1','packets':reports,'family_splits':families,
        'family_policy':'Caller-declared conditioning groups must keep the existing role, with one role per group',
        'action_samples':len(samples),'samples_with_labels':count,
        'matched_frames':sum(e['matched']for p in reports for e in p['events']),
        'unmatched_frames':sum(not e['matched']for p in reports for e in p['events']),
        'labelled_training_samples':sum(r['split']=='train'and r['training_eligible']and bool(r.get('scene_annotations'))for r in samples),
        'raster':'Stored labels top-left; ActionChunkReader converts labels to policy raw to match its RGB',
        'reader_tensor_contract':{'camera_order':['main','wrist'],'labels_raster':'policy raw, bottom-left; SDK preprocessing remains separate',
            'K_policy_raw':'F@K_top_left where F=[[1,0,0],[0,-1,256],[0,0,1]] in continuous pixel-corner coordinates',
            'depth_kind':{'0':'unavailable','1':'native_geometric_camera_z','2':'appearance_composite_with_Gaussian_expected_z'},
            'semantic_ids':'Packet-local target IDs; packet category metadata provides semantics',
            'missing':'available=False, masks=-1(ignore), valid depth=False, bbox=-1; pose/K valid only when available'},
        'supervision':'Original actions, teacher, command source, outcomes and sample roles retained; optional perception sidecars'}
    dataset['scene_annotations']=report
    dataset['split_scope']='Existing sample roles validated against caller-declared disjoint family_splits; real-object held-out evidence remains separate'
    (root/'samples.json').write_text(json.dumps(samples,ensure_ascii=False,indent=2)+'\n');write_json(root/'dataset.json',dataset)
    write_json(root/'annotation-link.json',report)
    return report
