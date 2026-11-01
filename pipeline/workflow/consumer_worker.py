"""Separate policy-environment workers for typed training/evaluation consumers."""
from pathlib import Path
import json
import shutil
import sys
import time

from .engine import read_json, write_json, sha256


def extract(request):
    import numpy as np
    import torch
    from .oft_runtime import load
    from .action_targets import commands_to_targets
    dataset=Path(request['dataset']);output=Path(request['output']);profile=request['runtime'];started=time.monotonic()
    samples=json.loads((dataset.parent/'samples.json').read_text());data=np.load(dataset.parent/'action-chunks.npz',allow_pickle=False)
    policy,runtime=load(profile,output);layer=policy.action_head.model.fc2
    initial={k:v.detach().float().cpu().clone()for k,v in layer.state_dict().items()}
    captured=[];features=[];targets=[];masks=[];rows=[];packs={}
    handle=layer.register_forward_pre_hook(lambda module,args:captured.append(args[0].detach().float().cpu().clone()))
    stats=policy.model.get_action_stats(profile['unnorm_key'])
    try:
        for i,row in enumerate(samples):
            path=str((dataset.parent/row['query_rgb_file']).resolve())
            if path not in packs:
                with np.load(path,allow_pickle=False)as z:packs[path]={k:z[k]for k in ['main','wrist','proprio','controls']}
            rgb=packs[path];index=row['query_rgb_index'];captured.clear()
            if int(rgb['controls'][index])!=row['query_control']:raise ValueError('RGB/action query control mismatch')
            np.testing.assert_array_equal(rgb['proprio'][index],data['proprio'][i])
            with torch.inference_mode():
                policy.predict_action_batch({'main_images':rgb['main'][index:index+1].copy(),'wrist_images':rgb['wrist'][index:index+1].copy(),
                    'states':data['proprio'][i:i+1].copy(),'task_descriptions':[row['task_language']]},do_sample=False)
            if len(captured)!=1 or captured[0].shape!=(1,8,layer.in_features):raise ValueError('OFT projection input shape differs')
            mask=data['valid_action_mask'][i];target=np.zeros((8,7),np.float32)
            target[mask]=commands_to_targets(data['actions'][i][mask],stats)
            features.append(captured[0][0]);targets.append(torch.from_numpy(target));masks.append(torch.from_numpy(mask.copy()))
            rows.append({**row,'role':row['split']})
    finally:handle.remove();data.close()
    torch.save({'features':torch.stack(features),'targets':torch.stack(targets),'valid_action_mask':torch.stack(masks)},output/'features.pt')
    torch.save({'state_dict':initial,'input_dim':layer.in_features,'output_dim':7,
                'base_ref':profile['base_ref'],'unnorm_key':profile['unnorm_key'],'image_transform':profile['image_transform']},output/'initial-projection.pt')
    write_json(output/'samples.json',{'samples':rows})
    write_json(output/'features.json',{'schema':'gen2sim_frozen_oft_features_v1','base_ref':profile['base_ref'],
        'unnorm_key':profile['unnorm_key'],'image_transform':profile['image_transform'],'allowed_uses':['learning_diagnostic'],
        'files':{name:{'bytes':(output/name).stat().st_size,'sha256':sha256(output/name)}for name in ['features.pt','samples.json','initial-projection.pt']}})
    write_json(output/'extraction.json',{'status':'PASS','samples':len(rows),'valid_actions':int(torch.stack(masks).sum()),
        'source_dataset_sha256':sha256(dataset),'runtime':runtime,'gpu_slot_hours':(time.monotonic()-started)/3600,
        'model_loads':1,'policy_forward_passes':len(rows),'new_closed_loop_episodes':0,'optimizer_updates':0})


def train(request):
    import numpy as np
    import torch
    from torch import nn
    from .oft_output_projection import FP32Output
    source,output=Path(request['source']),Path(request['output']);p=request['parameters'];started=time.monotonic()
    basis=read_json(source/'features.json');samples=read_json(source/'samples.json')['samples']
    data=torch.load(source/'features.pt',map_location='cpu',weights_only=True)
    x,y,mask=data['features'].float(),data['targets'].float(),data['valid_action_mask'].bool()
    if x.ndim!=3 or x.shape[1]!=8 or y.shape!=(*x.shape[:2],7)or mask.shape!=x.shape[:2]or len(samples)!=len(x):
        raise ValueError('Frozen features, targets, masks and sample identities differ')
    if not torch.isfinite(x).all()or not torch.isfinite(y).all():raise ValueError('Nonfinite feature/target')
    initial=torch.load(source/'initial-projection.pt',map_location='cpu',weights_only=True)
    layer=FP32Output(x.shape[-1],7).float();layer.load_state_dict(initial['state_dict'])
    torch.manual_seed(p['seed']);np.random.seed(p['seed'])
    ids=torch.tensor([i for i,row in enumerate(samples)if row['role']=='train']);validation=torch.tensor([i for i,row in enumerate(samples)if row['role']!='train'])
    if not len(ids)or not len(validation):raise ValueError('Separate declared training and validation rows required')
    optimizer=torch.optim.SGD(layer.parameters(),lr=p['learning_rate'])
    def loss(index):return ((layer(x[index])-y[index]).abs()*mask[index,:,None]).sum()/(mask[index].sum()*7)
    with torch.no_grad():before=[float(loss(ids)),float(loss(validation))]
    log=[];generator=torch.Generator().manual_seed(p['seed'])
    for step in range(p['updates']):
        batch=ids[torch.randperm(len(ids),generator=generator)[:p['batch_size']]]
        optimizer.zero_grad(set_to_none=True);value=loss(batch);value.backward()
        grad=float(nn.utils.clip_grad_norm_(layer.parameters(),p['gradient_clip']));optimizer.step()
        if not np.isfinite(grad)or not torch.isfinite(value):raise ValueError('Nonfinite training update')
        log.append({'step':step+1,'batch_loss_before_update':float(value.detach()),'gradient_norm':grad})
    with torch.no_grad():after=[float(loss(ids)),float(loss(validation))];prediction=layer(x).clone()
    delta=float(torch.linalg.vector_norm(torch.cat([(layer.state_dict()[k]-initial['state_dict'][k]).reshape(-1)for k in initial['state_dict']])))
    checkpoint={'state_dict':layer.state_dict(),'input_dim':x.shape[-1],'output_dim':7,
                'base_ref':basis['base_ref'],'unnorm_key':basis['unnorm_key'],'image_transform':basis['image_transform']}
    torch.save(checkpoint,output/'output-projection.pt');shutil.copyfile(source/'initial-projection.pt',output/'initial-projection.pt')
    reload=FP32Output(x.shape[-1],7).float();reload.load_state_dict(torch.load(output/'output-projection.pt',map_location='cpu',weights_only=True)['state_dict'])
    with torch.no_grad():error=float((reload(x)-prediction).abs().max())
    if error!=0 or delta==0:raise ValueError('Projection update/reload contract failed')
    write_json(output/'steps.json',{'steps':log})
    write_json(output/'basis.json',{k:basis[k]for k in ('base_ref','unnorm_key','image_transform')})
    write_json(output/'training.json',{'status':'PASS','updates':p['updates'],'seed':p['seed'],'batch_size':p['batch_size'],
        'trainable_parameters':sum(t.numel()for t in layer.parameters()),'train_loss_before':before[0],'train_loss_after':after[0],
        'validation_loss_before':before[1],'validation_loss_after':after[1],'parameter_delta_l2':delta,
        'reload_max_abs':error,'checkpoint_sha256':sha256(output/'output-projection.pt'),'elapsed_s':time.monotonic()-started,
        'device':'CPU','scope':'Configured model-component updates on the declared engineering split'})


def evaluate(request,*,resident=None):
    import numpy as np
    import torch
    from .oft_runtime import load
    from .oft_output_projection import install
    from .policy_evaluation import episode
    output=Path(request['output']);profile=request['runtime']
    projection=Path(request['projection']) if request.get('projection') else None
    head=Path(request['head']) if request.get('head') else None
    if projection is not None and head is not None:raise ValueError('Choose one trained component')
    if projection is not None:
        basis=read_json(projection/'basis.json')
        for key in ('base_ref','unnorm_key','image_transform'):
            if basis[key]!=profile[key]:raise ValueError('Evaluation base/preprocessing differs from training: '+key)
    elif head is not None:
        basis=read_json(head/'basis.json')
        for key in ('base_ref','unnorm_key','image_transform'):
            if basis[key]!=profile[key]:raise ValueError('Head evaluation runtime differs: '+key)
    elif any(case['arm']!='base' for case in request['cases']):
        raise ValueError('A projection-free evaluation requires base-policy arms')
    started=time.monotonic();rows=[]
    if resident is None or not resident:
        policy,runtime=load(profile,output)
        if resident is not None:
            resident.update(policy=policy,runtime=runtime,profile=dict(profile),loading_info=read_json(output/'loading-info.json'))
    else:
        if resident['profile']!=profile or head is not None or projection is not None:
            raise ValueError('Resident base runtime or component differs')
        policy=resident['policy'];runtime=dict(resident['runtime'],model_load_s=0.,model_loads=0,resident_reuse=True)
        write_json(output/'loading-info.json',resident['loading_info'])
    original_head={k:v.detach().cpu().clone() for k,v in policy.action_head.state_dict().items()} if head is not None else None
    for case in request['cases']:
        checkpoint=None
        if projection is not None:
            checkpoint=projection/('initial-projection.pt'if case['arm']=='fp32_reference'else'output-projection.pt')
            install(policy,checkpoint)
        if head is not None:
            if case['arm'] not in ('base','candidate'):raise ValueError('Unsupported complete-head evaluation arm')
            checkpoint=head/'action-head.pt' if case['arm']=='candidate' else None
            policy.action_head.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True)['state_dict']
                if checkpoint else original_head,strict=True)
            policy.action_head.eval()
        directory=output/'episodes'/case['id'];directory.mkdir(parents=True,exist_ok=True)
        try:
            result=episode(policy,case,directory,profile)
            rows.append({'id':case['id'],'arm':case['arm'],'execution_status':'COMPLETED','task_success':result['success'],
                         'controls':result['controls'],'seed':case['seed'],'initial_state':case['initial_state'],
                         'checkpoint_sha256':sha256(checkpoint) if checkpoint else None,
                         'observation_backend':result['observation_backend'],
                         'base_ref':profile['base_ref'],'result':str((directory/'result.json').relative_to(output))})
        except Exception as error:
            import traceback
            write_json(directory/'failure.json',{'error_type':type(error).__name__,'error':str(error),'traceback':traceback.format_exc()})
            rows.append({'id':case['id'],'arm':case['arm'],'execution_status':'FAILED','error_type':type(error).__name__})
        write_json(output/'evaluation.json',{'status':'RUNNING','runtime':runtime,'cases':rows})
        print(json.dumps(rows[-1]),flush=True)
    elapsed=time.monotonic()-started
    complete=all(x['execution_status']=='COMPLETED'for x in rows)
    write_json(output/'evaluation.json',{'schema':'gen2sim_policy_evaluation_v1','status':'COMPLETED'if complete else'PARTIAL',
        'task_success':all(x['task_success']for x in rows) if complete else None,
        'task_success_definition':'All requested episodes completed and satisfied their original success predicates; null for execution failures',
        'attempted_cases':len(rows),'completed_cases':sum(x['execution_status']=='COMPLETED'for x in rows),
        'successful_cases':sum(x.get('task_success') is True for x in rows),
        'failed_task_cases':sum(x.get('task_success') is False for x in rows),
        'runtime':runtime,'cases':rows,'model_loads':runtime['model_loads'],'wall_s':elapsed,'gpu_slot_hours':elapsed/3600,
        'gpu_slot_hour_definition':'One GPU reserved from model load through sequential case completion',
        'scope':'Configured native-MuJoCo scene/policy batch with declared native or Gaussian-mixed observations; failures retained'})


if __name__=='__main__':
    mode,path=sys.argv[1:3];request=read_json(Path(path))
    if mode=='train':train(request)
    elif mode=='evaluate':evaluate(request)
    elif mode=='extract':extract(request)
    else:raise ValueError('Unknown consumer worker mode')
