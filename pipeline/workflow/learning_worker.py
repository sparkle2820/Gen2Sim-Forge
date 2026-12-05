"""Actual frozen-backbone feature extraction and complete continuous-action-head updates."""
import json
from pathlib import Path
import sys
import time

from .engine import read_json, sha256, write_json


def extract(request):
    import numpy as np
    import torch
    from .oft_runtime import load
    from .action_targets import commands_to_targets
    from .data_bridge import ActionChunkReader
    path, output = Path(request['dataset']), Path(request['output'])
    profile = request['runtime']
    reader=ActionChunkReader(path.parent)
    samples=reader.samples
    source = read_json(path)
    started = time.monotonic()
    policy, runtime = load(profile,output)
    holder = {}
    def before(module,args):holder['features'] = args[0].detach().cpu()
    def after(module,args,value):holder['prediction'] = value.detach().cpu()
    hooks = [policy.action_head.model.register_forward_pre_hook(before),policy.action_head.model.register_forward_hook(after)]
    initial = {k:v.detach().cpu().float() for k,v in policy.action_head.state_dict().items()}
    torch.save(initial,output/'initial-action-head.pt')
    features, predictions, targets, masks = [],[],[],[]
    stats = policy.model.get_action_stats(profile['unnorm_key'])
    try:
        for i,row in enumerate(samples):
            recorded = row.get('supervision_type')in ('recorded_command_proposal_rollout','pose_feedback_proposal_rollout')
            if recorded and row.get('command_contract')!='libero_osc_pose_7d_20hz':
                raise ValueError('Recorded proposal command-space evidence is absent')
            if not recorded and row['source_unnorm_key'] != profile['unnorm_key']:
                raise ValueError('Recorded source normalization differs from the feature runtime')
            sample=reader[i]
            holder.clear()
            with torch.inference_mode():
                policy.predict_action_batch({'main_images':sample['main_images'][None],
                    'wrist_images':sample['wrist_images'][None],'states':sample['states'][None],
                    'task_descriptions':[row['task_language']]},do_sample=False)
            if holder['features'].shape != (1,8,28672) or holder['prediction'].shape != (1,8,7):
                raise ValueError('Complete OFT action-head tensor shape differs')
            if not torch.isfinite(holder['features']).all() or not torch.isfinite(holder['prediction']).all():
                raise ValueError('Nonfinite frozen features/predictions')
            mask = sample['valid_action_mask']
            target = np.zeros((8,7),np.float32)
            target[mask] = commands_to_targets(sample['actions'][mask],stats)
            features.append(holder['features'][0]);predictions.append(holder['prediction'][0])
            targets.append(torch.from_numpy(target));masks.append(torch.from_numpy(mask.copy()))
            write_json(output/'progress.json',{'samples':i+1,'planned':len(samples)})
    finally:
        for h in hooks:h.remove()
    torch.save({'features':torch.stack(features),'reference_predictions':torch.stack(predictions),
        'targets':torch.stack(targets),'valid_action_mask':torch.stack(masks)},output/'features.pt')
    write_json(output/'samples.json',{'samples':samples})
    write_json(output/'features.json',{'schema':'gen2sim_oft_action_features_v1','status':'PASS',
        'base_ref':profile['base_ref'],'unnorm_key':profile['unnorm_key'],'image_transform':profile['image_transform'],
        'component':'entire L1RegressionActionHead','samples':len(samples),
        'training_eligible_samples':source['training_eligible_samples'],'supervision_type':source['supervision_type'],
        'source_dataset_sha256':sha256(path),'runtime':runtime,'feature_shape':[len(samples),8,28672],
        'training_scene_bundle_sha256':sorted({r['scene_bundle_sha256'] for r in samples if r.get('scene_bundle_sha256')}),
        'files':{name:{'bytes':(output/name).stat().st_size,'sha256':sha256(output/name)}
            for name in ['features.pt','samples.json','initial-action-head.pt']},
        'policy_forward_passes':len(samples),'model_loads':1,'wall_s':time.monotonic()-started,
        'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'scope':source['supervision_scope']})


def train(request):
    import numpy as np
    import torch
    import torch.nn.functional as F
    source, output = Path(request['source']), Path(request['output'])
    p, profile = request['parameters'],request['runtime']
    sys.path.insert(0,profile['openvla_root'])
    from prismatic.models.action_heads import L1RegressionActionHead
    started = time.monotonic()
    basis = read_json(source/'features.json')
    for name, identity in basis['files'].items():
        path = source/name
        if path.stat().st_size != identity['bytes'] or sha256(path) != identity['sha256']:
            raise ValueError('Action-head feature member changed: '+name)
    samples = read_json(source/'samples.json')['samples']
    data = torch.load(source/'features.pt',map_location='cpu',weights_only=True)
    initial = torch.load(source/'initial-action-head.pt',map_location='cpu',weights_only=True)
    x,y,mask = data['features'],data['targets'].float(),data['valid_action_mask'].bool()
    if x.shape != (len(samples),8,28672) or y.shape != (len(samples),8,7) or mask.shape != (len(samples),8):
        raise ValueError('Action-head features, actions, masks and sample rows differ')
    if not torch.isfinite(x).all() or not torch.isfinite(y).all():raise ValueError('Nonfinite training data')
    ids = torch.tensor([i for i,r in enumerate(samples) if r['split']=='train' and r.get('training_eligible',True)],dtype=torch.long)
    validation = torch.tensor([i for i,r in enumerate(samples) if r['split']!='train'],dtype=torch.long)
    if not len(ids):raise ValueError('No eligible training rows')
    torch.manual_seed(p['seed']);torch.backends.cuda.matmul.allow_tf32=False
    head = L1RegressionActionHead(input_dim=4096,hidden_dim=4096,action_dim=7).float().cuda()
    head.load_state_dict(initial,strict=True)
    def evaluate(indices):
        if not len(indices):return None
        # Evaluate the deployed BF16 head on the exact saved BF16 backbone inputs.
        deployment = L1RegressionActionHead(input_dim=4096,hidden_dim=4096,action_dim=7).bfloat16().cuda()
        deployment.load_state_dict(head.state_dict(),strict=True);deployment.eval()
        total=valid=0
        with torch.no_grad():
            for i in indices:
                value=deployment.model(x[i:i+1].cuda()).float().cpu()
                total += float(((value-y[i:i+1]).abs()*mask[i:i+1,:,None]).sum())
                valid += int(mask[i].sum())*7
        del deployment
        return total/valid
    before = {'train_L1':evaluate(ids),'validation_L1':evaluate(validation)}
    optimizer = torch.optim.AdamW(head.parameters(),lr=p['learning_rate'],weight_decay=p['weight_decay'])
    order = np.random.default_rng(p['seed']).integers(0,len(ids),size=(p['updates'],p['batch_size']))
    log = []
    for step,indices in enumerate(order,1):
        chosen=ids[torch.from_numpy(indices)];m=mask[chosen].cuda()
        optimizer.zero_grad(set_to_none=True)
        value=head.model(x[chosen].float().cuda())
        loss=((value-y[chosen].cuda()).abs()*m[:,:,None]).sum()/(m.sum()*7)
        if not torch.isfinite(loss):raise ValueError('Nonfinite action-head loss')
        loss.backward()
        grad=float(torch.nn.utils.clip_grad_norm_(head.parameters(),p['gradient_clip'],error_if_nonfinite=True))
        optimizer.step()
        log.append({'step':step,'loss_before_update':float(loss.detach()),'gradient_norm':grad})
        write_json(output/'progress.json',{'step':step,'planned':p['updates']})
    final = {k:v.detach().cpu() for k,v in head.state_dict().items()}
    update = max(float((final[k]-initial[k]).abs().max()) for k in final)
    if not update or not all(torch.isfinite(t).all() for t in final.values()):raise ValueError('No finite action-head update')
    torch.save({'state_dict':final,'base_ref':basis['base_ref'],'unnorm_key':basis['unnorm_key'],
        'image_transform':basis['image_transform'],'component':'entire L1RegressionActionHead'},output/'action-head.pt')
    reloaded=torch.load(output/'action-head.pt',map_location='cpu',weights_only=True)['state_dict']
    if not all(torch.equal(final[k],reloaded[k]) for k in final):raise ValueError('Head checkpoint reload differs')
    head.load_state_dict(reloaded,strict=True)
    after={'train_L1':evaluate(ids),'validation_L1':evaluate(validation)}
    write_json(output/'basis.json',{**{k:basis[k] for k in ('base_ref','unnorm_key','image_transform')},
        'supervision_type':basis['supervision_type'],'training_scene_bundle_sha256':basis['training_scene_bundle_sha256']})
    write_json(output/'steps.json',{'steps':log,'sample_order':order.tolist()})
    write_json(output/'training.json',{'status':'PASS','updates':p['updates'],'seed':p['seed'],
        'trainable_parameters':sum(v.numel() for v in head.parameters()),'train_samples':len(ids),
        'validation_samples':len(validation),'trainable_component':'entire L1RegressionActionHead',
        'frozen_components':['VLM','proprio_projector'],'before':before,'after':after,
        'maximum_parameter_update':update,'reload_exact':True,
        'deployment_changed_tensors':sum(not torch.equal(final[k].bfloat16(),initial[k].bfloat16()) for k in final),
        'checkpoint_sha256':sha256(output/'action-head.pt'),'wall_s':time.monotonic()-started,
        'model_loads':0,'gpu':torch.cuda.get_device_name(),'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
        'supervision_type':basis['supervision_type'],
        'scope':'Configured full action-head updates on executed teacher commands; dataflow evidence, independent expert utility has separate evidence'})


if __name__ == '__main__':
    mode,path = sys.argv[1:3]
    {'extract':extract,'train':train}[mode](read_json(Path(path)))
