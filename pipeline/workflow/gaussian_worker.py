"""Isolated gsplat worker; controller and simulation retain their existing runtimes."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

from .engine import read_json, sha256, write_json
from .gaussian_nodes import helpers


def srgb_to_linear(value):
    value=np.asarray(value)
    return np.where(value<=.04045,value/12.92,((value+.055)/1.055)**2.4)


def linear_to_srgb(value):
    value=np.clip(value,0,1)
    return np.where(value<=.0031308,12.92*value,1.055*value**(1/2.4)-.055)


def runtime_identity() -> dict:
    helpers()
    from gsplat_renderer import CACHED_EXTENSION
    root=Path(__file__).resolve().parents[1]/'appearance'
    return {'python':sys.version.split()[0],
            'versions':{name:importlib.metadata.version(name) for name in ('torch','gsplat','numpy')},
            'cached_cuda_extension_sha256':sha256(CACHED_EXTENSION) if CACHED_EXTENSION.is_file() else None,
            'helpers':{name:sha256(root/name) for name in (
                'gsplat_renderer.py','appearance_gsplat_artifact.py','appearance_gsplat_adapter.py',
                'appearance_renderer.py','appearance_manifest.py','appearance_transforms.py')}}


def backend():
    import torch
    helpers()
    from gsplat_renderer import ensure_backend
    if not torch.cuda.is_available():raise RuntimeError('Actual CUDA runtime is required')
    free,total=torch.cuda.mem_get_info()
    if free<1536*1024**2:raise RuntimeError('GPU worker requires at least1536MiB currently free')
    torch.cuda.set_per_process_memory_fraction(.06)
    result=ensure_backend()
    torch.cuda.reset_peak_memory_stats()
    return result


def camera_tensors(row):
    import torch
    helpers()
    from appearance_gsplat_adapter import camera_spec_to_gsplat, PROJECTION_EXPLICIT_INTRINSICS
    from appearance_renderer import CameraSpec, FrameStamp
    stamp=FrameStamp(0,0,'calibrated_reference',0,0,0,0.,'post_reset')
    camera=CameraSpec(stamp,'main','calibrated_reference',256,256,45.,.001,10.,
                      tuple(map(tuple,row['T_world_camera'])),'mujoco_opengl_c2w','top_left_hwc_uint8')
    adapter=camera_spec_to_gsplat(camera,projection_source=PROJECTION_EXPLICIT_INTRINSICS,explicit_K=row['K'])
    return (torch.tensor(np.asarray(adapter.viewmat_world_to_camera),dtype=torch.float32,device='cuda')[None],
            torch.tensor(np.asarray(adapter.K),dtype=torch.float32,device='cuda')[None])


def rasterize_with_background(values,camera,background):
    """Composite explicit linear RGB after packed rasterization, preserving its depth.

    The installed packed rasterizer's background shape assertion discards the camera
    dimension. Transparent-black rasterization plus differentiable alpha composition
    avoids that interface defect while retaining the specified nonblack RGB objective.
    """
    mean,quat,scales,opacity,colour=values
    return rasterize_activated([mean,quat,scales.exp(),opacity.sigmoid(),colour],camera,background)


def rasterize_activated(values,camera,background):
    """Render physical NPZ parameters directly, without an inverse activation round trip."""
    from gsplat import rasterization
    mean,quat,scales,opacity,colour=values
    result,alpha,_=rasterization(mean,quat,scales,opacity,colour,camera[0],camera[1],256,256,
                                near_plane=.001,far_plane=10.,backgrounds=None,render_mode='RGB+ED')
    rgb=result[0,...,:3]
    if background is not None:rgb=rgb+(1-alpha[0])*background[0]
    return rgb,alpha[0,...,0],result[0,...,3]


def fit(request: dict) -> None:
    import torch
    helpers()
    from appearance_gsplat_artifact import write_gsplat_npz_v2,load_gsplat_npz,COLOR_DIRECT_RGB
    extension=backend()
    root=Path(request['observations']);out=Path(request['output']);parameters=request['parameters']
    obs=read_json(root/'observations.json')
    observations_identity=sha256(root/'observations.json')
    from .gaussian_metadata import fit_input_identity
    numerical_input_identity=fit_input_identity(obs)
    rng=np.random.default_rng(parameters['seed']);torch.manual_seed(parameters['seed'])
    bounds=np.asarray(obs['calibrated_bounds_m']);diag=float(np.linalg.norm(bounds[1]-bounds[0]));n=parameters['points']
    initial=rng.uniform(bounds[0],bounds[1],size=(n,3)).astype(np.float32)
    order=np.concatenate([rng.permutation(len(obs['train'])) for _ in range((parameters['updates']+len(obs['train'])-1)//len(obs['train']))])[:parameters['updates']]
    np.save(out/'training-order.npy',order)
    params=[torch.tensor(initial,device='cuda',requires_grad=True),
            torch.tensor(np.tile([1.,0,0,0],(n,1)),dtype=torch.float32,device='cuda',requires_grad=True),
            torch.full((n,3),float(np.log(diag/np.sqrt(n))),device='cuda',requires_grad=True),
            torch.full((n,),float(np.log(.1/.9)),device='cuda',requires_grad=True),
            torch.full((n,3),.3,device='cuda',requires_grad=True)]
    initial_identity=hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in params)).hexdigest()
    optimizer=torch.optim.Adam([{'params':p,'lr':lr} for p,lr in zip(params,[1.6e-4*diag,1e-3,5e-3,5e-2,2.5e-3])])
    background=torch.tensor(srgb_to_linear(np.asarray(obs['background_srgb'])),dtype=torch.float32,device='cuda')[None]
    cameras=[camera_tensors(row) for row in obs['train']]
    targets=[];mattes=[]
    for row in obs['train']:
        rgb=np.asarray(Image.open(root/row['rgb']).convert('RGB'),dtype=np.float32)/255
        alpha=np.asarray(Image.open(root/row['matte_rgba']).convert('RGBA'),dtype=np.float32)[...,3]/255
        targets.append(torch.tensor(srgb_to_linear(rgb),device='cuda',dtype=torch.float32))
        mattes.append(torch.tensor(alpha,device='cuda',dtype=torch.float32))

    def render(values,camera,bg):
        return rasterize_with_background(values,camera,bg)

    losses=[];torch.cuda.synchronize();started=time.monotonic()
    for step,index in enumerate(order,1):
        rgb,alpha,_=render(params,cameras[int(index)],background)
        rgb_loss=torch.nn.functional.l1_loss(rgb.clamp(0,1),targets[int(index)])
        alpha_loss=torch.nn.functional.l1_loss(alpha,mattes[int(index)])
        loss=rgb_loss+.1*alpha_loss
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite Gaussian objective')
        loss.backward();optimizer.step();optimizer.zero_grad(set_to_none=True)
        if step==1 or step%200==0 or step==parameters['updates']:
            if not all(torch.isfinite(p).all() for p in params):raise RuntimeError('Nonfinite Gaussian parameters')
            row={'update':step,'rgb_L1':float(rgb_loss.item()),'alpha_L1':float(alpha_loss.item()),'objective':float(loss.item())}
            losses.append(row);write_json(out/'progress.json',row)
    torch.cuda.synchronize();seconds=time.monotonic()-started
    canonical=[params[0].detach(),torch.nn.functional.normalize(params[1].detach(),dim=-1),
               params[2].detach().exp(),params[3].detach().sigmoid(),params[4].detach()]
    values=[v.cpu().numpy().astype(np.float32) for v in canonical]
    artifact=out/'gaussians.npz'
    digest=write_gsplat_npz_v2(artifact,color_encoding=COLOR_DIRECT_RGB,
             means_splat_m=values[0],quats_wxyz=values[1],
             scales_m=values[2],opacities=values[3],
             sh_coefficients=values[4][:,None,:])
    saved=load_gsplat_npz(artifact,expected_sha256=digest,expected_point_count=n,expected_sh_degree=0)
    restored=[torch.tensor(saved.means_splat_m,device='cuda'),torch.tensor(saved.quats_wxyz,device='cuda'),
              torch.tensor(saved.scales_m,device='cuda'),
              torch.tensor(saved.opacities,device='cuda'),
              torch.tensor(saved.sh_coefficients[:,0,:],device='cuda')]
    with torch.no_grad():
        a=rasterize_activated(canonical,cameras[0],background)[0]
        b=rasterize_activated(restored,cameras[0],background)[0]
        roundtrip=float((a-b).abs().max().item())
        latent_to_export=float((render(params,cameras[0],background)[0]-a).abs().max().item())
    if roundtrip>2e-5:raise RuntimeError(f'Gaussian readback render differs: {roundtrip}')
    del optimizer,params,targets,mattes,canonical
    # Held-out pixels enter only after optimization, artifact export and readback.
    directory=out/'heldout';directory.mkdir();rows=[]
    with torch.no_grad():
        for i,row in enumerate(obs['heldout']):
            rgb,alpha,depth=rasterize_activated(restored,camera_tensors(row),background)
            rgba=np.asarray(Image.open(root/row['rgba']).convert('RGBA'),dtype=np.float64)/255
            gt=rgba[...,:3]*rgba[...,3:]+np.asarray(obs['background_srgb'])*(1-rgba[...,3:])
            pred=linear_to_srgb(rgb.clamp(0,1).cpu().numpy());aq=alpha.cpu().numpy();z=depth.cpu().numpy()
            Image.fromarray(np.rint(pred*255).astype(np.uint8)).save(directory/f'{i:03d}.png')
            np.savez_compressed(directory/f'{i:03d}-geometry.npz',alpha=aq,depth_camera_z_m=z)
            mask=rgba[...,3]>.5;pm=aq>.5;union=mask|pm
            squared=(pred-gt)**2;mse=float(squared.mean());fg=float(squared[mask].mean())
            rows.append({'view':i,'full_psnr':float(-10*np.log10(max(mse,1e-15))),
                         'foreground_psnr':float(-10*np.log10(max(fg,1e-15))),
                         'alpha_IoU_0p5':float((mask&pm).sum()/max(1,union.sum())),
                         'outside_alpha_fraction':float(aq[~mask].sum()/max(1e-12,aq.sum()))})
    report={'status':'PASS','scheme':obs['scheme'],'source_kind':obs['kind'],'source_mesh_sha256':obs.get('mesh_sha256'),
            'observations_sha256':observations_identity,
            'fit_input_sha256':numerical_input_identity,
            'points':n,'updates':parameters['updates'],'seed':parameters['seed'],'training_frames':len(obs['train']),
            'heldout_views':len(rows),'initial_numeric_identity':initial_identity,'training_order_sha256':sha256(out/'training-order.npy'),
            'initialization':'Seeded metric bounding volume; neutral colour; source geometry surface and depth excluded',
            'training_auxiliary_inputs':obs['auxiliary_input'],'artifact_sha256':digest,'colour_encoding':COLOR_DIRECT_RGB,
            'roundtrip_render_max_difference':roundtrip,'training_seconds':seconds,
            'roundtrip_scope':'Canonical activated export parameters versus reloaded NPZ; same physical-parameter rasterizer',
            'latent_to_export_render_max_difference':latent_to_export,
            'peak_allocated_mib':torch.cuda.max_memory_allocated()/1024**2,'extension':extension,'runtime':runtime_identity(),
            'losses':losses,'views':rows,'means_bounds_m':[saved.means_splat_m.min(axis=0).tolist(),saved.means_splat_m.max(axis=0).tolist()],
            'mean_foreground_psnr':float(np.mean([r['foreground_psnr'] for r in rows])),
            'mean_full_psnr':float(np.mean([r['full_psnr'] for r in rows])),
            'mean_alpha_IoU_0p5':float(np.mean([r['alpha_IoU_0p5'] for r in rows])),
            'meaning':'Actual bounded known-camera reference fit; metrics describe one asset/seed, not model-generated video efficacy'}
    write_json(out/'fit.json',report)
    print(json.dumps({'status':'PASS','scheme':obs['scheme'],'seconds':seconds}),flush=True)


def scene(request: dict) -> None:
    helpers();backend()
    from appearance_manifest import AppearanceAssetManifest
    from appearance_renderer import FrameStamp,PhysicsSnapshot,AppearanceInstancePose,CameraSpec
    from gsplat_renderer import GsplatAppearanceRenderer
    root=Path(request['scene']);out=Path(request['output']);binding=request['appearance']
    fit=read_json(root/'appearance/fit.json')
    manifest=AppearanceAssetManifest(1,binding['slot'],'gaussian_splat',binding['artifact'],binding['artifact_sha256'],
              'controlled_reference_video_fit',fit['runtime']['versions']['gsplat'],sha256(out/'request.json'),
              'self_authored_procedural_reference','project_owned_private_research','HOLD/private',binding['point_count'],0,
              'gsplat_npz_v2','m',tuple(map(tuple,np.eye(4))),'mujoco_opengl_c2w',sha256(root/'appearance/fit.json'),
              'PASS',(),sha256(root/'appearance/fit.json'))
    renderer=GsplatAppearanceRenderer(lambda uri:root/uri)
    rows=[]
    for i,row in enumerate(request['samples']):
        sample=int(row['prefix'].split('_',1)[0])
        stamp=FrameStamp(0,0,'physics_diagnostic_'+str(sample),0,0,16*sample,float(row['time_s']),
                         'post_reset' if sample==0 else 'post_physics_substep')
        pose=AppearanceInstancePose(binding['slot'],binding['slot'],tuple(map(tuple,row['T_world_body'])))
        snapshot=PhysicsSnapshot(stamp,tuple(row['qpos']),tuple(row['qvel']),(pose,),(),0.,())
        camera=CameraSpec(stamp,'main' if row['camera']=='agentview' else 'wrist',row['camera'],256,256,row['fovy'],.001,10.,
                          tuple(map(tuple,row['T_world_camera'])),'mujoco_opengl_c2w','top_left_hwc_uint8')
        value=renderer.render(snapshot,camera,manifest)
        background=np.asarray(Image.open(out/(row['prefix']+'-background.png')),dtype=np.float64)/255
        z=np.load(out/(row['prefix']+'-background-depth.npy'))
        visible=(value.alpha>1e-5)&(value.depth_m<z)
        alpha=value.alpha*visible
        linear=srgb_to_linear(background)*(1-alpha[...,None])+(value.rgb.astype(float)/255)*visible[...,None]
        image=np.rint(linear_to_srgb(linear)*255).astype(np.uint8)
        Image.fromarray(image).save(out/(row['prefix']+'-gaussian.png'))
        np.savez_compressed(out/(row['prefix']+'-gaussian-geometry.npz'),alpha=value.alpha,
                            depth_camera_z_m=value.depth_m,visible=visible)
        rows.append({'prefix':row['prefix'],'visible_pixels':int(visible.sum()),'alpha_pixels':int((value.alpha>1e-5).sum()),
                     'body_transform':row['T_world_body'],'camera_transform':row['T_world_camera']})
    if not any(row['visible_pixels'] for row in rows):raise RuntimeError('Gaussian attachment never appears in a task camera')
    write_json(out/'report.json',{'status':'PASS','samples':rows,'renderer':'GsplatAppearanceRenderer',
                                'colour_compositing':'Declared direct linear RGB, camera-z occlusion, linear-to-sRGB final PNG',
                                'depth_role':'Expected Gaussian camera-z appearance depth; MuJoCo remains physical authority'})


def fit_generated(request: dict) -> None:
    from .generated_nodes import generated_document
    obs=generated_document(Path(request['observations'])/'observations.json')
    fit(request)
    path=Path(request['output'])/'fit.json'
    record=read_json(path)
    record['reference_geometry_sha256']=record.pop('source_mesh_sha256')
    record.update(representation_scope='generated_video_reconstruction_diagnostic',
                  pose_role=obs['pose_role'],source_model=obs['source_model'],
                  training_mask_source=obs['segmentation'],
                  calibration_assistance=obs['auxiliary_input'],
                  meaning='Generated observations fitted with explicit camera assumptions, segmentation and reference-scale assistance; scene binding and downstream training use require separate admission')
    write_json(path,record)


def serve():
    import gc
    import traceback
    for line in sys.stdin:
        message = json.loads(line); started = time.monotonic()
        response = {'status': 'PASS'}
        try:
            handler = {'fit': fit, 'fit_generated': fit_generated}[message['mode']]
            handler(read_json(Path(message['request'])))
        except Exception as exc:
            response.update(status='FAILED', error_type=type(exc).__name__, error=str(exc),
                            traceback=traceback.format_exc())
        try:
            gc.collect()
            if 'torch' in sys.modules and sys.modules['torch'].cuda.is_initialized():
                torch = sys.modules['torch']; torch.cuda.synchronize(); torch.cuda.empty_cache()
                response['memory_after'] = {'allocated_bytes': torch.cuda.memory_allocated(),
                                            'reserved_bytes': torch.cuda.memory_reserved()}
        except Exception as exc:
            response.update(status='FAILED', error_type=type(exc).__name__, error=str(exc))
        response['operation_s'] = time.monotonic() - started
        write_json(Path(message['receipt']), response)


if __name__=='__main__':
    if sys.argv[1]=='identity':print(json.dumps(runtime_identity()))
    elif sys.argv[1]=='fit':fit(read_json(Path(sys.argv[2])))
    elif sys.argv[1]=='fit_generated':fit_generated(read_json(Path(sys.argv[2])))
    elif sys.argv[1]=='scene':scene(read_json(Path(sys.argv[2])))
    elif sys.argv[1]=='serve':serve()
    else:raise SystemExit('Unknown Gaussian worker mode')
