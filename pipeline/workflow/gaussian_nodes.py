"""Calibrated video and Gaussian appearance nodes, with isolated GPU workers."""
from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from .engine import Artifact, Context, NodeType, WorkflowError, member, read_json, sha256, write_json


def helpers() -> None:
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    import _modpath
    _modpath.setup()


def fields(value: dict, required: set[str]) -> None:
    if set(value) != required:
        raise WorkflowError(f'Parameter fields must be {sorted(required)}')


def source_document(path: Path, use: str | None = None) -> dict:
    import numpy as np
    document=read_json(path)
    if (document.get('schema')!='gen2sim_calibrated_video_source_v1' or document.get('units')!='m'
            or document.get('frame')!='asset local, +Z up'
            or document.get('camera_frame')!='OpenGL c2w, +X right, +Y up, -Z forward'):
        raise WorkflowError('Expected calibrated metre OpenGL video source')
    if use is not None and use not in document.get('allowed_uses',[]):
        raise WorkflowError(f'Source use is not admitted: {use}')
    from .gaussian_metadata import check_observation_properties
    check_observation_properties(document)
    for name,identity in document['files'].items():
        p=member(path.parent,name)
        if not p.is_file() or p.stat().st_size!=identity['bytes'] or sha256(p)!=identity['sha256']:
            raise WorkflowError(f'Video member identity differs: {name}')
    if document['video'] not in document['files']:
        raise WorkflowError('Video reference is unbound')
    if type(document['frames']) is not int or not 2<=document['frames']<=120 or len(document['train'])!=document['frames']:
        raise WorkflowError('Supported training clip requires 2..120 calibrated frames')
    if not 0<float(document['fps'])<=120 or document['width']!=256 or document['height']!=256:
        raise WorkflowError('This bounded route supports256px and finite positive fps')
    bounds=np.asarray(document['calibrated_bounds_m'],dtype=float)
    if bounds.shape!=(2,3) or not np.isfinite(bounds).all() or np.any(bounds[1]<=bounds[0]):
        raise WorkflowError('Calibrated bounding volume must have positive metre extents')
    cameras={}
    for split,key in (('train','matte_rgba'),('heldout','rgba')):
        cameras[split]=[]
        if not document[split]:raise WorkflowError('Both training and held-out cameras are required')
        for i,row in enumerate(document[split]):
            if row['index']!=i or row[key] not in document['files']:
                raise WorkflowError('Frame index or image reference is unbound')
            pose=np.asarray(row['T_world_camera'],dtype=float);K=np.asarray(row['K'],dtype=float)
            if (pose.shape!=(4,4) or not np.isfinite(pose).all()
                    or not np.allclose(pose[3],[0,0,0,1],atol=1e-6,rtol=0)
                    or not np.allclose(pose[:3,:3].T@pose[:3,:3],np.eye(3),atol=2e-6,rtol=0)
                    or abs(np.linalg.det(pose[:3,:3])-1)>2e-6):
                raise WorkflowError('Camera pose must be a proper rigid OpenGL c2w transform')
            if (K.shape!=(3,3) or not np.isfinite(K).all() or K[0,0]<=0 or K[1,1]<=0
                    or not np.allclose(K,[[K[0,0],0,K[0,2]],[0,K[1,1],K[1,2]],[0,0,1]],atol=1e-8,rtol=0)):
                raise WorkflowError('Camera K must be a canonical zero-skew pinhole matrix')
            if split=='train' and abs(row['time_s']-i/document['fps'])>1e-8:
                raise WorkflowError('Frame time differs from its actual video index/fps')
            cameras[split].append(pose)
    for a in cameras['train']:
        if any(np.allclose(a,b,atol=1e-6,rtol=0) for b in cameras['heldout']):
            raise WorkflowError('Held-out camera overlaps a training camera')
    return document


def video_parameters(value: dict) -> None:
    fields(value,{'source','ffmpeg'})
    if any(not isinstance(v,str) or not v for v in value.values()):
        raise WorkflowError('source and ffmpeg must be nonempty path strings')


def video_identity(parameters: dict, base: Path) -> object:
    path=(base/parameters['source']).resolve()
    document=source_document(path)
    return {'source':sha256(path),'files':document['files'],'ffmpeg':sha256(Path(parameters['ffmpeg']))}


def import_video(parameters: dict, inputs: dict[str, Artifact], context: Context) -> Artifact:
    from PIL import Image
    path=(context.base/parameters['source']).resolve()
    document=source_document(path,context.use)
    for name in document['files']:
        target=member(context.output,name);target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(member(path.parent,name),target)
    decoded=context.output/'decoded';decoded.mkdir()
    with (context.output/'decode.stderr').open('wb') as log:
        result=subprocess.run([parameters['ffmpeg'],'-hide_banner','-loglevel','info','-i',
                               str(member(context.output,document['video'])),'-map','0:v:0','-vsync','0',
                               '-vf','showinfo','-start_number','0',str(decoded/'%03d.png')],stdout=subprocess.DEVNULL,stderr=log,timeout=60)
    if result.returncode:raise WorkflowError('Actual video decode failed; see decode.stderr')
    images=sorted(decoded.glob('*.png'))
    if len(images)!=document['frames']:raise WorkflowError('Decoded frame count differs from calibration')
    pts=[(int(index),float(value)) for index,value in re.findall(r'n:\s*(\d+).*?pts_time:([\deE.+-]+)',
                                                              (context.output/'decode.stderr').read_text())]
    if len(pts)!=len(images) or any(index!=i or abs(value-i/document['fps'])>1e-5 for i,(index,value) in enumerate(pts)):
        raise WorkflowError('Actual decoded frame PTS differs from calibrated video time')
    for i,p in enumerate(images):
        with Image.open(p) as image:
            if image.size!=(document['width'],document['height']) or image.mode!='RGB':
                raise WorkflowError('Decoded video shape/colour differs')
        document['train'][i]['rgb']=p.relative_to(context.output).as_posix()
    for split,key in (('train','matte_rgba'),('heldout','rgba')):
        for row in document[split]:
            with Image.open(member(context.output,row[key])) as image:
                if image.mode!='RGBA' or image.size!=(256,256) or not image.getchannel('A').getbbox():
                    raise WorkflowError('Native matte/reference must be nonempty calibrated256px RGBA')
    # Blender stores float32 poses; canonicalize only admitted sub-micro rotation noise.
    import numpy as np
    correction=0.
    for row in document['train']+document['heldout']:
        pose=np.asarray(row['T_world_camera'],dtype=float)
        u,_,vt=np.linalg.svd(pose[:3,:3]);rotation=u@vt
        correction=max(correction,float(np.max(np.abs(rotation-pose[:3,:3]))))
        row['source_T_world_camera']=row['T_world_camera']
        pose[:3,:3]=rotation;row['T_world_camera']=pose.tolist()
    document=dict(document,schema='gen2sim_calibrated_observations_v1',
                  rgb_source='Actual MP4 decoded frames; provided native RGBA supplies alpha only',
                  camera_rotation_quantization_max_correction=correction,
                  decoded_pts_s=[value for _,value in pts],
                  decoded_files={p.relative_to(context.output).as_posix():{'bytes':p.stat().st_size,'sha256':sha256(p)} for p in images})
    write_json(context.output/'observations.json',document)
    return Artifact('CalibratedObservations',context.output,tuple(document['allowed_uses']))


def fit_parameters(value: dict) -> None:
    fields(value,{'python','points','updates','seed'})
    if not isinstance(value['python'],str) or not value['python']:
        raise WorkflowError('Explicit installed GPU Python runtime required')
    for name,low,high in (('points',256,20000),('updates',16,5000),('seed',0,2**31-1)):
        if type(value[name]) is not int or not low<=value[name]<=high:
            raise WorkflowError(f'{name} must be an integer in {low}..{high}')


def worker_environment() -> dict:
    return dict(os.environ,PYTHONPATH=str(Path(__file__).resolve().parents[1]),
                PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES','0'),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')


def gpu_identity(parameters: dict, base: Path) -> object:
    result=subprocess.run([parameters['python'],'-B','-m','workflow.gaussian_worker','identity'],
                          env=worker_environment(),capture_output=True,text=True,timeout=45)
    if result.returncode:raise WorkflowError('GPU runtime identity probe failed: '+result.stderr[-1000:])
    import json
    return json.loads(result.stdout)


def run_worker(python: str, mode: str, request: dict, output: Path, timeout: int) -> None:
    from .gaussian_pool import ACTIVE
    pool = ACTIVE.get()
    if pool is not None and mode in ('fit', 'fit_generated'):
        pool.fit(python, mode, request, output, worker_environment(), timeout)
        return
    write_json(output/'request.json',request)
    with (output/'worker.stdout').open('wb') as out,(output/'worker.stderr').open('wb') as err:
        result=subprocess.run([python,'-B','-m','workflow.gaussian_worker',mode,str(output/'request.json')],
                              env=worker_environment(),stdout=out,stderr=err,timeout=timeout)
    if result.returncode:
        raise WorkflowError('Gaussian worker failed: '+(output/'worker.stderr').read_text()[-1800:])


def fit_gaussian(parameters: dict, inputs: dict[str, Artifact], context: Context) -> Artifact:
    source=inputs['observations']
    from .gaussian_metadata import check_observation_properties
    check_observation_properties(read_json(source.root/'observations.json'))
    run_worker(parameters['python'],'fit',{'observations':str(source.root),'output':str(context.output),
                                          'parameters':parameters},context.output,600)
    record=read_json(context.output/'fit.json')
    if record['status']!='PASS':raise WorkflowError('Gaussian fit contract failed')
    from .gaussian_metadata import write_gaussian_card
    write_gaussian_card(source.root,context.output,record)
    return Artifact('GaussianAsset',context.output,source.allowed_uses)


def attach_parameters(value: dict) -> None:
    fields(value,{'slot'})
    if not isinstance(value['slot'],str) or not value['slot']:raise WorkflowError('Explicit slot required')


def attach_gaussian(parameters: dict, inputs: dict[str, Artifact], context: Context) -> Artifact:
    import numpy as np
    from .nodes import _bundle
    helpers()
    from appearance_gsplat_artifact import load_gsplat_npz, write_gsplat_npz_v2, COLOR_DIRECT_RGB
    from gsplat_renderer import place_gaussians
    source,gaussian=inputs['bundle'],inputs['gaussian']
    document=_bundle(source,context.use)
    bindings=[b for b in document.get('asset_bindings',[]) if b['slot']==parameters['slot']]
    if len(bindings)!=1 or document.get('gaussian_appearance'):
        raise WorkflowError('One mesh binding and one Gaussian attachment are supported')
    binding=bindings[0];fit=read_json(gaussian.root/'fit.json')
    from .asset_observation_nodes import source_identity
    if fit['source_mesh_sha256']!=source_identity({'source':binding['source_mesh']}):
        raise WorkflowError('Gaussian source geometry differs from the slot binding')
    raw=load_gsplat_npz(gaussian.root/'gaussians.npz',expected_sha256=fit['artifact_sha256'])
    if raw.color_encoding!=COLOR_DIRECT_RGB or raw.sh_degree!=0:
        raise WorkflowError('This Gaussian route requires declared degree-0 direct linear RGB')
    for name in document['files']:
        target=member(context.output,name);target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(member(source.root,name),target)
    directory=context.output/'appearance';directory.mkdir()
    transform=np.eye(4);transform[:3,:3]=np.asarray(binding['R_body_asset'])*binding['fit_scale']
    transform[:3,3]=binding['translation_body_m']
    means,quats,scale=place_gaussians(raw.means_splat_m,raw.quats_wxyz,transform)
    digest=write_gsplat_npz_v2(directory/'gaussians.npz',color_encoding=COLOR_DIRECT_RGB,
             means_splat_m=means,quats_wxyz=quats,scales_m=(raw.scales_m*scale).astype(np.float32),
             opacities=raw.opacities,sh_coefficients=raw.sh_coefficients)
    shutil.copyfile(gaussian.root/'fit.json',directory/'fit.json')
    document=dict(document,gaussian_appearance={'slot':binding['slot'],'body':binding['body'],
                    'artifact':'appearance/gaussians.npz','artifact_sha256':digest,'point_count':raw.point_count,
                    'source_gaussian_sha256':raw.sha256,'fit_scheme':fit['scheme'],
                    'frame':'bound body local; scale/rotation/translation baked into Gaussian arrays',
                    'colour':'direct_linear_rgb; final scene preview uses explicit linear-to-sRGB conversion'},
                  allowed_uses=[u for u in source.allowed_uses if u in gaussian.allowed_uses])
    from .gaussian_metadata import preserve_attached_provenance
    preserve_attached_provenance(gaussian.root,context.output,document)
    from .asset_metadata import refresh_bound_gaussian
    refresh_bound_gaussian(context.output,document)
    document['files']={p.relative_to(context.output).as_posix():{'bytes':p.stat().st_size,'sha256':sha256(p)}
                       for p in context.output.rglob('*') if p.is_file() and p.name!='bundle.json'}
    write_json(context.output/'bundle.json',document)
    return Artifact('SceneBundle',context.output,tuple(document['allowed_uses']))


def render_parameters(value: dict) -> None:
    fields(value,{'python'})
    if not isinstance(value['python'],str) or not value['python']:raise WorkflowError('Explicit GPU Python required')


def check_gaussian_scene(parameters: dict, inputs: dict[str, Artifact], context: Context) -> Artifact:
    import mujoco
    import numpy as np
    from PIL import Image
    from .nodes import _bundle
    artifact=inputs['bundle'];document=_bundle(artifact,context.use)
    if not document.get('gaussian_appearance'):raise WorkflowError('Scene has no Gaussian attachment')
    if mujoco.__version__!=document['source_runtime']['mujoco']:raise WorkflowError('MuJoCo runtime differs')
    model=mujoco.MjModel.from_xml_path(str(member(artifact.root,document['mjcf'])))
    data=mujoco.MjData(model)
    with np.load(member(artifact.root,document['initial_state']),allow_pickle=False) as state:
        mujoco.mj_setState(model,data,state['integration'],mujoco.mjtState.mjSTATE_INTEGRATION)
    mujoco.mj_forward(model,data)
    binding=document['gaussian_appearance'];body=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,binding['body'])
    visual=[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,name)
            for b in document['asset_bindings'] if b['slot']==binding['slot'] for name in b['visual_geoms']]
    option=mujoco.MjvOption();option.geomgroup[0]=0
    rows=[]
    original_mass=model.body_mass.copy();original_friction=model.geom_friction.copy()
    with mujoco.Renderer(model,height=256,width=256) as renderer:
        for sample in range(2):
            if sample:
                for _ in range(16):mujoco.mj_step(model,data)
            for camera in ('agentview','robot0_eye_in_hand'):
                cid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_CAMERA,camera)
                prefix=f'{sample}_{camera}'
                renderer.update_scene(data,camera=camera,scene_option=option)
                Image.fromarray(renderer.render()).save(context.output/(prefix+'-native.png'))
                saved=model.geom_rgba[visual,3].copy();model.geom_rgba[visual,3]=0
                try:
                    renderer.update_scene(data,camera=camera,scene_option=option)
                    Image.fromarray(renderer.render()).save(context.output/(prefix+'-background.png'))
                    renderer.enable_depth_rendering()
                    np.save(context.output/(prefix+'-background-depth.npy'),renderer.render())
                    renderer.disable_depth_rendering()
                finally:model.geom_rgba[visual,3]=saved
                T=np.eye(4);T[:3,:3]=data.cam_xmat[cid].reshape(3,3);T[:3,3]=data.cam_xpos[cid]
                B=np.eye(4);B[:3,:3]=data.xmat[body].reshape(3,3);B[:3,3]=data.xpos[body]
                rows.append({'prefix':prefix,'camera':camera,'fovy':float(model.cam_fovy[cid]),
                             'T_world_camera':T.tolist(),'T_world_body':B.tolist(),
                             'time_s':float(data.time),'qpos':data.qpos.tolist(),'qvel':data.qvel.tolist()})
    if not np.array_equal(original_mass,model.body_mass) or not np.array_equal(original_friction,model.geom_friction):
        raise WorkflowError('Appearance capture changed physics properties')
    run_worker(parameters['python'],'scene',{'scene':str(artifact.root),'output':str(context.output),
                                           'appearance':binding,'samples':rows},context.output,180)
    report=read_json(context.output/'report.json')
    report.update(physics_properties_unchanged=True,scope='Two actual physics snapshots, two cameras; separate from native LIBERO transition batch')
    write_json(context.output/'report.json',report)
    return Artifact('AppearanceReport',context.output,artifact.allowed_uses)


def gaussian_registry() -> dict[str, NodeType]:
    return {
        'import_video':NodeType({},'CalibratedObservations',import_video,video_parameters,video_identity),
        'fit_gaussian':NodeType({'observations':'CalibratedObservations'},'GaussianAsset',fit_gaussian,fit_parameters,gpu_identity),
        'attach_gaussian':NodeType({'bundle':'SceneBundle','gaussian':'GaussianAsset'},'SceneBundle',attach_gaussian,attach_parameters),
        'check_gaussian_scene':NodeType({'bundle':'SceneBundle'},'AppearanceReport',check_gaussian_scene,render_parameters,gpu_identity,cacheable=False),
    }
