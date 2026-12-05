"""Calibrated video boundaries use real FFmpeg and geometry; CUDA fits have run receipts."""
import json
import os
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image
import pytest

from workflow.engine import Artifact,Context,WorkflowError,sha256,write_json
from workflow.gaussian_nodes import import_video,source_document,fit_parameters,attach_gaussian,helpers
from workflow.gaussian_worker import srgb_to_linear,linear_to_srgb


@pytest.fixture
def calibrated(tmp_path):
    binary=os.environ.get('GEN2SIM_TEST_FFMPEG')
    if not binary or not Path(binary).is_file():pytest.skip('Real FFmpeg path required in GEN2SIM_TEST_FFMPEG')
    root=tmp_path/'source';root.mkdir()
    for i in range(3):
        rgba=np.zeros((256,256,4),dtype=np.uint8);rgba[80:170,100:150]=[40,90,180,255]
        Image.fromarray(rgba).save(root/f'{i:03d}.png')
    result=subprocess.run([binary,'-y','-loglevel','error','-framerate','8','-i',str(root/'%03d.png'),
                          '-frames:v','2','-pix_fmt','yuv420p',str(root/'clip.mp4')],capture_output=True,timeout=30)
    assert result.returncode==0,result.stderr
    def row(i):
        pose=np.eye(4);pose[0,3]=i*.1;pose[2,3]=.5
        return {'index':i,'time_s':i/8,'T_world_camera':pose.tolist(),
                'K':[[300,0,128],[0,300,128],[0,0,1]],'matte_rgba':f'{i:03d}.png'}
    held=row(2);held.update(index=0,rgba='002.png');held.pop('matte_rgba')
    document={'schema':'gen2sim_calibrated_video_source_v1','units':'m','frame':'asset local, +Z up',
              'allowed_uses':['physics_diagnostic'],'camera_frame':'OpenGL c2w, +X right, +Y up, -Z forward',
              'video':'clip.mp4','frames':2,'fps':8,'width':256,'height':256,
              'calibrated_bounds_m':[[-.05,-.05,0],[.05,.05,.1]],'train':[row(0),row(1)],'heldout':[held],
              'files':{p.name:{'bytes':p.stat().st_size,'sha256':sha256(p)} for p in root.iterdir()}}
    write_json(root/'source.json',document)
    return root,binary


def test_gaussian_worker_inherits_reserved_gpu_affinity(monkeypatch):
    from workflow.gaussian_nodes import worker_environment
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','1')
    assert worker_environment()['CUDA_VISIBLE_DEVICES']=='1'
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES')
    assert worker_environment()['CUDA_VISIBLE_DEVICES']=='0'


def test_actual_video_decode_preserves_index_and_count(calibrated,tmp_path):
    """Read actual MP4 RGB rather than treating the alpha-reference PNG as the input video.

    FFmpeg decodes all frames so a longer or shorter clip fails the calibration count;
    each returned RGB path and timestamp retains the corresponding frame index.
    """
    root,binary=calibrated;output=tmp_path/'decoded';output.mkdir()
    value=import_video({'source':str(root/'source.json'),'ffmpeg':binary},{},Context(tmp_path,output,'physics_diagnostic'))
    document=json.loads((value.root/'observations.json').read_text())
    assert len(document['decoded_files'])==2
    assert document['train'][1]['rgb']=='decoded/001.png'
    np.testing.assert_allclose(document['decoded_pts_s'],[0,.125])
    assert Image.open(output/'decoded/000.png').mode=='RGB'


def test_heldout_pose_overlap_fails(calibrated):
    """A frame in the held-out split must not reuse a training camera pose.

    Testing source pose identity catches leakage before any fit or view scoring.
    """
    root,_=calibrated;document=json.loads((root/'source.json').read_text())
    document['heldout'][0]['T_world_camera']=document['train'][0]['T_world_camera']
    write_json(root/'source.json',document)
    with pytest.raises(WorkflowError,match='overlaps'):source_document(root/'source.json')


def test_wrong_timestamp_or_changed_source_fails(calibrated):
    """Video time and byte identity are validated at the input boundary.

    A camera row shifted one frame is a different observation even with valid matrices.
    """
    root,_=calibrated;document=json.loads((root/'source.json').read_text())
    document['train'][1]['time_s']=0
    write_json(root/'source.json',document)
    with pytest.raises(WorkflowError,match='Frame time'):source_document(root/'source.json')
    (root/'clip.mp4').write_bytes(b'changed')
    with pytest.raises(WorkflowError,match='identity differs'):source_document(root/'source.json')


def test_linear_colour_contract_roundtrip():
    """The artifact stores literal linear RGB; encoded video pixels require one transfer.

    Mid-grey distinguishes a real transfer from the common accidental identity mapping.
    """
    x=np.linspace(0,1,256)
    np.testing.assert_allclose(linear_to_srgb(srgb_to_linear(x)),x,atol=1e-12)
    assert .21<srgb_to_linear(.5)<.22


@pytest.mark.parametrize('key,value',[('points',True),('points',20001),('updates',0),('seed',-1)])
def test_fit_budget_parameters_fail(key,value):
    """Reject unbounded or boolean budgets before launching an actual GPU worker."""
    parameters={'python':'existing/python','points':4000,'updates':1600,'seed':7};parameters[key]=value
    with pytest.raises(WorkflowError):fit_parameters(parameters)


def test_gaussian_attachment_bakes_only_shared_geometry_transform(tmp_path):
    """A real saved Gaussian uses the mesh slot's scale, rotation and translation.

    The original scene bytes stay identical while activated Gaussian scales and means
    change together; source identity prevents attaching an unrelated reconstructed object.
    """
    helpers()
    from appearance_gsplat_artifact import write_gsplat_npz_v2,load_gsplat_npz,COLOR_DIRECT_RGB
    root=tmp_path/'bundle';root.mkdir()
    for name in ('scene.xml','state.npz','bank.npy','task.bddl'):(root/name).write_bytes(b'unchanged physical source')
    rotation=np.array([[1,0,0],[0,0,-1],[0,1,0.]])
    binding={'slot':'slot','body':'slot_main','source_mesh':{'identity':{'sha256':'a'*64}},
             'R_body_asset':rotation.tolist(),'fit_scale':2.,'translation_body_m':[.1,.2,.3]}
    document={'schema':'gen2sim_scene_bundle_v1','units':'m','frame':'MuJoCo world, +Z up',
              'allowed_uses':['physics_diagnostic'],'mjcf':'scene.xml','initial_state':'state.npz',
              'initial_bank_state':'bank.npy','bddl':'task.bddl','asset_bindings':[binding],
              'files':{p.name:{'bytes':p.stat().st_size,'sha256':sha256(p)} for p in root.iterdir()}}
    write_json(root/'bundle.json',document)
    gaussian=tmp_path/'gaussian';gaussian.mkdir()
    means=np.array([[0,.01,.02],[.01,0,.03]],dtype=np.float32)
    digest=write_gsplat_npz_v2(gaussian/'gaussians.npz',color_encoding=COLOR_DIRECT_RGB,
            means_splat_m=means,quats_wxyz=np.array([[1,0,0,0],[1,0,0,0]],dtype=np.float32),
            scales_m=np.full((2,3),.001,dtype=np.float32),opacities=np.full(2,.5,dtype=np.float32),
            sh_coefficients=np.full((2,1,3),.2,dtype=np.float32))
    write_json(gaussian/'fit.json',{'status':'PASS','source_mesh_sha256':'a'*64,'artifact_sha256':digest,'scheme':'test'})
    output=tmp_path/'attached';output.mkdir()
    allowed=('physics_diagnostic',)
    value=attach_gaussian({'slot':'slot'},{'bundle':Artifact('SceneBundle',root,allowed),
                          'gaussian':Artifact('GaussianAsset',gaussian,allowed)},Context(tmp_path,output,'physics_diagnostic'))
    record=json.loads((value.root/'bundle.json').read_text())
    saved=load_gsplat_npz(value.root/'appearance/gaussians.npz',expected_sha256=record['gaussian_appearance']['artifact_sha256'])
    np.testing.assert_allclose(saved.means_splat_m,(means*2)@rotation.T+[.1,.2,.3],atol=1e-8)
    np.testing.assert_allclose(saved.scales_m,.002,atol=1e-9)
    for name in document['files']:assert (value.root/name).read_bytes()==(root/name).read_bytes()


def test_real_gpu_nonblack_background_and_gradients():
    """A real packed RGB+ED render retains the specified nonblack training objective.

    Alpha composition must agree with a transparent render and preserve finite
    gradients. The actual GPU path exercises the installed gsplat shape boundary.
    """
    torch=pytest.importorskip('torch');pytest.importorskip('gsplat')
    if not torch.cuda.is_available():pytest.skip('Actual CUDA gsplat required')
    from workflow.gaussian_worker import backend,rasterize_with_background
    backend()
    params=[torch.tensor([[0.,0.,.5]],device='cuda',requires_grad=True),
            torch.tensor([[1.,0,0,0]],device='cuda',requires_grad=True),
            torch.full((1,3),-3.5,device='cuda',requires_grad=True),
            torch.zeros(1,device='cuda',requires_grad=True),
            torch.tensor([[.2,.3,.4]],device='cuda',requires_grad=True)]
    camera=(torch.eye(4,device='cuda')[None],torch.tensor([[[300.,0,128],[0,300,128],[0,0,1]]],device='cuda'))
    black,alpha,z=rasterize_with_background(params,camera,None)
    bg=torch.tensor([[.7,.8,.9]],device='cuda')
    mixed,alpha2,z2=rasterize_with_background(params,camera,bg)
    torch.testing.assert_close(mixed,black+(1-alpha[...,None])*bg[0])
    torch.testing.assert_close(alpha,alpha2);torch.testing.assert_close(z,z2)
    mixed.mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
