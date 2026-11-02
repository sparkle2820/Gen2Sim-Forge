"""Encode known-camera observations as real video and decode the fitting pixels."""
from __future__ import annotations
import copy
import math
from pathlib import Path
import shutil
import subprocess
import tempfile

from .engine import Artifact,Context,NodeType,WorkflowError,member,read_json,sha256,write_json


def parameters(p):
    if set(p)!={'ffmpeg','fps'}or not isinstance(p['ffmpeg'],str)or not p['ffmpeg']:
        raise WorkflowError('Controlled video requires installed ffmpeg and fps')
    if type(p['fps'])not in(int,float)or not math.isfinite(p['fps'])or not 0<p['fps']<=120:
        raise WorkflowError('Video fps must be finite and positive, at most120')


def identity(p,base):return {'ffmpeg_sha256':sha256(Path(p['ffmpeg']))}


def materialize(p,inputs,context):
    from PIL import Image
    import numpy as np
    from .gaussian_nodes import import_video
    source=inputs['observations'];d=copy.deepcopy(read_json(source.root/'observations.json'))
    if d.get('schema')!='gen2sim_calibrated_observations_v1'or not 2<=len(d['train'])<=120:
        raise WorkflowError('Expected2..120 calibrated observation frames')
    with tempfile.TemporaryDirectory(prefix='encode-',dir=context.output)as temporary:
        stage=Path(temporary);sequence=stage/'sequence';sequence.mkdir()
        for i,row in enumerate(d['train']):
            if row['index']!=i:raise WorkflowError('Video frames must have contiguous original indices')
            shutil.copyfile(member(source.root,row['rgb']),sequence/f'{i:03d}.png')
            row['time_s']=i/p['fps']
        for name in d['files']:
            src=member(source.root,name)
            if sha256(src)!=d['files'][name]['sha256']:raise WorkflowError('Source observation file differs')
            dest=member(stage,name);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dest)
        commands=[('controlled.mp4',['-c:v','libx264rgb','-crf','0','-preset','ultrafast','-pix_fmt','rgb24']),
                  ('preview.mp4',['-c:v','libx264','-crf','18','-preset','fast','-pix_fmt','yuv420p'])]
        for name,codec in commands:
            result=subprocess.run([p['ffmpeg'],'-y','-hide_banner','-loglevel','error','-framerate',str(p['fps']),
                '-i',str(sequence/'%03d.png'),'-frames:v',str(len(d['train'])),*codec,'-movflags','+faststart',str(stage/name)],
                capture_output=True,text=True,timeout=90)
            if result.returncode:raise WorkflowError('Controlled video encoding failed: '+result.stderr[-1000:])
            d['files'][name]={'bytes':(stage/name).stat().st_size,'sha256':sha256(stage/name)}
        d.update(schema='gen2sim_calibrated_video_source_v1',video='controlled.mp4',preview='preview.mp4',
            fps=p['fps'],frames=len(d['train']),width=256,height=256,
            camera_frame='OpenGL c2w, +X right, +Y up, -Z forward',
            video_role='Static generated asset with known controlled camera motion; synthetic timeline, not a robot episode or video-generator result')
        write_json(stage/'source.json',d)
        result=import_video({'source':str(stage/'source.json'),'ffmpeg':p['ffmpeg']},{},context)
    decoded=read_json(context.output/'observations.json');maximum=0
    for original,current in zip(read_json(source.root/'observations.json')['train'],decoded['train']):
        with Image.open(member(source.root,original['rgb']))as im:a=np.asarray(im).astype(np.int16)
        with Image.open(member(context.output,current['rgb']))as im:b=np.asarray(im).astype(np.int16)
        maximum=max(maximum,int(np.abs(a-b).max()))
    if maximum!=0:raise WorkflowError('Lossless training-video pixels differ from source observations')
    write_json(context.output/'controlled-video.json',{'status':'PASS','frames':len(decoded['train']),'fps':p['fps'],
        'duration_s':len(decoded['train'])/p['fps'],'lossless_RGB_max_abs':maximum,
        'fit_video':'controlled.mp4','browser_preview':'preview.mp4','decoded_frames':'Actual MP4 decode, original camera/mask/scale provenance retained',
        'preview_role':'Browser-compatible display copy; fitting uses lossless RGB video',
        'scope':'Common frame/camera/MP4 bridge for renderable calibrated assets; native-render video, not video-model efficacy'})
    return Artifact('CalibratedObservations',context.output,source.allowed_uses)


def registry():return {'materialize_controlled_video':NodeType({'observations':'CalibratedObservations'},'CalibratedObservations',materialize,parameters,identity)}
