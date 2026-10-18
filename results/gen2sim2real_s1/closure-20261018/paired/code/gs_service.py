"""Research-only detached Gaussian renderer served over one local Unix socket."""
from __future__ import annotations

import hashlib
import io
import json
import os
import socket
import struct
import sys
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent
P=json.loads((ROOT/'protocol.json').read_text())
sys.path.insert(0,P['inputs']['appearance_source'])
import _modpath
_modpath.setup()
from appearance_gsplat_artifact import load_gsplat_npz
from appearance_renderer import CameraSpec,FrameStamp
from gsplat_renderer import GsplatAppearanceRenderer,ensure_backend,place_gaussians

def exact(conn,count):
    blocks=[]
    while count:
        block=conn.recv(count)
        if not block:raise EOFError('Local GS client closed')
        blocks.append(block);count-=len(block)
    return b''.join(blocks)

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
backend=ensure_backend()
renderer=GsplatAppearanceRenderer(lambda p:Path(p),device='cuda:0')
assets={}
for aid,item in P['assets'].items():
    directory=Path(item['directory'])
    assert sha(directory/'package.json')==item['package_sha256']
    package=json.loads((directory/'package.json').read_text())
    artifact=load_gsplat_npz(directory/'gaussians.npz',expected_sha256=item['artifact_sha256'])
    assets[aid]=(artifact,np.asarray(package['appearance']['T_object_splat']))
socket_path=ROOT/'gs.sock'
assert not socket_path.exists(),'A GS service already owns this task socket'
server=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);server.bind(str(socket_path));server.listen(2)
(ROOT/'service-ready.json').write_text(json.dumps({'backend':backend,'socket':str(socket_path),'assets':{k:P['assets'][k]['artifact_sha256'] for k in assets},
    'render_path':'research low-level gsplat; canonical public admission remains HOLD','pid':os.getpid()}))
running=True
while running:
    conn,_=server.accept()
    with conn:
        while running:
            try:
                length=struct.unpack('!Q',exact(conn,8))[0]
                assert length<=131072
                wire=exact(conn,length);request=json.loads(wire)
            except EOFError:break
            if request['op']=='quit':running=False;break
            aid=request['asset'];artifact,transform=assets[aid]
            means,quats,scale=place_gaussians(artifact.means_splat_m,artifact.quats_wxyz,np.asarray(request['T_world_base'])@transform)
            frame=FrameStamp(**request['frame']);arrays={}
            for camera in request['cameras']:
                spec=CameraSpec(frame,camera['role'],camera['name'],256,256,camera['fovy'],camera['near'],camera['far'],
                                tuple(tuple(v) for v in camera['T_world_camera']),'mujoco_opengl_c2w','top_left_hwc_uint8')
                rgb,depth,alpha=renderer._rasterize(artifact,means,quats,scale,spec)
                assert np.isfinite(depth).all() and np.isfinite(alpha).all()
                for key,value in [('rgb',rgb),('depth',depth),('alpha',alpha)]:arrays[camera['role']+'_'+key]=value
            metadata={'request_sha256':hashlib.sha256(wire).hexdigest(),'artifact_sha256':P['assets'][aid]['artifact_sha256'],'rgb_alpha_mode':'premultiplied'}
            arrays['metadata']=np.frombuffer(json.dumps(metadata).encode(),dtype=np.uint8)
            buffer=io.BytesIO();np.savez(buffer,**arrays);payload=buffer.getvalue()
            conn.sendall(struct.pack('!Q',len(payload))+payload)
server.close();socket_path.unlink()
