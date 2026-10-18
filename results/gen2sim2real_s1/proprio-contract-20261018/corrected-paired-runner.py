"""Matched CPU task episodes with research GS observations and explicit video time."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import random
import socket
import struct
import sys
import time
from collections import deque
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parent
P=json.loads((ROOT/'protocol.json').read_text())
sys.path.insert(0,str(ROOT/'pipeline'))
import _modpath
_modpath.setup()
sys.path.insert(0,str(ROOT/'pipeline/appearance'))
sys.path[:0]=['/root/openvla-oft','/root/x2']
from libero.libero import benchmark
from libero.libero.envs.objects.site_object import SiteObject
from experiments.robot.libero import libero_utils
from robosuite.utils.transform_utils import mat2quat,quat2axisangle
from x2_swap import install
import openvla_oft_policy as ovp
from scene_composition import composite
import scene_composition
from episode_trace import EpisodeTrace,task_goal_geometry
from state_capture import CompleteState

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def array_sha(value):return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
def dump(path,value):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)
def T(rotation,position):
    value=np.eye(4);value[:3,:3]=np.asarray(rotation).reshape(3,3);value[:3,3]=position;return value

class GSClient:
    def __init__(self):
        self.socket=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);self.socket.settimeout(60)
        self.socket.connect(str(ROOT/'gs.sock'));self.requests=0;self.renders=0
    def read(self,count):
        values=[]
        while count:
            value=self.socket.recv(count)
            if not value:raise EOFError('GS service lost connection')
            values.append(value);count-=len(value)
        return b''.join(values)
    def render(self,request):
        wire=json.dumps(request,sort_keys=True,separators=(',',':')).encode()
        self.socket.sendall(struct.pack('!Q',len(wire))+wire)
        length=struct.unpack('!Q',self.read(8))[0];assert length<8*1024**2
        with np.load(io.BytesIO(self.read(length))) as data:
            metadata=json.loads(data['metadata'].tobytes())
            assert metadata['request_sha256']==hashlib.sha256(wire).hexdigest()
            assert metadata['artifact_sha256']==P['assets'][request['asset']]['artifact_sha256']
            assert metadata['rgb_alpha_mode']=='premultiplied'
            result={k:data[k].copy() for k in data.files if k!='metadata'}
        self.requests+=1;self.renders+=len(request['cameras'])
        return result
    def close(self):self.socket.close()

class Observer:
    def __init__(self,env,aid,state_id,client):
        self.env,self.aid,self.state_id,self.client=env,aid,state_id,client
        self.model=getattr(env.sim.model,'_model',env.sim.model);self.data=getattr(env.sim.data,'_data',env.sim.data)
        self.body=mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_BODY,'tomato_sauce_1_main')
        assert self.body>=0
        self.visuals=np.flatnonzero((self.model.geom_bodyid==self.body)&(self.model.geom_group==1));assert len(self.visuals)==1
        self.option=mujoco.MjvOption();self.option.geomgroup[:]=0;self.option.geomgroup[1]=1
        self.renderer=mujoco.Renderer(self.model,256,256)
        self.render_checks=0;self.parity_checked=set()
    def state_hash(self):
        flag=mujoco.mjtState.mjSTATE_INTEGRATION
        a=np.empty(mujoco.mj_stateSize(self.model,flag));mujoco.mj_getState(self.model,self.data,a,flag)
        return hashlib.sha256(a.tobytes()+self.data.qacc.tobytes()).hexdigest()
    def capture(self,arm,step,roles=('main','wrist')):
        before=self.state_hash();cameras=[];native={};backgrounds={}
        groups=self.model.geom_group.copy()
        try:
            for role in roles:
                name=P['cameras'][role]
                cid=mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_CAMERA,name)
                cameras.append({'role':role,'name':name,'fovy':float(self.model.cam_fovy[cid]),
                    'near':float(self.model.vis.map.znear*self.model.stat.extent),'far':float(self.model.vis.map.zfar*self.model.stat.extent),
                    'T_world_camera':T(self.data.cam_xmat[cid],self.data.cam_xpos[cid]).tolist()})
                if arm=='native':
                    self.renderer.update_scene(self.data,camera=name,scene_option=self.option)
                    image=self.renderer.render().copy()
                    if role not in self.parity_checked:
                        raw=self.env.sim.render(camera_name=name,width=256,height=256,depth=False)
                        assert np.array_equal(image[::-1],raw),'Native camera orientation/pixels differ'
                        self.parity_checked.add(role)
                    native[role]=image
                else:
                    self.model.geom_group[self.visuals]=5
                    self.renderer.update_scene(self.data,camera=name,scene_option=self.option)
                    bg=self.renderer.render().copy()
                    self.renderer.enable_depth_rendering();self.renderer.update_scene(self.data,camera=name,scene_option=self.option)
                    depth=self.renderer.render().copy();self.renderer.disable_depth_rendering()
                    backgrounds[role]=(bg,depth)
                    self.model.geom_group[:]=groups
        finally:self.model.geom_group[:]=groups
        if arm=='gs':
            request={'op':'render','asset':self.aid,'T_world_base':T(self.data.xmat[self.body],self.data.xpos[self.body]).tolist(),
                     'frame':{'world_index':0,'task_slot':0,'state_id':f'{self.aid}:{self.state_id}','episode_index':self.state_id,
                              'control_step':step,'physics_substep':(P['wait_controls']+step)*25,'sim_time_s':float(self.data.time),'sample_phase':'post_physics_substep'},'cameras':cameras}
            layers=self.client.render(request)
            for role in roles:
                bg,depth=backgrounds[role]
                native[role]=composite(layers[role+'_rgb'],layers[role+'_depth'],layers[role+'_alpha'],bg,depth,rgb_alpha_mode='premultiplied')['rgb']
        assert self.state_hash()==before,'Rendering mutated integration state/qacc'
        self.render_checks+=1
        # Top-left to LIBERO raw is vflip; the frozen policy then applies rot180.
        return {role:np.ascontiguousarray(image[::-1]) for role,image in native.items()}
    def proprio(self):
        robot=self.env.robots[0];site=int(robot.eef_site_id)
        value=np.r_[self.data.site_xpos[site],quat2axisangle(np.asarray(self.env.sim.data.get_body_xquat(robot.robot_model.eef_name))[[1,2,3,0]]),
                    np.asarray(self.env.sim.data.qpos)[robot._ref_gripper_joint_pos_indexes]].astype(np.float32)
        assert value.shape==(8,) and np.isfinite(value).all()
        return value
    def close(self):self.renderer.close()

def video_image(raw,aid,arm,state_id,step,phase,done):
    # These labels stay outside the256x256 camera region and never enter inference.
    picture=Image.new('RGB',(256,288),'#102d48');picture.paste(Image.fromarray(raw[::-1,::-1]),(0,16))
    draw=ImageDraw.Draw(picture)
    draw.text((4,2),f'{aid} {arm} state{state_id} 20fps',fill='white')
    draw.text((4,274),f'{phase} control{step} official_done={int(done)}',fill='white')
    return np.asarray(picture)

def episode(env,observer,snapshot,policy,language,output,aid,state_id,arm,horizon,forced_actions=None):
    output.mkdir(parents=True)
    initial_sha=snapshot.restore()
    assert initial_sha==snapshot.sha256
    model,data=observer.model,observer.data
    bodies,sites=task_goal_geometry(env)
    region=env.env.object_sites_dict['basket_1_contain_region']
    site_size=np.asarray(region.size,dtype=float)
    queue=deque();actions=[];predictions=[];queries=[];integrations=[];qacc=[];qpos=[];query_main=[];query_wrist=[];proprios=[]
    frame_rows=[];vision=[];query_id=0;done=False;success=False;start=time.monotonic()
    initial=observer.capture(arm,0)
    Image.fromarray(initial['main'][::-1,::-1]).save(output/'initial.png')
    initial_image_sha=array_sha(initial['main'])
    state_before=observer.state_hash()
    writer=imageio.get_writer(str(output/'episode.mp4'),fps=20,codec='libx264',macro_block_size=16)
    def frame(raw,step,phase,official_done):
        writer.append_data(video_image(raw,aid,arm,state_id,step,phase,official_done))
        frame_rows.append({'frame_index':len(frame_rows),'control_step':step,'phase':phase,'time_s':float(data.time),'official_done':bool(official_done),'raw_image_sha256':array_sha(raw)})
    frame(initial['main'],0,'initial',False)
    key={'arm':arm if forced_actions is None else 'gs_replay','task_id':0,'init_state_index':state_id,'episode_id':output.name,'asset':aid}
    def capture_vision(module,args,kwargs):
        if vision:return
        tensors=[v for v in list(args)+list(kwargs.values()) if torch.is_tensor(v)]
        for value in tensors:
            raw=value.detach().contiguous().view(torch.uint8).cpu().numpy()
            vision.append({'shape':list(value.shape),'dtype':str(value.dtype),'sha256':array_sha(raw)})
            np.savez_compressed(output/'first-vision-input.npz',raw_bytes=raw)
    hook=policy.model.vision_backbone.register_forward_pre_hook(capture_vision,with_kwargs=True)
    try:
        with (output/'trace.jsonl').open('w') as stream:
            with EpisodeTrace(env,key=key,body_names=bodies,site_names=sites,predicate_owner=SiteObject,
                              sink=lambda r:stream.write(json.dumps(r,separators=(',',':'))+'\n'),warmup_steps=0) as trace:
                for step in range(horizon):
                    if not queue:
                        images=initial if step==0 else observer.capture(arm,step)
                        state=observer.proprio()
                        obs={'main_images':images['main'][None],'wrist_images':images['wrist'][None],'states':state[None],'task_descriptions':[language]}
                        t0=time.monotonic();chunk,_=policy.predict_action_batch(obs,do_sample=False);torch.cuda.synchronize()
                        chunk=chunk.detach().cpu().numpy() if torch.is_tensor(chunk) else np.asarray(chunk)
                        assert chunk.shape==(1,8,7) and np.isfinite(chunk).all()
                        assert np.all(np.abs(chunk[0,:,6])==1),'Bridge must already emit environment gripper commands'
                        queue.extend(chunk[0].copy());predictions.append(chunk[0].copy());query_main.append(images['main']);query_wrist.append(images['wrist']);proprios.append(state)
                        queries.append({'control_step':step,'time_s':float(data.time),'main_sha256':array_sha(images['main']),'wrist_sha256':array_sha(images['wrist']),
                                        'proprio_sha256':array_sha(state),'inference_seconds':time.monotonic()-t0})
                    predicted=np.asarray(queue.popleft(),dtype=float)
                    action=predicted if forced_actions is None else forced_actions[step]
                    _,reward,done,info=env.step(action.tolist())
                    actions.append(np.asarray(action).copy());integrations.append(snapshot.integration_vector());qacc.append(data.qacc.copy());qpos.append(data.qpos.copy())
                    post=observer.capture(arm,step+1,('main',))['main']
                    frame(post,step+1,'post_action',done)
                    if (step+1)%8==0:
                        stream.flush()
                        dump(ROOT/'progress.json',{'mode':output.parents[1].name,'asset':aid,'state_id':state_id,'arm':arm,
                            'policy_controls':step+1,'done':bool(done),'elapsed_seconds':time.monotonic()-start,'GS_renders':observer.client.renders})
                    if done:success=True;break
                trace.raise_if_failed()
        assert len(actions)>0
        terminal_hash=observer.state_hash();terminal_time=float(data.time)
        Image.fromarray(post[::-1,::-1]).save(output/'terminal.png')
        for _ in range(P['terminal_hold_frames']):frame(post,len(actions),'frozen_hold',done)
        assert observer.state_hash()==terminal_hash and float(data.time)==terminal_time,'Video hold advanced physics'
    finally:
        hook.remove();writer.close()
    assert vision and vision[0]['shape']==[1,12,224,224],'Actual dual-camera vision input was not captured'
    np.savez_compressed(output/'trajectory.npz',actions=np.asarray(actions),integration=np.asarray(integrations),qacc=np.asarray(qacc),qpos=np.asarray(qpos),
                        predictions=np.asarray(predictions),policy_main=np.asarray(query_main),policy_wrist=np.asarray(query_wrist),proprio=np.asarray(proprios))
    dump(output/'frames.json',frame_rows)
    row={'status':'COMPLETE','asset':aid,'arm':arm,'state_id':state_id,'success':success,'policy_controls':len(actions),
         'exit_reason':'first_official_done' if success else ('short_preflight' if horizon<P['policy_horizon'] else 'policy_horizon'),
         'horizon':horizon,'initial_complete_state_sha256':initial_sha,'initial_render_state_sha256':state_before,'initial_main_image_sha256':initial_image_sha,
         'video_frames':len(frame_rows),'video_fps':20,'terminal_hold_frames':P['terminal_hold_frames'],'terminal_time_s':terminal_time,
         'terminal_state_sha256':terminal_hash,'terminal_gripper_env_action':float(actions[-1][6]),'site_half_extent':site_size.tolist(),
         'queries':queries,'first_vision_input':vision,'elapsed_seconds':time.monotonic()-start,'observer_checks':observer.render_checks,
         'source_package_sha256':P['assets'][aid]['package_sha256'],'artifact_sha256':P['assets'][aid]['artifact_sha256'],
         'trajectory_sha256':sha(output/'trajectory.npz'),'video_sha256':sha(output/'episode.mp4'),'terminal_png_sha256':sha(output/'terminal.png')}
    dump(output/'result.json',row)
    return row,np.asarray(actions),np.asarray(qpos)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=['smoke','panel'],required=True);args=parser.parse_args()
    output=ROOT/args.mode;output.mkdir()
    for path,expected in P['required_source_identities'].items():assert sha(path)==expected,path
    assert Path(scene_composition.__file__).resolve()==(ROOT/'pipeline/appearance/scene_composition.py').resolve()
    random.seed(P['seed']);np.random.seed(P['seed']);torch.manual_seed(P['seed'])
    policy=ovp.build_from_cfg(P['inputs']['checkpoint'],image_transform='libero_rot180')
    client=GSClient();suite=benchmark.get_benchmark_dict()['libero_10']();rows=[];preflight=[]
    dump(output/'started.json',{'mode':args.mode,'protocol_sha256':sha(ROOT/'protocol.json'),'mujoco':mujoco.__version__,'policy_source':ovp.__file__})
    try:
        for asset_index,(aid,item) in enumerate(P['assets'].items()):
            install({'tomato_sauce':str(Path(item['directory'])/'libero_object.xml')})
            env,language=libero_utils.get_libero_env(suite.get_task(0),'openvla',resolution=256,renderer='mujoco')
            try:
                states=[P['preflight_state']] if args.mode=='smoke' else P['initial_state_indices']
                for index,state_id in enumerate(states):
                    env.seed(P['env_seed']);env.reset();env.set_init_state(suite.get_task_init_states(0)[state_id])
                    frozen=json.loads((ROOT/'execution-freeze.json').read_text())
                    assert array_sha(suite.get_task_init_states(0)[state_id])==frozen['initial_state_sha256'][str(state_id)]
                    for _ in range(P['wait_controls']):env.step([0.,0.,0.,0.,0.,0.,-1.])
                    observer=Observer(env,aid,state_id,client)
                    snapshot=CompleteState(env)
                    oracle_obs=env.env._get_observations(force_update=True)
                    oracle_state=np.r_[oracle_obs['robot0_eef_pos'],quat2axisangle(oracle_obs['robot0_eef_quat']),oracle_obs['robot0_gripper_qpos']].astype(np.float32)
                    np.testing.assert_array_equal(observer.proprio(),oracle_state)
                    snapshot.restore()
                    pair=output/f'{aid}_i{state_id:02d}';pair.mkdir()
                    snapshot.save(pair/'shared-state.npz',pair/'shared-state.json')
                    try:
                        if args.mode=='smoke':
                            native,actions,qpos_a=episode(env,observer,snapshot,policy,language,pair/'native',aid,state_id,'native',8)
                            repeat,actions_b,qpos_b=episode(env,observer,snapshot,policy,language,pair/'native_repeat',aid,state_id,'native',8)
                            assert np.array_equal(actions,actions_b),'Native repeated policy actions differ'
                            np.testing.assert_allclose(qpos_a,qpos_b,atol=1e-12,rtol=0)
                            replay,_,qpos_gs=episode(env,observer,snapshot,policy,language,pair/'gs_replay',aid,state_id,'gs',8,forced_actions=actions)
                            np.testing.assert_allclose(qpos_a,qpos_gs,atol=1e-12,rtol=0)
                            gs,_,_=episode(env,observer,snapshot,policy,language,pair/'gs',aid,state_id,'gs',8)
                            preflight.append({'asset':aid,'status':'PASS','native_repeat_actions_exact':True,'native_repeat_qpos_max_abs':float(np.max(np.abs(qpos_a-qpos_b))),
                                              'GS_same_action_qpos_max_abs':float(np.max(np.abs(qpos_a-qpos_gs))),'shared_state_sha256':snapshot.sha256})
                            rows.extend([native,repeat,replay,gs])
                        else:
                            order=['native','gs'] if (index+asset_index)%2==0 else ['gs','native']
                            for arm in order:
                                row,_,_=episode(env,observer,snapshot,policy,language,pair/arm,aid,state_id,arm,P['policy_horizon'])
                                rows.append(row);dump(output/'episodes.json',rows)
                                print(json.dumps({'event':'EPISODE_COMPLETE','asset':aid,'state_id':state_id,'arm':arm,'success':row['success'],'controls':row['policy_controls']}),flush=True)
                    finally:observer.close()
            finally:env.close()
        expected=8 if args.mode=='smoke' else len(P['assets'])*len(P['initial_state_indices'])*2
        assert len(rows)==expected
        dump(output/'episodes.json',rows)
        dump(output/'result.json',{'status':'COMPLETE','mode':args.mode,'episodes':len(rows),'preflight':preflight,'GS_requests':client.requests,'GS_renders':client.renders,
                                  'by_asset':{aid:{arm:sum(r['success'] for r in rows if r['asset']==aid and r['arm']==arm) for arm in ['native','gs']} for aid in P['assets']}})
    finally:client.close()

if __name__=='__main__':main()
