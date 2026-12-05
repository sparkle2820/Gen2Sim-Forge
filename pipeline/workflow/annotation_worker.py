"""Subprocess entry: sample labels while replaying original OSC commands, no VLA."""
from __future__ import annotations

import importlib.metadata
import platform
import random
import sys
import time
from pathlib import Path
import xml.etree.ElementTree as ET

from .engine import Artifact,WorkflowError,member,read_json,sha256,tree_identity,write_json


def runtime(backend: str) -> dict:
    names=['mujoco','numpy','robosuite']
    if backend=='gaussian_mixed':names+=['torch','gsplat']
    return {'python':platform.python_version(),'versions':{n:importlib.metadata.version(n)for n in names}}


def capture(request: dict) -> None:
    import mujoco
    import numpy as np
    from libero.libero.envs import OffScreenRenderEnv
    from .nodes import _bundle,_runtime_semantics
    from .annotation_nodes import parameters
    from .image_schedule import ImageSchedule
    from .scene_annotations import SceneLabelCapture
    started=time.perf_counter();p=request['parameters'];parameters(p)
    root=Path(request['scene']);out=Path(request['output']);document=read_json(root/'bundle.json')
    _bundle(Artifact('SceneBundle',root,tuple(document['allowed_uses'])),request['use']);_runtime_semantics(document)
    if mujoco.__version__!=document['source_runtime']['mujoco']:raise WorkflowError('Annotation MuJoCo differs from source scene')
    task=document['task'];last=p['capture_controls'][-1]
    if last>task['policy_horizon_controls']:raise WorkflowError('Prefix exceeds original task horizon')
    if task['image_resolution']!=256:raise WorkflowError('This camera label route supports256px')
    source=p['commands']
    if source['kind']=='recorded':
        path=Path(source['path'])
        if sha256(path)!=source['sha256']:raise WorkflowError('Recorded command identity differs')
        if task['control_frequency_hz']!=20:raise WorkflowError('Recorded OSC contract requires20Hz')
        with np.load(path,allow_pickle=False)as data:actions=data['actions'].copy()
        if (actions.ndim!=2 or actions.shape[1]!=7 or len(actions)<last or not np.isfinite(actions).all()
                or np.any(np.abs(actions)>1+1e-6)):
            raise WorkflowError('Recorded commands require finite Nx7 normalized OSC controls covering the prefix')
        actions=actions[:last]
    else:actions=np.tile([0.,0.,0.,0.,0.,0.,-1.],(last,1))
    random.seed(p['seed']);np.random.seed(p['seed'])
    env=OffScreenRenderEnv(bddl_file_name=str(member(root,document['bddl'])),camera_heights=256,camera_widths=256,
        control_freq=task['control_frequency_hz'],horizon=task['policy_horizon_controls'])
    render_arrays=('xpos','xmat','geom_xpos','geom_xmat','cam_xpos','cam_xmat')
    labels=None;schedule=None;states={k:[]for k in ('controls','qpos','qvel','ctrl','sim_time_s',*render_arrays)};trace=[]
    try:
        env.seed(task['env_seed']);env.env.reset()
        tree=ET.parse(member(root,document['mjcf']))
        for node in tree.getroot().iter():
            if 'file'in node.attrib:node.set('file',str(member(root,node.get('file'))))
        for binding in document.get('asset_bindings',[]):
            obj=env.env.objects_dict[binding['slot']];prefix=obj.naming_prefix
            for key,attribute in (('contact_geoms','_contact_geoms'),('visual_geoms','_visual_geoms')):
                if not binding[key] or any(not n.startswith(prefix)for n in binding[key]):raise WorkflowError('Object geometry prefix differs')
                setattr(obj,attribute,[n[len(prefix):]for n in binding[key]])
        env.reset_from_xml_string(ET.tostring(tree.getroot(),encoding='unicode'))
        env.set_init_state(np.load(member(root,document['initial_bank_state']),allow_pickle=False))
        for _ in range(task['wait_controls']):env.step([0.,0.,0.,0.,0.,0.,-1.])
        schedule=ImageSchedule(env,'explicit')
        labels=SceneLabelCapture(env,root,out,p['backend'],p['target_slot'],p['alpha_threshold'])
        done=bool(env.check_success());executed=0;requested=set(p['capture_controls'])
        for control in range(last+1):
            if control in requested:
                phase='terminal'if done else'end_of_prefix'if control==last else'pre_action'
                for camera in ('agentview','robot0_eye_in_hand'):labels.capture(camera,control,phase)
                states['controls'].append(control)
                for key in ('qpos','qvel','ctrl',*render_arrays):states[key].append(getattr(labels.data,key).copy())
                states['sim_time_s'].append(float(labels.data.time))
            if done or control==last:break
            _,reward,terminated,_=env.step(actions[control].tolist());executed+=1
            done=bool(env.check_success())
            if bool(terminated)!=done:raise WorkflowError('Original done predicate disagrees')
            trace.append({'control':executed,'sim_time_s':float(labels.data.time),'original_done':done,'reward':float(reward)})
        records=labels.records;category=labels.category;scheduling=schedule.report()
        labels.close();labels=None
        np.savez_compressed(out/'states.npz',**{k:np.asarray(v)for k,v in states.items()})
        np.savez_compressed(out/'executed-actions.npz',actions=actions[:executed])
        write_json(out/'predicate-trace.json',{'records':trace,'source':'unchanged env.check_success and env.step done'})
        record={'schema':'gen2sim_scene_annotations_v1','status':'PASS','scope':'target-only synchronized scene labels; finite recorded-command prefix',
            'backend':p['backend'],'target_slot':p['target_slot'],'scene_bundle_sha256':sha256(root/'bundle.json'),
            'source_scene_files':document['files'],'task':task,'semantic_modules':document['semantic_modules'],
            'runtime':runtime(p['backend']),'seed':p['seed'],'commands':source,'executed_controls':executed,
            'requested_capture_controls':p['capture_controls'],'captured_controls':states['controls'],
            'missing_capture_controls':sorted(requested-set(states['controls'])),
            'stop_reason':'original_done'if done else'finite_capture_prefix',
            'category_map':{'-1':{'label':'ignore_alpha_fringe'},'0':{'label':'background_including_other_objects'},'1':category},
            'instance_map':{'-1':'ignore','0':'background','1':p['target_slot']},
            'states':'states.npz','actions':'executed-actions.npz','state_phase':'integrated state after control indexed by controls; before action[control]',
            'render_state_contract':'RGB, masks, depth and poses use verbatim cached MuJoCo xpos/xmat/geom_xpos/geom_xmat/cam_xpos/cam_xmat; stored separately from integrated qpos/qvel',
            'render_pose_time_s':None,'render_pose_time_status':'cached forward-stage time is not independently timestamped; sim_time_s is integration time',
            'frames':records,'image_schedule':scheduling,'physics_properties_unchanged':True,
            'new_VLA_queries':0,'new_API_calls':0,'new_Gaussian_fits':0,
            'wall_s':time.perf_counter()-started}
        record['files']={r['path']:{'bytes':r['bytes'],'sha256':r['sha256']}for r in tree_identity(out)
            if r['path']not in ('request.json','worker.stdout','worker.stderr','annotations.json')}
        write_json(out/'annotations.json',record)
    finally:
        if labels is not None:labels.close()
        if schedule is not None:schedule.close()
        env.close()


if __name__=='__main__':
    if sys.argv[1]=='identity':
        import json
        print(json.dumps(runtime(sys.argv[2])))
    elif sys.argv[1]=='capture':capture(read_json(Path(sys.argv[2])))
    else:raise WorkflowError('Unknown annotation worker mode')
