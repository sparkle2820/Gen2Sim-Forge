"""Render stored pre-action query states with the existing benchmark cameras."""
from pathlib import Path
import hashlib
import json
import random
import xml.etree.ElementTree as ET

import numpy as np

from .engine import WorkflowError, read_json, sha256, write_json
from .query_observations import QueryCapture


def materialize(episode: str | Path, output: str | Path, *, scene: str | Path | None = None,
                controls: list[int] | None = None) -> dict:
    import mujoco
    import torch
    from libero.libero import benchmark, get_libero_path
    from experiments.robot.libero.libero_utils import get_libero_env
    from robosuite.utils.transform_utils import quat2axisangle
    episode, output = Path(episode).resolve(), Path(output).resolve()
    output.mkdir(parents=True,exist_ok=True)
    record = read_json(episode/'result.json')
    queries = json.loads((episode/'queries.json').read_text())
    selected = queries if controls is None else [q for q in queries if q['control'] in controls]
    if not selected or (controls is not None and len(selected) != len(set(controls))):
        raise WorkflowError('Requested controls must identify stored policy queries')
    with np.load(episode/'trajectory.npz',allow_pickle=False) as trajectory:
        qpos, qvel, actions = trajectory['qpos'], trajectory['qvel'], trajectory['actions']
    if qpos.ndim!=2 or qvel.ndim!=2 or len(qpos)!=record['controls'] or len(qvel)!=record['controls']:
        raise WorkflowError('Stored trajectory does not match the episode control count')
    random.seed(record.get('seed',7));np.random.seed(record.get('seed',7));torch.manual_seed(record.get('seed',7))
    suite = benchmark.get_benchmark_dict()[record['suite']]()
    task = suite.get_task(record['task_index'])
    bddl = Path(get_libero_path('bddl_files'))/task.problem_folder/task.bddl_file
    if sha256(bddl) != record['bddl_sha256']:
        raise WorkflowError('Source task BDDL differs from the episode')
    env, language = get_libero_env(task,'openvla',resolution=256,renderer='mujoco')
    capture, comparisons = QueryCapture(), []
    try:
        env.seed(record.get('env_seed',0));env.reset()
        source_manifest_sha = None
        if scene is not None:
            scene = Path(scene).resolve()
            bundle = read_json(scene/'bundle.json')
            if sha256(scene/'bundle.json') != record.get('scene_bundle_sha256'):
                raise WorkflowError('Scene identity differs from the recorded policy episode')
            if sha256(scene/bundle['bddl']) != record['bddl_sha256']:
                raise WorkflowError('Scene task differs from the recorded task')
            tree = ET.parse(scene/bundle['mjcf'])
            for node in tree.getroot().iter():
                if node.get('file'):
                    node.set('file',str((scene/node.get('file')).resolve(strict=True)))
            for binding in bundle.get('asset_bindings',[]):
                obj = env.env.objects_dict[binding['slot']]
                for key, attribute in [('contact_geoms','_contact_geoms'),('visual_geoms','_visual_geoms')]:
                    setattr(obj,attribute,[name[len(obj.naming_prefix):]for name in binding[key]])
            env.reset_from_xml_string(ET.tostring(tree.getroot(),encoding='unicode'))
            source_manifest_sha = sha256(scene/'bundle.json')
        initial = np.asarray(suite.get_task_init_states(record['task_index'])[record['init_state_id']])
        if hashlib.sha256(initial.tobytes()).hexdigest() != record['init_state_sha256']:
            raise WorkflowError('Source initial state differs from the recorded episode')
        env.set_init_state(initial)
        for _ in range(record['wait_controls']):
            env.step([0,0,0,0,0,0,-1])
        m = getattr(env.sim.model,'_model',env.sim.model)
        d = getattr(env.sim.data,'_data',env.sim.data)
        robot = env.robots[0]
        if qpos.shape[1] != m.nq or qvel.shape[1] != m.nv:
            raise WorkflowError('Saved generalized states do not fit the scene')
        camera_contract = []
        for name in ('agentview','robot0_eye_in_hand'):
            i=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_CAMERA,name)
            camera_contract.append({'name':name,'body':mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_BODY,int(m.cam_bodyid[i])),
                                    'local_pos':m.cam_pos[i].tolist(),'local_quat_wxyz':m.cam_quat[i].tolist(),
                                    'fovy_degrees':float(m.cam_fovy[i])})
        replayed_controls = 0
        for query in selected:
            control = query['control']
            while replayed_controls < control:
                env.step(actions[replayed_controls].tolist())
                replayed_controls += 1
            main=np.ascontiguousarray(env.sim.render(camera_name='agentview',width=256,height=256,depth=False))
            wrist=np.ascontiguousarray(env.sim.render(camera_name='robot0_eye_in_hand',width=256,height=256,depth=False))
            state=np.r_[d.site_xpos[int(robot.eef_site_id)],
                        quat2axisangle(np.asarray(env.sim.data.get_body_xquat(robot.robot_model.eef_name))[[1,2,3,0]]),
                        np.asarray(d.qpos)[robot._ref_gripper_joint_pos_indexes]].astype(np.float32)
            error=float(np.max(np.abs(state-np.asarray(query['proprio']))))
            if error>1e-6:
                write_json(output/'state-mismatch.json', {'control':control,'actual_proprio':state.tolist(),
                           'expected_proprio':query['proprio'],'max_abs_error':error,
                           'scene_manifest_sha256':source_manifest_sha,'recorded_scene_manifest_sha256':record.get('scene_bundle_sha256')})
                raise WorkflowError('Replayed pre-action proprio differs from the stored query')
            current=capture.append(control,main,wrist,state)
            comparisons.append({'control':control,'proprio_max_abs':error,
                                'post_control_qpos_max_abs':float(np.max(np.abs(d.qpos-qpos[control-1]))) if control else None,
                                'main_original_sha256':query['main_sha256'],'wrist_original_sha256':query['wrist_sha256'],
                                'main_exact':current['main_sha256']==query['main_sha256'],
                                'wrist_exact':current['wrist_sha256']==query['wrist_sha256']})
        capture.save(output/'query-observations.npz')
        result={'status':'PASS','source_episode':str(episode),'source_result_sha256':sha256(episode/'result.json'),
                'source_trajectory_sha256':sha256(episode/'trajectory.npz'),'source_queries_sha256':sha256(episode/'queries.json'),
                'scene_manifest_sha256':source_manifest_sha,'recorded_scene_manifest_sha256':record.get('scene_bundle_sha256'),
                'queries':len(capture.records),'camera_contract':camera_contract,'comparisons':comparisons,
                'main_exact_count':sum(x['main_exact']for x in comparisons),'wrist_exact_count':sum(x['wrist_exact']for x in comparisons),
                'representation':'raw MuJoCo HWC RGB; policy preprocessing remains unchanged',
                'observation_role':'recorded_control_replayed_query_rgb','state_alignment':'Original pre-action query points after replaying the saved controller commands',
                'initial_wait_controls':record['wait_controls'],'new_policy_queries':0,
                'replayed_saved_controls':replayed_controls,'trajectory_dynamics_reexecution':True,
                'files':{'query-observations.npz':{'bytes':(output/'query-observations.npz').stat().st_size,
                                                 'sha256':sha256(output/'query-observations.npz')}}}
        write_json(output/'materialization.json',result)
        return result
    finally:
        env.close()
