"""Configured native LIBERO episodes; original predicates/horizons and lossless queries."""
import hashlib,json,random,time
from pathlib import Path
from collections import deque
from .evaluation_contract import ending_reason,normalization_key,suite_horizons,validate_scene_task,validate_policy_actions,original_goal_diagnostics
from .engine import sha256,write_json as dump


def sha(path):
    return sha256(Path(path))


def device_identity(torch):
    """Host and GPU of this episode. Outcomes are deterministic per card but differ across GPU models (R096),
    so a paired comparison must be able to check the card from the episode record itself."""
    import os, socket
    index = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(index)
    record = {'host': socket.gethostname(), 'gpu_name': props.name, 'torch_device_index': index,
              'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'), 'torch_version': torch.__version__}
    if hasattr(props, 'uuid'):
        record['gpu_uuid'] = 'GPU-' + str(props.uuid)   # same form as nvidia-smi --query-gpu=uuid
    else:
        record['gpu_uuid'] = None
        record['gpu_uuid_unavailable'] = 'device properties of this torch version carry no uuid'
    return record


def episode(policy, case, output, profile, *, command_source=None, initial_state=None, wait_controls=10):
    state_id=case['initial_state']
    limits=suite_horizons((Path(profile['openvla_root'])/'experiments/robot/libero/run_libero_eval.py').read_text())
    identity={'base_ref':profile['base_ref'],'unnorm_key':profile['unnorm_key'],'arm':case['arm']} if command_source is None else None
    if command_source is None and normalization_key(case['suite'],list(policy.model.norm_stats))!=profile['unnorm_key']:
        raise ValueError('Checkpoint normalization differs from requested task suite')
    import imageio.v2 as imageio
    import numpy as np
    import torch
    from PIL import Image, ImageDraw
    from workflow.query_observations import QueryCapture
    from libero.libero import benchmark, get_libero_path
    from experiments.robot.libero.libero_utils import get_libero_env
    from robosuite.utils.transform_utils import quat2axisangle
    import xml.etree.ElementTree as ET
    started = time.perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    suite_name, index = case['suite'], case['task_index']
    suite = benchmark.get_benchmark_dict()[suite_name]()
    task = suite.get_task(index)
    initial = np.asarray(suite.get_task_init_states(index)[state_id] if initial_state is None else initial_state)
    initial_sha = hashlib.sha256(initial.tobytes()).hexdigest()
    bddl = Path(get_libero_path('bddl_files')) / task.problem_folder / task.bddl_file
    predicates = {str(p): sha(p) for p in [Path(profile['libero_root'])/'libero/libero/envs'/name for name in ['bddl_base_domain.py','objects/site_object.py','predicates/base_predicates.py']]}
    random.seed(case['seed'])
    np.random.seed(case['seed'])
    torch.manual_seed(case['seed'])
    torch.cuda.manual_seed_all(case['seed'])
    env, language = get_libero_env(task, 'openvla', resolution=256, renderer='mujoco')
    writer = None
    observer = None
    image_schedule = None
    observation_backend = case.get('observation_backend','native_mujoco')
    if observation_backend not in ('native_mujoco','gaussian_mixed','gaussian_room'):
        raise ValueError('Unsupported observation backend')
    query_rgb = QueryCapture()
    rgb_save_attempted = False
    try:
        env.seed(case['env_seed'])
        env.reset()
        scene_identity = None
        scene_condition = 'original'
        if case.get('scene'):
            scene = Path(case['scene'])
            bundle = json.loads((scene / 'bundle.json').read_text())
            scene_condition = 'generated' if bundle.get('asset_bindings') else 'original'
            validate_scene_task(bundle, suite_name, index)
            if sha(scene / bundle['bddl']) != sha(bddl):
                raise ValueError('Scene BDDL differs from the original task')
            tree = ET.parse(scene / bundle['mjcf'])
            for node in tree.getroot().iter():
                if 'file' in node.attrib:
                    path = (scene / node.get('file')).resolve()
                    if not path.is_file():
                        raise FileNotFoundError(path)
                    node.set('file', str(path))
            for binding in bundle.get('asset_bindings', []):
                obj = env.env.objects_dict[binding['slot']]
                prefix = obj.naming_prefix
                for key, attribute in [('contact_geoms', '_contact_geoms'), ('visual_geoms', '_visual_geoms')]:
                    names = binding[key]
                    assert names and all(n.startswith(prefix) for n in names)
                    setattr(obj, attribute, [n[len(prefix):] for n in names])
            env.reset_from_xml_string(ET.tostring(tree.getroot(), encoding='unicode'))
            scene_identity = sha(scene / 'bundle.json')
        env.set_init_state(initial)
        if command_source is not None:command_source.validate_environment(env)
        for _ in range(wait_controls):
            env.step([0, 0, 0, 0, 0, 0, -1])
        from .image_schedule import ImageSchedule
        image_schedule=ImageSchedule(env,profile.get('observation_schedule','explicit'))
        data = getattr(env.sim.data, '_data', env.sim.data)
        camera_condition = None
        if case.get('observation_camera'):
            from .camera_conditions import apply
            model = getattr(env.sim.model, '_model', env.sim.model)
            camera_condition = apply(model, data, case['observation_camera'])
        torch.cuda.reset_peak_memory_stats()
        if observation_backend in ('gaussian_mixed','gaussian_room'):
            from .gaussian_observations import GaussianObservation
            if not case.get('scene'):raise ValueError('Gaussian observations require a connected scene')
            observer=GaussianObservation(env,case['scene'],output,case['id'],room=observation_backend=='gaussian_room')
        robot = env.robots[0]
        queue, actions, qpos, qvel, queries, trace, frames = deque(), [], [], [], [], [], []
        writer = imageio.get_writer(str(output / 'episode.mp4'), fps=20, codec='libx264', macro_block_size=16)
        capture_stats={'calls':0,'wall_s':0.,'by_camera':{}}
        main_reuses=0
        reuse_video_main=case.get('reuse_video_main',False)
        if type(reuse_video_main) is not bool:raise ValueError('reuse_video_main must be boolean')
        def capture(camera,control):
            start=time.perf_counter()
            try:
                if observer is not None:return observer.render(camera,control)
                return np.ascontiguousarray(env.sim.render(camera_name=camera, width=256, height=256, depth=False))
            finally:
                capture_stats['calls']+=1;capture_stats['wall_s']+=time.perf_counter()-start
                capture_stats['by_camera'][camera]=capture_stats['by_camera'].get(camera,0)+1
        def frame(image, control, phase, done):
            canvas = Image.new('RGB', (256, 288), '#102d48')
            canvas.paste(Image.fromarray(image[::-1, ::-1]), (0, 16))
            draw = ImageDraw.Draw(canvas)
            draw.text((4, 2), f"{case['id']} init{state_id}", fill='white')
            draw.text((4, 274), f'{phase} c{control} done={int(done)}', fill='white')
            writer.append_data(np.asarray(canvas))
            frames.append({'frame': len(frames), 'control': control, 'phase': phase, 'original_done': bool(done), 'time': float(data.time), 'raw_image_sha256': hashlib.sha256(image.tobytes()).hexdigest()})
        image = capture('agentview',0)
        image_stamp=(0,float(data.time))
        frame(image, 0, 'initial', False)
        Image.fromarray(image[::-1, ::-1]).save(output / 'initial.png')
        done = predicate = False
        for step in range(limits[suite_name]):
            if not queue:
                from .image_schedule import query_main_frame
                main,reused=query_main_frame(image,image_stamp,(step,float(data.time)),
                    lambda:capture('agentview',step),reuse=reuse_video_main)
                main_reuses+=int(reused)
                wrist=capture('robot0_eye_in_hand',step)
                state = np.r_[data.site_xpos[int(robot.eef_site_id)], quat2axisangle(np.asarray(env.sim.data.get_body_xquat(robot.robot_model.eef_name))[[1, 2, 3, 0]]), np.asarray(data.qpos)[robot._ref_gripper_joint_pos_indexes]].astype(np.float32)
                oracle = env.env._get_observations(force_update=True)
                np.testing.assert_allclose(state, np.r_[oracle['robot0_eef_pos'], quat2axisangle(oracle['robot0_eef_quat']), oracle['robot0_gripper_qpos']], rtol=0, atol=1e-6)
                torch.cuda.synchronize();query_started=time.perf_counter()
                if command_source is None:
                    chunk, _ = policy.predict_action_batch({'main_images': main[None], 'wrist_images': wrist[None], 'states': state[None], 'task_descriptions': [language]}, do_sample=False)
                else:
                    chunk=command_source.chunk(step,observation={'main_images':main[None],
                        'wrist_images':wrist[None],'states':state[None],'task_descriptions':[language]})
                torch.cuda.synchronize();query_s=time.perf_counter()-query_started
                chunk = chunk.detach().cpu().numpy() if torch.is_tensor(chunk) else np.asarray(chunk)
                try:
                    validate_policy_actions(chunk)
                except ValueError:
                    np.savez_compressed(output/'invalid-policy-action.npz',actions=chunk,main=main,wrist=wrist,proprio=state,control=step)
                    raise
                queue.extend(chunk[0])
                query=query_rgb.append(step, main, wrist, state)
                query.update(observation_backend=observation_backend,policy_forward_s=query_s if command_source is None else None)
                query.update(main_rgb_source='same_control_video_frame'if reused else'fresh_render',
                             main_rgb_control=step,main_rgb_sim_time_s=float(data.time))
                if command_source is not None:query['command_proposal_s']=query_s
                if observer is not None:query['gaussian_artifact_sha256']=observer.binding['artifact_sha256']
                queries.append(query)
                if step==0:
                    free,total=torch.cuda.mem_get_info()
                    dump(output/'observation-admission.json',{'status':'PASS','controls_executed':0,
                        'observation_backend':observation_backend,'policy_forward_s':query_s,
                        'gpu_free_mib':free/1024**2,'gpu_total_mib':total/1024**2,
                        'peak_allocated_mib':torch.cuda.max_memory_allocated()/1024**2,
                        'finite_policy_chunk':True if command_source is None else None,
                        'finite_command_chunk':True,
                        'scope':'First real policy query reused as the first episode chunk' if command_source is None
                            else 'Command-source proposal captured before execution; feedback sources refine each actual control; no neural policy forward'})
            action = queue.popleft()
            if command_source is not None and hasattr(command_source,'refine'):
                # Read current pose at20Hz; RGB/action-chunk recording remains at2.5Hz.
                pose=np.r_[data.site_xpos[int(robot.eef_site_id)],
                    np.asarray(env.sim.data.get_body_xquat(robot.robot_model.eef_name))[[1,2,3,0]]]
                action=command_source.refine(step,action,pose)
                if np.asarray(action).shape!=(7,)or not np.isfinite(action).all():
                    raise ValueError('Feedback source returned an invalid executed command')
            _, reward, done, _ = env.step(action.tolist())
            predicate = bool(env.env._check_success())
            if bool(done) != predicate:
                raise ValueError('Environment done differs from original success predicate')
            goal_predicates=original_goal_diagnostics(env.env,predicate)
            actions.append(action.copy())
            qpos.append(np.asarray(data.qpos).copy())
            qvel.append(np.asarray(data.qvel).copy())
            trace.append({'control': step + 1, 'original_done': bool(done), 'original_predicate': predicate, 'original_goal_predicates':goal_predicates,'reward': float(reward), 'time': float(data.time)})
            image = capture('agentview',step+1)
            image_stamp=(step+1,float(data.time))
            frame(image, step + 1, 'post_action', done)
            if (step + 1) % 80 == 0:
                dump(output / 'progress.json', {'status': 'RUNNING', 'case': case['id'], 'init': state_id, 'controls': step + 1, 'elapsed_s': time.perf_counter() - started})
            if done:
                break
        Image.fromarray(image[::-1, ::-1]).save(output / 'terminal.png')
        terminal_qpos, terminal_time = np.asarray(data.qpos).copy(), float(data.time)
        terminal_image_sha = hashlib.sha256(image.tobytes()).hexdigest()
        for _ in range(20):
            frame(image, len(actions), 'frozen_hold', done)
        assert np.array_equal(data.qpos, terminal_qpos) and float(data.time) == terminal_time
        assert all(f['raw_image_sha256'] == terminal_image_sha for f in frames[-21:])
        writer.close()
        writer = None
        assert all(sha(path) == value for path, value in predicates.items())
        result = {'status': 'PASS', 'case': case['id'], 'condition': scene_condition, 'suite': suite_name, 'task_index': index, 'language': language, 'init_state_id': state_id, 'init_state_sha256': initial_sha, 'success': bool(done), 'controls': len(actions), 'policy_horizon': limits[suite_name], 'exit_reason': ending_reason(bool(done), predicate, len(actions), limits[suite_name]), 'seed': case['seed'], 'env_seed': case['env_seed'], 'wait_controls': 10, 'elapsed_s': time.perf_counter() - started, 'video_fps': 20, 'video_frames': len(frames), 'frozen_hold_frames': 20, 'terminal_image_sha256': terminal_image_sha, 'terminal_hold_matches_last_action': True, 'predicate_sha256': predicates, 'bddl_sha256': sha(bddl), 'scene_bundle_sha256': scene_identity, 'checkpoint': identity, 'policy_queries': len(queries), 'scope': 'bounded native-MuJoCo fixed-policy diagnostic; Gaussian policy rendering and GPU/MJWarp physics are separate consumers'}
        np.savez_compressed(output / 'trajectory.npz', actions=np.asarray(actions), qpos=np.asarray(qpos), qvel=np.asarray(qvel))
        dump(output / 'trace.json', trace)
        dump(output / 'frames.json', frames)
        dump(output / 'queries.json', queries)
        rgb_save_attempted = True
        query_rgb.save(output / 'query-observations.npz')
        result['query_rgb_file'] = 'query-observations.npz'
        result['query_rgb_queries'] = len(query_rgb.records)
        result.update(device=device_identity(torch))
        result.update(observation_backend=observation_backend,peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2,
            reuse_video_main=reuse_video_main,main_video_frame_reuses=main_reuses,capture=capture_stats,
            scope='Native MuJoCo physics with configured observation backend; robot MJWarp physics and real deployment have separate evidence')
        result['original_goal_predicates']=goal_predicates
        result['wait_controls']=wait_controls
        if command_source is not None:
            result.update(command_source=command_source.metadata,command_contract=command_source.metadata['command_contract'],
                supervision_type=command_source.metadata.get('supervision_type','recorded_command_proposal_rollout'),model_loads=0,
                command_queries=len(queries),policy_queries=0,
                initialization_source='recorded demonstration first state, applied once; subsequent states are current simulation',
                source_pretraining_exposure='Recorded task demonstrations may overlap the downstream public model pretraining')
            if hasattr(command_source,'feedback_trace'):
                dump(output/'feedback.json',command_source.feedback_trace)
        if camera_condition is not None:result['observation_camera']=camera_condition
        if observer is not None:result['gaussian_artifact_sha256']=observer.binding['artifact_sha256']
        result['image_schedule']=image_schedule.report()
        dump(output / 'result.json', result)
        dump(output / 'progress.json', {'status': 'PASS', 'case': case['id'], 'init': state_id, 'controls': len(actions)})
        print(json.dumps({'case': case['id'], 'init': state_id, 'success': bool(done), 'controls': len(actions), 'elapsed_s': result['elapsed_s']}), flush=True)
        return result
    finally:
        try:
            if not rgb_save_attempted:
                query_rgb.save(output / 'query-observations.npz')
        finally:
            try:
                if writer is not None:
                    writer.close()
            finally:
                try:
                    if observer is not None:observer.close()
                finally:
                    try:
                        if image_schedule is not None:image_schedule.close()
                    finally:env.close()

