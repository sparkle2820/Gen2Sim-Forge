"""Frozen LIBERO asset comparison with explicit errors and restoration receipts."""
from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

from asset_transaction import checked_backup_diff, freeze_tree, run_asset_transaction, verify_frozen_tree
from episode_trace import EpisodeTrace, task_goal_geometry


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str))
    temporary.replace(path)


def load_module(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def strict_episode(cap, cfg, env, description, components, initial_state, emit, smoke_steps=0):
    """The installed OFT loop, with runtime exceptions propagated to the caller."""
    model, action_head, proprio, noisy, processor = components
    env.reset()
    obs = env.set_init_state(initial_state)
    queue = deque(maxlen=cfg.num_open_loop_steps)
    images = []
    horizon = smoke_steps or (cap.TASK_MAX_STEPS[cfg.task_suite_name] + cfg.num_steps_wait)
    resize = cap.get_image_resize_size(cfg) if not smoke_steps else None
    success = False
    for t in range(horizon):
        if smoke_steps or t < cfg.num_steps_wait:
            action = cap.get_libero_dummy_action(cfg.model_family)
            obs, reward, done, info = env.step(action)
            if smoke_steps:
                images.append(cap.get_libero_image(obs))
            continue
        observation, image = cap.prepare_observation(obs, resize)
        images.append(image)
        if not queue:
            queue.extend(cap.get_action(
                cfg, model, observation, description, processor=processor,
                action_head=action_head, proprio_projector=proprio,
                noisy_action_projector=noisy, use_film=cfg.use_film))
        action = cap.process_action(queue.popleft(), cfg.model_family)
        obs, reward, done, info = env.step(action.tolist())
        if done:
            success = True
            break
    return success, images


def validate_build_rows(rows, names):
    """Require visual, texture, collision and mass receipts before freezing a build."""
    if set(rows) != set(names):
        raise RuntimeError('asset build omitted a declared object')
    for name, row in rows.items():
        if not row.get('ok') or not row.get('loads') or not row.get('mass'):
            raise RuntimeError(f'incomplete built object: {name}')
        if row.get('visual', {}).get('texture_swapped') is not True:
            raise RuntimeError(f'texture contract failed: {name}')
        collision = row.get('collision', [])
        collision_names = [Path(result['xml']).name for result in collision]
        if len(collision_names) != len(set(collision_names)) or set(collision_names) != set(row['mass']):
            raise RuntimeError(f'collision XML coverage failed: {name}')
        for result in collision:
            if (type(result.get('hulls')) is not int or result['hulls'] <= 0
                    or type(result.get('removed')) is not int or result['removed'] <= 0
                    or result.get('note')):
                raise RuntimeError(f'collision contract failed: {name}/{result["xml"]}: {result}')
        for xml, mass in row['mass'].items():
            if ('error' in mass or not math.isfinite(mass['target']) or not math.isfinite(mass['got'])
                    or mass['target'] <= 0 or abs(mass['got'] / mass['target'] - 1) > 1e-3):
                raise RuntimeError(f'mass contract failed: {name}/{xml}: {mass}')


class Runner:
    def __init__(self, protocol: Path):
        self.protocol_path = protocol.resolve()
        self.p = json.loads(protocol.read_text())
        self.root = protocol.resolve().parent
        self.assets = Path(self.p['inputs']['assets'])
        self.backup = Path(self.p['inputs']['backup'])
        self.source = json.loads((self.root / 'd3t-source-manifest.json').read_text())
        self.names = sorted(self.source['objects'])
        sys.path.insert(0, self.p['inputs']['pipeline'])
        import _modpath
        _modpath.setup_remote()
        import libero_asset_backup as BK
        self.BK = BK
        self.scopes = [BK.object_dir(self.assets, n).relative_to(self.assets).as_posix() for n in self.names]
        self.original = self.root / 'frozen' / 'O'
        self.generated = self.root / 'frozen' / 'D3t_rebuild_frozen'
        self.status = {}

    def backup_diff(self):
        return checked_backup_diff(self.assets, self.backup, self.names,
                                   object_dir=self.BK.object_dir, diff_objects=self.BK.diff_objects)

    def restore(self):
        receipt = self.BK.restore(self.assets, self.backup, self.names)
        left = self.backup_diff()
        if (self.root/'frozen/O.json').exists():
            verify_frozen_tree(self.assets, self.manifest('O'))
        write_json(self.root/'restore.json', {'utc':str(datetime.now(timezone.utc)), 'receipt':receipt, 'differences':left})
        return 1 if left else 0

    def manifest(self, arm):
        return json.loads((self.root / 'frozen' / f'{arm}.json').read_text())

    def prepare(self):
        dirty = self.backup_diff()
        if dirty:
            raise RuntimeError(f'prepare refuses dirty runtime assets: {dirty}')
        if self.generated.exists() or self.original.exists():
            raise FileExistsError('frozen condition directory already exists; preserve its identity')
        for target in [self.original, self.generated]:
            for scope in self.scopes:
                shutil.copytree(self.assets/scope, target/scope)
        baseline = freeze_tree(self.assets, self.scopes)
        write_json(self.root/'frozen/O.json', baseline)
        verify_frozen_tree(self.original, baseline)
        source_ids = {}
        for name, spec in self.source['objects'].items():
            for field in ['mesh', 'texture']:
                path = Path(spec[field])
                source_ids[str(path)] = {'size':path.stat().st_size, 'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
        write_json(self.root/'source-identities.json', source_ids)
        GS = load_module('closure_gen_asset_swap', self.p['inputs']['pipeline']+'/experiments/gen_asset_swap.py')
        rc = GS.main(['swap','--assets',str(self.generated),'--backup',str(self.original),
                      '--manifest',str(self.root/'d3t-source-manifest.json'),
                      '--run-dir',str(self.root/'build'),'--workers','6'])
        if rc != 0:
            raise RuntimeError(f'isolated asset build failed: {rc}')
        rows=json.loads((self.root/'build/swap.json').read_text())
        validate_build_rows(rows, self.names)
        write_json(self.root/'frozen/D3t_rebuild_frozen.json', freeze_tree(self.generated,self.scopes))
        verify_frozen_tree(self.assets,baseline)
        write_json(self.root/'prepare-result.json', {'status':'COMPLETE','source_condition':'D3t recipe reconstructed',
                   'arms':['O','D3t_rebuild_frozen'],'objects':self.names,'scopes':self.scopes})

    def apply(self,arm):
        source=self.original if arm=='O' else self.generated
        manifest=self.manifest(arm)
        verify_frozen_tree(source,manifest)
        for name in manifest['files']:
            dst=self.assets/name
            dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(source/name,dst)
        verify_frozen_tree(self.assets,manifest)
        return 0

    def evaluate(self, smoke=False):
        cap=load_module('closure_official_eval',self.p['inputs']['evaluator'])
        from libero.libero import benchmark
        from libero.libero.envs.objects.site_object import SiteObject
        cfg=cap.GenerateConfig(pretrained_checkpoint=self.p['inputs']['checkpoint'],task_suite_name='libero_10',
                               num_trials_per_task=5,seed=7,use_wandb=False,local_log_dir=str(self.root/'logs'))
        for name,value in self.p['fixed_configuration'].items():
            if hasattr(cfg,name):
                setattr(cfg,name,value)
            elif name not in {'policy_horizon','env_seed','runtime_precision'}:
                raise ValueError(f'unknown frozen configuration field: {name}')
        if cap.TASK_MAX_STEPS[cfg.task_suite_name]!=self.p['fixed_configuration']['policy_horizon']:
            raise RuntimeError('installed policy horizon differs from frozen protocol')
        cap.validate_config(cfg)
        if not smoke:
            gate=json.loads((self.root/'smoke/result.json').read_text())
            if gate.get('status')!='COMPLETE' or gate.get('episodes')!=2 or not gate.get('restored'):
                raise RuntimeError('scientific evaluation requires a complete restored smoke')
        cap.set_seed_everywhere(cfg.seed)
        components=(None,)*5 if smoke else cap.initialize_model(cfg)
        output=self.root/('smoke' if smoke else 'evaluation')
        output.mkdir(exist_ok=False)
        identity={'config':vars(cfg),'mode':'instrumentation_smoke' if smoke else 'official_policy_panel',
                  'utc_start':str(datetime.now(timezone.utc)),
                  'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path(cap.__file__),Path(sys.modules[SiteObject.__module__].__file__)]}}
        if not smoke:
            model=components[0]
            identity['model_parameter_dtype']=str(next(model.parameters()).dtype)
            identity['model_parameter_device']=str(next(model.parameters()).device)
        write_json(output/'identity.json',identity)
        suite=benchmark.get_benchmark_dict()['libero_10']()
        if smoke:
            geometry={}
            for task_id in self.p['comparison']['task_ids']:
                env,_=cap.get_libero_env(suite.get_task(task_id),cfg.model_family,resolution=cfg.env_img_res)
                try:
                    env.seed(self.p['fixed_configuration']['env_seed'])
                    bodies,sites=task_goal_geometry(env)
                    geometry[task_id]={'bodies':bodies,'sites':sites}
                finally:
                    env.close()
            write_json(output/'all-task-geometry.json',geometry)
        if not smoke:
            for task_record in self.p['tasks']:
                bank=suite.get_task_init_states(task_record['task_id'])
                actual=[hashlib.sha256(bank[i].tobytes()).hexdigest()
                        for i in self.p['comparison']['initial_state_indices']]
                if actual!=task_record['state_sha256_10_14']:
                    raise RuntimeError(f"initial-state identity changed for task {task_record['task_id']}")
        tasks=[0] if smoke else self.p['comparison']['task_ids']
        states=[0] if smoke else self.p['comparison']['initial_state_indices']
        arms=self.p['comparison']['arms']
        results=[]
        for arm in arms:
            armout=output/arm
            armout.mkdir()
            def rollout_condition():
                cap.set_seed_everywhere(cfg.seed)
                for task_id in tasks:
                    task=suite.get_task(task_id)
                    initial=suite.get_task_init_states(task_id)
                    env,description=cap.get_libero_env(task,cfg.model_family,resolution=cfg.env_img_res)
                    try:
                        env.seed(self.p['fixed_configuration']['env_seed'])
                        import mujoco
                        native=getattr(env.sim.model,'_model',env.sim.model)
                        model_path=armout/f't{task_id:02d}_compiled.mjb'
                        mujoco.mj_saveModel(native,str(model_path),None)
                        write_json(armout/f't{task_id:02d}_physics.json',{
                            'compiled_model_sha256':hashlib.sha256(model_path.read_bytes()).hexdigest(),
                            'mujoco_version':mujoco.__version__,'timestep':float(native.opt.timestep),
                            'integrator':int(native.opt.integrator),'solver':int(native.opt.solver),
                            'iterations':int(native.opt.iterations),'body_mass':native.body_mass.tolist(),
                            'body_inertia':native.body_inertia.tolist()})
                        bodies,sites=task_goal_geometry(env)
                        if task_id==0 and not {'alphabet_soup_1','tomato_sauce_1','basket_1'}<=set(bodies):
                            raise RuntimeError(f'T1 goal mapping incomplete: {bodies}')
                        for index in states:
                            episode_id=f't{task_id:02d}_i{index:02d}'
                            key={'arm':arm,'task_id':task_id,'init_state_index':index,'episode_id':episode_id}
                            row={**key,'status':'RUNNING','started_utc':str(datetime.now(timezone.utc))}
                            write_json(armout/(episode_id+'.json'),row)
                            started=time.monotonic()
                            tracepath=armout/(episode_id+'.jsonl')
                            with tracepath.open('x') as stream:
                                def emit(record):
                                    stream.write(json.dumps(record,separators=(',',':'))+'\n')
                                with EpisodeTrace(env,key=key,body_names=bodies,site_names=sites,predicate_owner=SiteObject,
                                                  sink=emit,warmup_steps=12 if smoke else cfg.num_steps_wait) as trace:
                                    success,images=strict_episode(cap,cfg,env,description,components,initial[index],emit,12 if smoke else 0)
                                trace.raise_if_failed()
                            count=trace.step_index
                            if count==0 or (smoke and count!=12):
                                raise RuntimeError(f'incomplete episode steps: {count}')
                            import imageio.v2 as imageio
                            video=armout/(episode_id+'.mp4')
                            with imageio.get_writer(str(video),fps=30) as writer:
                                for image in images:
                                    writer.append_data(image)
                            row.update(status='COMPLETE',success=bool(success),control_steps=count,policy_frames=len(images),
                                       elapsed_s=time.monotonic()-started,goal_bodies=bodies,goal_sites=sites,
                                       init_state_sha256=hashlib.sha256(initial[index].tobytes()).hexdigest(),
                                       trace=str(tracepath),video=str(video))
                            write_json(armout/(episode_id+'.json'),row)
                            results.append(row)
                            write_json(output/'episodes.json',results)
                            print('EPISODE_COMPLETE',json.dumps({k:row[k] for k in ['arm','task_id','init_state_index','success','control_steps','elapsed_s']}),flush=True)
                    finally:
                        env.close()
                return True
            run_asset_transaction(preflight=self.backup_diff,mutate=lambda:self.apply(arm),evaluate=rollout_condition,
                                  restore=self.restore,diff=self.backup_diff,
                                  verify=lambda:verify_frozen_tree(self.assets,self.manifest(arm)))
        expected=len(arms)*len(tasks)*len(states)
        if len(results)!=expected or len({(r['arm'],r['task_id'],r['init_state_index']) for r in results})!=expected:
            raise RuntimeError('incomplete/duplicate evaluation panel')
        write_json(output/'result.json',{'status':'COMPLETE','episodes':len(results),
                  'by_arm':{a:{'episodes':sum(r['arm']==a for r in results),'successes':sum(r['success'] for r in results if r['arm']==a)} for a in arms},
                  'restored':not self.backup_diff(),'utc_end':str(datetime.now(timezone.utc))})


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--protocol',type=Path,required=True)
    p.add_argument('--mode',choices=['prepare','smoke','eval'],required=True)
    args=p.parse_args()
    runner=Runner(args.protocol)
    status=runner.root/(args.mode+'-status.json')
    write_json(status,{'status':'RUNNING','pid':os.getpid(),'mode':args.mode,'utc':str(datetime.now(timezone.utc))})
    try:
        if args.mode=='prepare':
            runner.prepare()
        else:
            runner.evaluate(smoke=args.mode=='smoke')
    except BaseException as exc:
        write_json(status,{'status':'FAILED','mode':args.mode,'error':repr(exc),'traceback':traceback.format_exc()})
        raise
    write_json(status,{'status':'COMPLETE','mode':args.mode,'utc':str(datetime.now(timezone.utc))})


if __name__=='__main__':
    main()
