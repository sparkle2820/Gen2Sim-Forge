"""Export an installed semantic LIBERO task with original runtime and predicates."""
import hashlib
import inspect
import importlib.util
import json
import re
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def goal_asset_slot(names,bddl_text,semantic_object):
    """Use the original goal referent; unrelated mugs remain distractors."""
    clean=re.sub(r';[^\n]*','',bddl_text).lower()
    if '(:goal' not in clean:raise ValueError('Task BDDL has no goal expression')
    goal=clean.split('(:goal',1)[1]
    matches=[name for name in names if semantic_object.lower() in name.lower()
             and re.search(r'(?<![a-z0-9_])'+re.escape(name.lower())+r'(?![a-z0-9_])',goal)]
    if len(matches)!=1:
        raise ValueError('Expected one goal-bound asset referent: '+repr(matches))
    return matches[0]


def goal_mug_slot(names,bddl_text):
    return goal_asset_slot(names,bddl_text,'mug')


def export(root,settings,semantic_object='mug'):
    root=Path(root)
    if (root/'source.json').exists():
        existing=json.loads((root/'source.json').read_text())
        if existing.get('request') != {'settings':settings,'semantic_object':semantic_object}:
            raise ValueError('Task-source cache belongs to a different export request')
        if all((root/name).is_file() and (root/name).stat().st_size==identity['bytes']
               and sha(root/name)==identity['sha256'] for name,identity in existing['files'].items()):
            return existing
        raise ValueError('Task-source cache has changed members; choose a fresh workspace')
    import mujoco
    import numpy as np
    from PIL import Image
    from libero.libero import benchmark,get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    import libero.libero.envs.bddl_base_domain as domain
    import libero.libero.envs.objects.site_object as sites
    from workflow.mesh_nodes import _visual_points
    root.mkdir(parents=True,exist_ok=True)
    suite=benchmark.get_benchmark_dict()[settings['suite']]()
    task=suite.get_task(settings['index'])
    from .evaluation_contract import suite_horizons
    runner=importlib.util.find_spec('experiments.robot.libero.run_libero_eval')
    if runner is None or runner.origin is None:raise ValueError('Installed original LIBERO policy runner is absent')
    policy_horizon=suite_horizons(Path(runner.origin).read_text())[settings['suite']]
    if semantic_object.replace('_',' ') not in task.language.lower():
        raise ValueError('Asset class differs from the task language')
    bddl=Path(get_libero_path('bddl_files'))/task.problem_folder/task.bddl_file
    env=OffScreenRenderEnv(bddl_file_name=str(bddl),camera_heights=256,camera_widths=256,
                          control_freq=20,horizon=policy_horizon)
    try:
        env.seed(settings['env_seed']);env.env.reset()
        bank=np.asarray(suite.get_task_init_states(settings['index'])[settings['initial_state_index']])
        obs=env.set_init_state(bank)
        for _ in range(10):obs,_,_,_=env.step([0,0,0,0,0,0,-1])
        model=getattr(env.sim.model,'_model',env.sim.model)
        data=getattr(env.sim.data,'_data',env.sim.data)
        slot=goal_asset_slot(list(env.env.objects_dict),bddl.read_text(),semantic_object)
        obj=env.env.objects_dict[slot];body=obj.root_body
        bid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,body)
        R=data.xmat[bid].reshape(3,3)
        points=_visual_points(model,bid)@R.T
        slot_record={'slot':slot,'body':body,'visual_world_axis_bounds':np.array([points.min(0),points.max(0)]).tolist(),
                     'selection':'Unique semantic object explicitly referenced in the original BDDL goal; distractors preserved',
                     'mass_kg':float(model.body_mass[bid]),'diaginertia_kg_m2':model.body_inertia[bid].tolist(),
                     'source_body_rotation_world':R.tolist(),'object_class':type(obj).__name__,
                     'physical_provenance':'Original benchmark slot priors, retained as controlled assumptions'}
        tree=ET.ElementTree(ET.fromstring(env.env.model.get_xml()))
        compiler=tree.getroot().find('compiler')
        dirs={key:compiler.get(key,'') if compiler is not None else '' for key in ('meshdir','texturedir')}
        mapping={};sources={}
        for node in tree.getroot().iter():
            if 'file' not in node.attrib:continue
            path=Path(node.get('file'))
            if not path.is_absolute():
                prefix=Path(dirs['texturedir' if node.tag=='texture' else 'meshdir'])
                if not prefix.is_absolute():raise ValueError('Unresolved scene dependency')
                path=prefix/path
            path=path.resolve(strict=True)
            if str(path) not in mapping:
                name=f'files/{len(mapping):04d}{path.suffix.lower()}'
                target=root/name;target.parent.mkdir(exist_ok=True)
                shutil.copyfile(path,target);mapping[str(path)]=name
                sources[name]={'original_path':str(path),'sha256':sha(path)}
            node.set('file',mapping[str(path)])
        if compiler is not None:
            for key in ('meshdir','texturedir'):compiler.attrib.pop(key,None)
            compiler.set('strippath','false')
        tree.write(root/'scene.xml',encoding='unicode')
        flag=mujoco.mjtState.mjSTATE_INTEGRATION
        integration=np.empty(mujoco.mj_stateSize(model,flag))
        mujoco.mj_getState(model,data,integration,flag)
        np.savez_compressed(root/'initial-state.npz',integration=integration,qacc=data.qacc.copy(),qpos=data.qpos.copy())
        np.save(root/'initial-bank-state.npy',bank)
        shutil.copyfile(bddl,root/'task.bddl')
        Image.fromarray(obs['agentview_image']).save(root/'initial-main.png')
        Image.fromarray(obs['robot0_eye_in_hand_image']).save(root/'initial-wrist.png')
        reloaded=mujoco.MjModel.from_xml_path(str(root/'scene.xml'))
        fields=('body_mass','body_inertia','body_pos','body_quat','body_ipos','body_iquat',
                'geom_pos','geom_quat','geom_size','geom_friction','mesh_vert','mesh_face',
                'cam_pos','cam_quat','actuator_ctrlrange','actuator_gainprm','actuator_biasprm')
        differences={k:float(np.max(np.abs(getattr(model,k)-getattr(reloaded,k)))) if getattr(model,k).size else 0. for k in fields}
        if any(v>1e-10 for v in differences.values()):raise ValueError(differences)
        (root/'compile-diagnostics.json').write_text(json.dumps(differences,indent=2))
        (root/'slot.json').write_text(json.dumps(slot_record,indent=2))
        doc={'schema':'gen2sim_scene_source_v1','allowed_uses':['physics_diagnostic','training_input_smoke','learning_diagnostic'],
             'request':{'settings':settings,'semantic_object':semantic_object},
             'public_release':'HOLD','source_kind':'existing_installed_LIBERO_task_scene',
             'units':'m','frame':'MuJoCo world, +Z up','visual':'native mesh and textures',
             'mjcf':'scene.xml','initial_state':'initial-state.npz','initial_bank_state':'initial-bank-state.npy','bddl':'task.bddl',
             'task':dict(settings,language=task.language,wait_controls=10,control_frequency_hz=20,
                         policy_horizon_controls=policy_horizon,image_resolution=256),
             'semantic_modules':{m.__name__:sha(Path(inspect.getfile(m))) for m in (domain,sites)},
             'source_runtime':{'mujoco':mujoco.__version__,'model_nq':model.nq,'model_nv':model.nv,'model_nu':model.nu},
             'source_files':sources,'compiled_model_array_differences':differences,'target_slot':slot_record,
             'files':{p.relative_to(root).as_posix():{'bytes':p.stat().st_size,'sha256':sha(p)}
                      for p in sorted(root.rglob('*')) if p.is_file()}}
        (root/'source.json').write_text(json.dumps(doc,indent=2)+'\n')
        return doc
    finally:
        env.close()


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    request=json.loads(args.request.read_text())
    export(args.output,request['settings'],request['semantic_object'])
