"""Execute recorded demo commands once from source initialization in current scene physics."""
import json
from pathlib import Path
import sys
import time

from .engine import read_json,write_json,sha256
from .command_sources import load_source,RecordedCommands


def run(request):
    import numpy as np
    import mujoco
    from .policy_evaluation import episode
    output=Path(request['output']);profile=request['runtime'];scene=Path(request['scene'])
    bundle=read_json(scene/'bundle.json')
    if mujoco.__version__!=bundle['source_runtime']['mujoco']:
        raise ValueError('Recorded proposals require the scene source MuJoCo version')
    source_path=Path(request['source']);source,payload=load_source(source_path)
    with np.load(payload,allow_pickle=False)as f:arrays={k:f[k]for k in f.files}
    started=time.monotonic();rows=[]
    feedback='feedback_gain'in request
    supervision='pose_feedback_proposal_rollout'if feedback else'recorded_command_proposal_rollout'
    arm='pose_feedback'if feedback else'recorded_proposal'
    for case in request['cases']:
        demo=case['demo_id'];meta=source['demos'][str(demo)]
        actions=arrays['actions_'+str(demo)];initial=arrays['initial_'+str(demo)]
        if sha256(source_path)!=request.get('source_sha256',sha256(source_path)):
            raise ValueError('Proposal source changed')
        metadata=dict(meta,source_manifest_sha256=sha256(source_path),
            source_hdf5_sha256=source['source_hdf5_sha256'],source_kind='recorded_demonstration_commands',
            demo_id=demo,initial_state_array_sha256=__import__('hashlib').sha256(initial.tobytes()).hexdigest())
        if feedback:
            from .pose_feedback import PoseFeedbackCommands
            controller=PoseFeedbackCommands(actions,arrays['eef_pos_'+str(demo)],arrays['eef_quat_xyzw_'+str(demo)],
                metadata,source['controller'],request['feedback_gain'])
        else:controller=RecordedCommands(actions,metadata,source['controller'])
        value=dict(case,initial_state=demo,arm=arm,suite=source['task']['suite'],
            task_index=source['task']['index'],scene=str(scene))
        folder=output/'episodes'/case['id'];folder.mkdir(parents=True,exist_ok=True)
        try:
            result=episode(None,value,folder,profile,command_source=controller,initial_state=initial,wait_controls=0)
            rows.append({'id':case['id'],'arm':arm,'execution_status':'COMPLETED',
                'task_success':result['success'],'controls':result['controls'],'seed':case['seed'],
                'initial_state':demo,'initialization_source':'recorded_demonstration_first_state',
                'source_demo_id':demo,'result':str((folder/'result.json').relative_to(output)),
                'observation_backend':result['observation_backend']})
        except Exception as exc:
            import traceback
            write_json(folder/'failure.json',{'error_type':type(exc).__name__,'error':str(exc),'traceback':traceback.format_exc()})
            rows.append({'id':case['id'],'arm':arm,'execution_status':'FAILED',
                'initial_state':demo,'seed':case['seed'],'error_type':type(exc).__name__})
        report={'schema':'gen2sim_policy_evaluation_v1','status':'RUNNING','cases':rows,
            'supervision_type':supervision}
        write_json(output/'evaluation.json',report)
    complete=all(r['execution_status']=='COMPLETED'for r in rows)
    write_json(output/'evaluation.json',{'schema':'gen2sim_policy_evaluation_v1',
        'status':'COMPLETED'if complete else'PARTIAL','task_success':all(r['task_success']for r in rows)if complete else None,
        'attempted_cases':len(rows),'completed_cases':sum(r['execution_status']=='COMPLETED'for r in rows),
        'successful_cases':sum(r.get('task_success')is True for r in rows),
        'failed_task_cases':sum(r.get('task_success')is False for r in rows),'cases':rows,
        'model_loads':0,'neural_policy_queries':0,'wall_s':time.monotonic()-started,
        'supervision_type':supervision,
        'supervision_scope':('Recorded pre-action end-effector reference with current20Hz pose feedback; privileged simulation proprioception, fixed reference clock, original gripper timing; source dataset/pretraining exposure retained'if feedback else
            'Fixed recorded command proposals re-executed in current scene physics, state initialized once; source dataset/pretraining exposure retained'),
        'source_manifest_sha256':sha256(source_path),'scene_bundle_sha256':sha256(scene/'bundle.json'),
        'runtime':{'mujoco':mujoco.__version__,'command_source':'recorded_demonstration','profile_host':profile['host']}})


if __name__=='__main__':run(read_json(Path(sys.argv[1])))
