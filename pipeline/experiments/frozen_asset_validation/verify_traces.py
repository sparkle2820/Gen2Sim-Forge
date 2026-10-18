"""Check trace/ledger admission without changing any official outcome."""
from __future__ import annotations
import argparse,hashlib,json,math
from pathlib import Path


def verify_episode(path: Path, episode: dict) -> dict:
    steps=0;predicates=0;last_time=None;policy_done=False
    expected_key={k:episode[k] for k in ['arm','task_id','init_state_index','episode_id']}
    with path.open(encoding='utf-8') as stream:
        for line_no,line in enumerate(stream,1):
            r=json.loads(line)
            if any(r[k]!=v for k,v in expected_key.items()):
                raise ValueError(f'{path}:{line_no}: episode identity mismatch')
            if r['kind']=='step':
                if r['step_index']!=steps:
                    raise ValueError(f'{path}:{line_no}: duplicate/missing control step')
                if set(r['objects'])!=set(episode['goal_bodies']) or set(r['regions'])!=set(episode['goal_sites']):
                    raise ValueError(f'{path}:{line_no}: incomplete goal geometry')
                if len(r['action'])!=7 or not all(math.isfinite(x) for x in r['action']):
                    raise ValueError('invalid recorded action')
                if last_time is not None and abs(r['time_s']-last_time-.05)>1e-6:
                    raise ValueError('control-step time increment differs from 20 Hz contract')
                last_time=r['time_s']
                if r['phase']=='policy' and r['done']:policy_done=True
                for kind in ['objects','regions']:
                    for pose in r[kind].values():
                        if len(pose['position'])!=3 or not all(math.isfinite(x) for x in pose['position']):
                            raise ValueError('invalid object/region position')
                        flat=[x for row in pose['rotation'] for x in row]
                        if len(flat)!=9 or not all(math.isfinite(x) for x in flat):
                            raise ValueError('invalid object/region rotation')
                steps+=1
            elif r['kind']=='in_box':
                extent=[abs(sum(r['rotation'][axis][j]*r['size_half_extent'][j] for j in range(3))) for axis in range(3)]
                lower=[r['position'][j]-extent[j]-(.01 if j==2 else 0) for j in range(3)]
                upper=[r['position'][j]+extent[j] for j in range(3)]
                recomputed=all(lower[j]<r['other_position'][j]<upper[j] for j in range(3))
                if r['official_result']!=r['recomputed_result'] or r['official_result']!=recomputed:
                    raise ValueError('official predicate disagrees with saved diagnostic')
                predicates+=1
            else:
                raise ValueError(f'unknown trace record {r["kind"]}')
    if steps!=episode['control_steps']:
        raise ValueError('ledger/control-step count mismatch')
    if policy_done!=episode['success']:
        raise ValueError('ledger success differs from policy-phase returned done')
    if episode['policy_frames']!=steps-10:
        raise ValueError('frame count violates pre-action image contract')
    if not episode['success'] and steps!=530:
        raise ValueError('ordinary failed episode did not complete the frozen horizon')
    return {**expected_key,'steps':steps,'predicate_calls':predicates,
            'trace_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}


def verify_panel(directory: Path) -> dict:
    rows=json.loads((directory/'episodes.json').read_text())
    keys={(r['arm'],r['task_id'],r['init_state_index']) for r in rows}
    expected={(a,t,i) for a in ['O','D3t_rebuild_frozen'] for t in range(10) for i in range(10,15)}
    if len(rows)!=100 or keys!=expected or any(r['status']!='COMPLETE' for r in rows):
        raise ValueError('complete frozen 100-episode ledger required')
    checks=[]
    for r in rows:
        trace=directory/r['arm']/(r['episode_id']+'.jsonl')
        video=trace.with_suffix('.mp4')
        if not video.is_file() or video.stat().st_size==0:
            raise ValueError('episode video is absent or empty')
        checks.append(verify_episode(trace,r))
    return {'status':'PASS','episodes':100,'control_steps':sum(r['steps'] for r in checks),
            'predicate_calls':sum(r['predicate_calls'] for r in checks),'predicate_disagreements':0,
            'video_files':100,'checks':checks}


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('directory',type=Path);parser.add_argument('output',type=Path)
    args=parser.parse_args()
    result=verify_panel(args.directory)
    args.output.write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='checks'}))
