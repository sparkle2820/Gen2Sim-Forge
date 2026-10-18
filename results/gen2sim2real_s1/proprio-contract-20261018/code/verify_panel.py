"""Independently recompute paired task labels, trajectories and video time."""
from __future__ import annotations
import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image

def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def boxes(data,start=0,end=None):
    end=len(data) if end is None else end
    while start+8<=end:
        size,tag=struct.unpack_from('>I4s',data,start);head=8
        if size==1:size=struct.unpack_from('>Q',data,start+8)[0];head=16
        if size==0:size=end-start
        assert size>=head and start+size<=end
        yield tag,start+head,start+size;start+=size
def child(data,parent,tag):
    values=[(a,b) for t,a,b in boxes(data,*parent) if t==tag];assert len(values)==1;return values[0]
def media(path):
    data=path.read_bytes();moov=child(data,(0,len(data)),b'moov');tracks=[]
    for tag,a,b in boxes(data,*moov):
        if tag!=b'trak':continue
        mdia=child(data,(a,b),b'mdia');hdlr=child(data,mdia,b'hdlr')[0]
        if data[hdlr+8:hdlr+12]!=b'vide':continue
        mdhd=child(data,mdia,b'mdhd')[0]
        scale,duration=struct.unpack_from('>II',data,mdhd+12) if data[mdhd]==0 else struct.unpack_from('>IQ',data,mdhd+20)
        stsz=child(data,child(data,child(data,mdia,b'minf'),b'stbl'),b'stsz')[0]
        frames=struct.unpack_from('>I',data,stsz+8)[0]
        tracks.append({'frames':frames,'fps':frames*scale/duration,'duration_s':duration/scale})
    assert len(tracks)==1;return tracks[0]

def inside(position,rotation,size,point):
    extent=np.abs(np.asarray(rotation)@np.asarray(size))
    low=np.asarray(position)-extent;low[2]-=.01
    high=np.asarray(position)+extent
    return bool(np.all(np.asarray(point)>low)&np.all(np.asarray(point)<high))

def verify(root,partial=False):
    protocol=read(root/'protocol.json');rows=read(root/'panel/episodes.json')
    expected={(aid,index,arm) for aid in protocol['assets'] for index in protocol['initial_state_indices'] for arm in ['native','gs']}
    keys={(r['asset'],r['state_id'],r['arm']) for r in rows}
    assert len(keys)==len(rows)
    if partial:
        assert keys and keys<=expected
        assert all((aid,index,'native') in keys and (aid,index,'gs') in keys for aid,index,_ in keys)
    else:assert len(rows)==20 and keys==expected
    checks=[];calls=0;controls=0
    for row in rows:
        directory=root/'panel'/f"{row['asset']}_i{row['state_id']:02d}"/row['arm']
        actual=read(directory/'result.json');assert actual==row
        steps=[];predicate_count=0
        for line in (directory/'trace.jsonl').read_text().splitlines():
            record=json.loads(line)
            assert record['asset']==row['asset'] and record['arm']==row['arm'] and record['init_state_index']==row['state_id']
            if record['kind']=='in_box':
                value=inside(record['position'],record['rotation'],record['size_half_extent'],record['other_position'])
                assert value==record['official_result']==record['recomputed_result']
                predicate_count+=1
            else:
                assert record['kind']=='step' and record['step_index']==len(steps) and record['phase']=='policy'
                assert {'alphabet_soup_1','tomato_sauce_1','basket_1'}<=set(record['objects'])
                region=record['regions']['basket_1_contain_region']
                goal=all(inside(region['position'],region['rotation'],row['site_half_extent'],record['objects'][key]['position']) for key in ['alphabet_soup_1','tomato_sauce_1'])
                assert goal==record['done'],'Official done differs from both original task goals'
                steps.append(record)
        n=len(steps);assert n==row['policy_controls']
        assert all(not r['done'] for r in steps[:-1]) and bool(steps[-1]['done'])==row['success']
        assert row['exit_reason']==('first_official_done' if row['success'] else 'policy_horizon')
        assert row['success'] or n==protocol['policy_horizon']
        assert np.allclose(np.diff([r['time_s'] for r in steps]),.05,rtol=0,atol=1e-10)
        frames=read(directory/'frames.json');video=media(directory/'episode.mp4')
        assert len(frames)==video['frames']==row['video_frames']==n+1+protocol['terminal_hold_frames']
        assert abs(video['fps']-20)<1e-9 and frames[0]['phase']=='initial'
        for index,record in enumerate(steps,1):
            frame=frames[index];assert frame['phase']=='post_action' and frame['control_step']==index
            assert frame['time_s']==record['time_s'] and frame['official_done']==record['done']
        terminal=frames[n]
        assert all(f['phase']=='frozen_hold' and f['time_s']==terminal['time_s'] and f['raw_image_sha256']==terminal['raw_image_sha256'] for f in frames[n+1:])
        assert sha(directory/'episode.mp4')==row['video_sha256'] and sha(directory/'terminal.png')==row['terminal_png_sha256']
        terminal_pixels=np.asarray(Image.open(directory/'terminal.png').convert('RGB'))
        assert hashlib.sha256(np.ascontiguousarray(terminal_pixels[::-1,::-1]).tobytes()).hexdigest()==terminal['raw_image_sha256']
        with np.load(directory/'trajectory.npz') as data:
            # NPZ members decompress on each indexing operation; cache once per episode.
            data={name:data[name] for name in data.files}
            assert sha(directory/'trajectory.npz')==row['trajectory_sha256']
            assert data['actions'].shape==(n,7) and np.isfinite(data['actions']).all()
            np.testing.assert_array_equal(data['actions'],[s['action'] for s in steps])
            assert data['policy_main'].shape[1:]==data['policy_wrist'].shape[1:]==(256,256,3)
            assert len(data['predictions'])==len(row['queries'])==(n+7)//8
            for query_index,query in enumerate(row['queries']):
                assert query['control_step']==query_index*8
                for key,array in [('main',data['policy_main'][query_index]),('wrist',data['policy_wrist'][query_index]),('proprio',data['proprio'][query_index])]:
                    assert hashlib.sha256(array.tobytes()).hexdigest()==query[key+'_sha256']
            predicted=data['predictions'].reshape(-1,7)[:n]
            np.testing.assert_array_equal(predicted,data['actions'])
        assert row['first_vision_input'][0]['shape']==[1,12,224,224]
        with np.load(directory/'first-vision-input.npz') as data:assert hashlib.sha256(data['raw_bytes'].tobytes()).hexdigest()==row['first_vision_input'][0]['sha256']
        controls+=n;calls+=predicate_count
        checks.append({'asset':row['asset'],'state_id':row['state_id'],'arm':row['arm'],'success':row['success'],'controls':n,
                       'video':video,'initial_complete_state_sha256':row['initial_complete_state_sha256'],'predicate_calls':predicate_count})
    pairs=[]
    for aid in protocol['assets']:
        for state in protocol['initial_state_indices']:
            if (aid,state,'native') not in keys:continue
            a=next(r for r in rows if r['asset']==aid and r['state_id']==state and r['arm']=='native')
            b=next(r for r in rows if r['asset']==aid and r['state_id']==state and r['arm']=='gs')
            assert a['initial_complete_state_sha256']==b['initial_complete_state_sha256']
            shared=read(root/'panel'/f'{aid}_i{state:02d}'/'shared-state.json')
            assert shared['sha256']==a['initial_complete_state_sha256']
            assert hashlib.sha256(json.dumps(shared['state'],sort_keys=True,separators=(',',':')).encode()).hexdigest()==shared['sha256']
            with np.load(root/'panel'/f'{aid}_i{state:02d}'/'shared-state.npz') as state_values:
                for key in ['integration','qacc']:
                    assert hashlib.sha256(state_values[key].tobytes()).hexdigest()==shared['state'][key]['sha256']
            pairs.append({'asset':aid,'state_id':state,'native':a['success'],'gs':b['success'],'shared_sha256':shared['sha256']})
    smoke=read(root/'smoke/result.json');assert len(smoke['preflight'])==2
    for check in smoke['preflight']:
        assert check['status']=='PASS' and check['native_repeat_qpos_max_abs']==check['GS_same_action_qpos_max_abs']==0
        base=root/'smoke'/f"{check['asset']}_i{protocol['preflight_state']:02d}"
        with np.load(base/'native/trajectory.npz') as a,np.load(base/'native_repeat/trajectory.npz') as b,np.load(base/'gs_replay/trajectory.npz') as c:
            np.testing.assert_array_equal(a['actions'],b['actions']);np.testing.assert_array_equal(a['actions'],c['actions'])
            np.testing.assert_array_equal(a['qpos'],b['qpos']);np.testing.assert_array_equal(a['qpos'],c['qpos'])
    return {'status':'PASS','partial_validation':partial,'episodes':len(rows),'pairs':len(pairs),'policy_controls':controls,'predicate_calls':calls,'predicate_disagreements':0,
            'post_action_video_and20fps':'PASS','same_initial_state_all_pairs':True,'checks':checks,'paired_outcomes':pairs}

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);parser.add_argument('output',type=Path);parser.add_argument('--partial',action='store_true');args=parser.parse_args()
    result=verify(args.root,args.partial);args.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ['checks','paired_outcomes']}))
