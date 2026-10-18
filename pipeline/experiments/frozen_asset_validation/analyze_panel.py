"""Summarize the predeclared matched panel, retaining task-level dependence."""
from __future__ import annotations
import argparse,csv,json,random,statistics,re
from pathlib import Path


def analyze(rows,protocol):
    arms=['O','D3t_rebuild_frozen']
    keyed={(r['arm'],r['task_id'],r['init_state_index']):r for r in rows}
    expected={(a,t,i) for a in arms for t in range(10) for i in range(10,15)}
    if set(keyed)!=expected or len(rows)!=100 or any(r['status']!='COMPLETE' for r in rows):
        raise ValueError('complete frozen 100-episode panel required')
    expected_hashes={(t['task_id'],i):h for t in protocol['tasks']
                     for i,h in zip(protocol['comparison']['initial_state_indices'],t['state_sha256_10_14'])}
    for r in rows:
        value=r['success']
        if not (type(value) is bool or (type(value) is int and value in (0,1))):
            raise ValueError('success must be boolean or integer zero/one')
        if not re.fullmatch('[0-9a-f]{64}',r['init_state_sha256']):
            raise ValueError('initial state requires a SHA256 identity')
        if r['init_state_sha256']!=expected_hashes[r['task_id'],r['init_state_index']]:
            raise ValueError('initial state differs from frozen protocol')
    pairs=[]
    for task in range(10):
        for initial in range(10,15):
            o,d=(keyed[a,task,initial] for a in arms)
            if o['init_state_sha256']!=d['init_state_sha256']:
                raise ValueError('paired initial states differ')
            pairs.append({'task_id':task,'init_state_index':initial,'O':int(o['success']),
                          'D3t_rebuild_frozen':int(d['success']),'difference':int(d['success'])-int(o['success'])})
    tasks=[]
    for t in range(10):
        taskpairs=[r for r in pairs if r['task_id']==t]
        tasks.append({'task_id':t,'pairs':5,'O_successes':sum(r['O'] for r in taskpairs),
                      'D3t_successes':sum(r['D3t_rebuild_frozen'] for r in taskpairs),
                      'difference':statistics.mean(r['difference'] for r in taskpairs)})
    rng=random.Random(7)
    samples=sorted(statistics.mean(rng.choice(tasks)['difference'] for _ in range(10)) for _ in range(10000))
    summary={'status':'COMPLETE','episodes':100,'matched_pairs':50,'task_clusters':10,
             'by_arm':{a:{'successes':sum(r[a] for r in pairs),'episodes':50} for a in arms},
             'paired_counts':{k:sum(bool(r['O'])==o and bool(r['D3t_rebuild_frozen'])==d for r in pairs)
                              for k,o,d in [('both_success',True,True),('O_only',True,False),('D3t_only',False,True),('both_failure',False,False)]},
             'D3t_minus_O':statistics.mean(r['difference'] for r in pairs),
             'paired_task_bootstrap_95_percentile':[samples[249],samples[9749]],
             'bootstrap':{'seed':7,'replicates':10000,'unit':'paired task cluster, retain all five initial states'},
             'interval_interpretation':'95% task-composition sensitivity interval for the fixed ten-task panel',
             'scope':'Fixed 10-task panel; jointly replaced visual, texture and collision; comparison does not establish noninferiority.'}
    return summary,pairs,tasks


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('episodes',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--protocol',type=Path,required=True);a=p.parse_args()
    summary,pairs,tasks=analyze(json.loads(a.episodes.read_text()),json.loads(a.protocol.read_text()))
    a.output.mkdir(parents=True,exist_ok=True)
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2))
    for name,rows in [('paired-episodes.csv',pairs),('task-summary.csv',tasks)]:
        with (a.output/name).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    print(json.dumps(summary))
