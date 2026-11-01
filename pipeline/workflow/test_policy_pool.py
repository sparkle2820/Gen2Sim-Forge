"""Exercise real child-process IPC and cleanup with a tiny deterministic consumer."""
import os
from pathlib import Path
import sys

import pytest

from workflow.engine import Context,WorkflowError,read_json,write_json
from workflow.policy_pool import PolicyWorker,ACTIVE,policy_workers


@pytest.fixture
def child(tmp_path):
    package=tmp_path/'code/workflow';package.mkdir(parents=True)
    (package/'__init__.py').write_text('')
    source=Path(__file__).parent
    for name in ['engine.py','resident_policy_worker.py']:(package/name).write_bytes((source/name).read_bytes())
    (package/'consumer_worker.py').write_text('''from pathlib import Path
from .engine import write_json
def evaluate(request,*,resident):
 if request.get('fail'):raise ValueError('declared fixture failure')
 loads=0 if resident else 1
 resident['loaded']=True
 write_json(Path(request['output'])/'evaluation.json',{'status':'COMPLETED','model_loads':loads})
''')
    env=dict(os.environ,PYTHONPATH=str(package.parent))
    profile={'python':sys.executable,'device_index':0,'base_ref':'fixed@revision'}
    def request(pool,name,**extra):
        out=tmp_path/name;out.mkdir()
        p=extra.pop('profile',profile)
        data={'runtime':p,'output':str(out),'cases':[{'arm':'base'}],**extra}
        pool.evaluate(data,Context(tmp_path,out,'learning_diagnostic'),env)
        return read_json(out/'evaluation.json')
    return profile,request


def test_same_profile_reuses_one_child_and_profile_switch_reaps_previous(child,tmp_path):
    profile,request=child;pool=PolicyWorker(tmp_path/'workers')
    try:
        assert request(pool,'first')['model_loads']==1
        first=pool.process
        assert request(pool,'second')['model_loads']==0 and pool.process is first
        assert request(pool,'other_device',profile=dict(profile,device_index=1))['model_loads']==1
        assert first.poll()==0 and pool.process.pid!=first.pid
    finally:pool.release()
    assert pool.process is None
    assert sum(x['event']=='started'for x in pool.events)==2
    assert sum(x['event']=='stopped'for x in pool.events)==2


def test_exclusive_stage_releases_and_failure_preserves_next_independent_request(child,tmp_path):
    _,request=child;pool=PolicyWorker(tmp_path/'workers')
    try:
        request(pool,'first');process=pool.process
        pool.before_operation('import_bundle');assert pool.process is process
        pool.before_operation('extract_oft_action_features');assert pool.process is None and process.poll()==0
        with pytest.raises(WorkflowError,match='fixture failure'):request(pool,'failed',fail=True)
        assert pool.process is None
        assert request(pool,'last')['model_loads']==1
    finally:pool.release()


def test_job_context_restores_owner_and_reaps_on_exception(child,tmp_path):
    _,request=child
    with pytest.raises(RuntimeError):
        with policy_workers('job',tmp_path/'workers')as pool:
            request(pool,'first');process=pool.process;assert ACTIVE.get()is pool
            raise RuntimeError('job interrupted')
    assert ACTIVE.get()is None and process.poll()==0
    with policy_workers('request',tmp_path/'unused')as pool:assert pool is None
    assert not(tmp_path/'unused').exists()


def test_job_lifetime_configuration_is_explicit(tmp_path):
    from workflow.job import job_document
    p=tmp_path/'job.json';write_json(p,{'schema':'gen2sim_job_v1','workflow':{},'items':[{}],
        'execution':{'policy_worker_lifetime':'forever'}})
    with pytest.raises(WorkflowError,match='request or job'):job_document(p)
