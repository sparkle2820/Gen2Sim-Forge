"""Compare the fail-closed adapter against the installed official rollout loop."""
import ast
from collections import deque
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np

from frozen_asset_eval import strict_episode


class Env:
    def __init__(self, done_at=999, fail_at=None):
        self.steps=[]
        self.done_at,self.fail_at=done_at,fail_at
    def reset(self):
        self.steps=[]
    def set_init_state(self, value):
        return {'v':value}
    def step(self, action):
        if len(self.steps)==self.fail_at:
            raise RuntimeError('REAL_PHYSICS_ERROR')
        self.steps.append(list(action))
        return {'v':len(self.steps)},0.,len(self.steps)==self.done_at,{}


class AdapterTests(unittest.TestCase):
    def fixtures(self):
        cfg=SimpleNamespace(num_open_loop_steps=2,num_steps_wait=3,task_suite_name='libero_10',model_family='openvla',use_film=False)
        cap=SimpleNamespace(TASK_MAX_STEPS={'libero_10':7},get_libero_dummy_action=lambda _:np.zeros(7),
            get_image_resize_size=lambda _:224,prepare_observation=lambda o,r:(o,o['v']),
            get_action=lambda *a,**k:[np.ones(7),np.full(7,2)],process_action=lambda a,f:a,
            get_libero_image=lambda o:o['v'])
        return cap,cfg

    def official(self, cap):
        source=Path(__file__).parent/'protocol/run_libero_eval.py'
        node=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='run_episode')
        node.returns=None
        for arg in node.args.args:
            arg.annotation=None
        node.args.kwonlyargs=[]
        ns=dict(vars(cap),deque=deque,NUM_ACTIONS_CHUNK=2,log_message=lambda *a:None)
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),ns)
        return ns['run_episode']

    def test_actions_horizon_wait_done_match_installed_loop(self):
        for done in [1,4,6,999]:
            with self.subTest(done=done):
                cap,cfg=self.fixtures()
                reference,actual=Env(done),Env(done)
                expected=self.official(cap)(cfg,reference,'task',None,224,initial_state=10)
                result=strict_episode(cap,cfg,actual,'task',(None,)*5,10,None)
                self.assertEqual(expected,result)
                self.assertEqual(reference.steps,actual.steps)

    def test_runtime_errors_propagate(self):
        cap,cfg=self.fixtures()
        with self.assertRaisesRegex(RuntimeError,'REAL_PHYSICS_ERROR'):
            strict_episode(cap,cfg,Env(fail_at=4),'task',(None,)*5,10,None)

    def test_smoke_uses_declared_steps_without_policy_inference(self):
        cap,cfg=self.fixtures()
        cap.get_action=lambda *a,**k:(_ for _ in ()).throw(AssertionError('policy called'))
        env=Env()
        _,images=strict_episode(cap,cfg,env,'task',(None,)*5,10,None,12)
        self.assertEqual(len(env.steps),12)
        self.assertEqual(len(images),12)


if __name__=='__main__':
    unittest.main()
