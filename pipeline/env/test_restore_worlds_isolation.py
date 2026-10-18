"""A real same-live-env oracle for target rollback and sibling isolation."""
from __future__ import annotations
import json
import os
import sys
from pathlib import Path
import numpy as np
import pytest

pytest.importorskip("mujoco_warp")
pytest.importorskip("libero")
torch = pytest.importorskip("torch")
wp = pytest.importorskip("warp")
if not torch.cuda.is_available():
    pytest.skip("MJWarp needs a GPU", allow_module_level=True)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import _modpath
_modpath.setup()
import mjwarp_libero_env
import warp_vec_env


class Cfg(dict):
    __getattr__=dict.get


def test_restore_worlds_preserves_sibling_persistent_state_and_target_snapshot(tmp_path):
    expected=Path(os.environ.get('PIPELINE_ROOT', str(Path(__file__).resolve().parents[1]))).resolve()
    for module in (_modpath,mjwarp_libero_env,warp_vec_env):
        assert Path(module.__file__).resolve().is_relative_to(expected), module.__file__
    cfg=Cfg(task_suite_name='libero_spatial',max_episode_steps=8,auto_reset=False,
            ignore_terminations=False,seed=0,group_size=1,check_episode_budget=False,
            freeze_worlds_on_success=False,init_params={'camera_heights':128,'camera_widths':128})
    env=mjwarp_libero_env.MJWarpLiberoEnv(cfg=cfg,num_envs=2,seed_offset=0,total_num_processes=1,worker_info=None,task_ids=[0])
    try:
        env.reset(randomize=False,state_ids=[0,1])
        sub=env.subs[0].env
        saved=sub.snapshot_worlds(np.array([0],dtype=np.int64))
        env.chunk_step(torch.zeros((2,1,7),dtype=torch.float32))
        wp.synchronize()
        names=('qpos','qvel',*sub._PERSISTENT_ACROSS_STEP)
        before={name:getattr(sub._d,name).numpy()[1].copy() for name in names if getattr(sub._d,name,None) is not None}
        sub.restore_worlds(saved,np.array([0],dtype=np.int64))
        wp.synchronize()
        after={name:getattr(sub._d,name).numpy()[1].copy() for name in before}
        target={name:getattr(sub._d,name).numpy()[0].copy() for name in ('qpos','qvel')}
        report={'expected_source_root':str(expected),'imports':{module.__name__:module.__file__ for module in (_modpath,mjwarp_libero_env,warp_vec_env)},
                'sibling':{name:{'shape':list(a.shape),'dtype':str(a.dtype),'bitwise_equal':a.tobytes()==after[name].tobytes(),
                                 'max_abs_delta':float(np.max(np.abs(a.astype(np.float64)-after[name].astype(np.float64)))) if a.size else 0.0}
                           for name,a in before.items()},
                'target':{name:{'bitwise_matches_snapshot':target[name].tobytes()==saved[name][0].tobytes()} for name in target}}
        out=Path(os.environ.get('RESTORE_RUN_OUTPUT', str(tmp_path)))
        (out/'oracle.json').write_text(json.dumps(report,indent=2))
        np.savez(out/'oracle-arrays.npz',**{name+'_before':value for name,value in before.items()},
                 **{name+'_after':value for name,value in after.items()},
                 **{name+'_target':value for name,value in target.items()},
                 **{name+'_saved_target':saved[name][0] for name in target})
        for name,row in report['sibling'].items():
            assert row['bitwise_equal'], f'sibling {name} mutated by {row["max_abs_delta"]}'
        for name,row in report['target'].items():
            assert row['bitwise_matches_snapshot'], f'target {name} differs from saved snapshot'
    finally:
        env.close()
