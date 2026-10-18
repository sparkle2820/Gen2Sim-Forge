"""Capture the authoritative integration state and live CPU control owners."""
from __future__ import annotations

import copy
import hashlib
import json
import random

import mujoco
import numpy as np
import torch


def describe(value):
    if isinstance(value, np.ndarray):
        return {'shape': list(value.shape), 'dtype': str(value.dtype), 'sha256': hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()}
    if isinstance(value, dict):
        return {str(k): describe(v) for k, v in sorted(value.items(), key=lambda p: str(p[0]))}
    if isinstance(value, (list, tuple)):
        return [describe(v) for v in value]
    if isinstance(value, np.generic): return value.item()
    if value is None or isinstance(value, (int, float, bool, str)): return value
    if callable(value): return {'callable': getattr(value, '__module__', '')+'.'+getattr(value, '__qualname__', type(value).__name__)}
    raise TypeError(f'Uncovered mutable state value {type(value)}')


def digest(value):
    return hashlib.sha256(json.dumps(describe(value), sort_keys=True, separators=(',', ':')).encode()).hexdigest()


class CompleteState:
    """A same-live-env snapshot; the source model and owner identities persist.

    CPU task0 has no tracked state-machine objects. Controller dictionaries,
    all robot numeric state and recent buffers, gripper command, observables,
    cache and core counters are retained in addition to mjSTATE_INTEGRATION.
    Restoring recomputes kinematics, then restores inputs/warmstart and qacc.
    """

    def __init__(self, env):
        self.env = env
        self.core = env.env
        self.model = getattr(env.sim.model, '_model', env.sim.model)
        self.data = getattr(env.sim.data, '_data', env.sim.data)
        assert not self.core.tracking_object_states_change, 'State-machine task needs an explicit capture contract'
        self.flag = mujoco.mjtState.mjSTATE_INTEGRATION
        self.integration = np.empty(mujoco.mj_stateSize(self.model, self.flag), dtype=np.float64)
        mujoco.mj_getState(self.model, self.data, self.integration, self.flag)
        self.qacc = self.data.qacc.copy()
        self.core_scalars = {k: copy.deepcopy(v) for k, v in vars(self.core).items() if v is None or isinstance(v, (int, float, bool, str, np.generic))}
        self.cache = copy.deepcopy(self.core._obs_cache)
        self.observables = {key: (obj, copy.deepcopy(vars(obj))) for key, obj in self.core._observables.items()}
        self.robots = []
        for robot in self.core.robots:
            controller = robot.controller
            controller_state = copy.deepcopy({k: v for k, v in vars(controller).items() if k != 'sim'})
            numeric = {k: copy.deepcopy(v) for k, v in vars(robot).items() if v is None or isinstance(v, (np.ndarray, int, float, bool, str, np.generic))}
            buffers = {k: (v, copy.deepcopy(vars(v))) for k, v in vars(robot).items() if type(v).__module__ == 'robosuite.utils.buffers'}
            gripper = robot.gripper
            assert hasattr(gripper, 'current_action')
            self.robots.append((robot, controller, controller_state, numeric, buffers, gripper, gripper.current_action.copy()))
        self.random = random.getstate()
        self.numpy_random = np.random.get_state()
        self.torch_random = torch.get_rng_state().clone()
        self.cuda_random = torch.cuda.get_rng_state().clone() if torch.cuda.is_available() else None
        self.document = copy.deepcopy(self.current_document())
        self.sha256 = digest(self.document)

    def integration_vector(self):
        value = np.empty_like(self.integration)
        mujoco.mj_getState(self.model, self.data, value, self.flag)
        return value

    def current_document(self):
        robots=[]
        for robot, controller, state, numeric, buffers, gripper, action in self.robots:
            robots.append({'controller': {k: v for k, v in vars(controller).items() if k != 'sim'},
                           'numeric': {k: getattr(robot, k) for k in numeric},
                           'buffers': {k: vars(getattr(robot, k)) for k in buffers}, 'gripper_current_action': gripper.current_action})
        return {'integration': self.integration_vector(), 'qacc': self.data.qacc,
                'core_scalars': {k: getattr(self.core, k) for k in self.core_scalars},
                'cache': self.core._obs_cache, 'observables': {k: vars(v) for k, (v, _) in self.observables.items()},
                'robots': robots, 'rng': {'python': random.getstate(), 'numpy': np.random.get_state(),
                    'torch': torch.get_rng_state().numpy(),
                    'cuda': torch.cuda.get_rng_state().cpu().numpy() if torch.cuda.is_available() else None}}

    def restore(self):
        assert getattr(self.env.sim.model, '_model', self.env.sim.model) is self.model
        mujoco.mj_setState(self.model, self.data, self.integration, self.flag)
        mujoco.mj_forward(self.model, self.data)
        mujoco.mj_setState(self.model, self.data, self.integration, self.flag)
        self.data.qacc[:] = self.qacc
        for key, value in self.core_scalars.items(): setattr(self.core, key, copy.deepcopy(value))
        self.core._obs_cache = copy.deepcopy(self.cache)
        for key, (obj, state) in self.observables.items():
            assert self.core._observables[key] is obj
            vars(obj).clear();vars(obj).update(copy.deepcopy(state))
        for robot, controller, state, numeric, buffers, gripper, action in self.robots:
            assert robot.controller is controller and robot.gripper is gripper
            sim = controller.sim
            vars(controller).clear();vars(controller).update(copy.deepcopy(state));controller.sim = sim
            for key, value in numeric.items(): setattr(robot, key, copy.deepcopy(value))
            for key, (obj, state) in buffers.items():
                assert getattr(robot, key) is obj
                vars(obj).clear();vars(obj).update(copy.deepcopy(state))
            gripper.current_action = action.copy()
        random.setstate(self.random);np.random.set_state(self.numpy_random)
        torch.set_rng_state(self.torch_random)
        if self.cuda_random is not None: torch.cuda.set_rng_state(self.cuda_random)
        actual = digest(self.current_document())
        assert actual == self.sha256, ('Complete state restore mismatch', actual, self.sha256)
        return actual

    def save(self, npz_path, json_path):
        arrays = {'integration': self.integration, 'qacc': self.qacc, 'torch_random': self.torch_random.numpy()}
        if self.cuda_random is not None: arrays['cuda_random'] = self.cuda_random.cpu().numpy()
        np.savez_compressed(npz_path, **arrays)
        json_path.write_text(json.dumps({'sha256': self.sha256, 'state': describe(self.document)}, indent=2)+'\n')
