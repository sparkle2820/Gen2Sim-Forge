"""GPU replay fixture for causal tests within one live Warp/OSC runtime.

This fixture captures every nested Data array and mutable controller buffer.
It replays the same instance after kernels/graphs have warmed; portable saved
episodes and cross-runtime checkpoint migration have separate contracts.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import torch
import warp as wp


def _data_arrays(value, path='data'):
    if isinstance(value, wp.array):
        yield path, value
    elif value is None or isinstance(value, (int, float, bool, str, bytes, np.generic)):
        return
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield from _data_arrays(item, f'{path}[{index}]')
    elif dataclasses.is_dataclass(value):
        for field in dataclasses.fields(value):
            yield from _data_arrays(getattr(value, field.name), f'{path}.{field.name}')
    else:
        raise TypeError(f'Uncovered replay Data member {path}: {type(value)}')


class LiveWarpReplay:
    """Capture real GPU buffers and verify exact starts for a bounded test.

    Copying Data directly keeps this oracle independent of restore_worlds and
    retains nested contacts and solver workspaces as well as qpos/qvel. Copying
    controller buffers retains alias views into Data and any state latched by
    begin_action, including the gripper accumulator and nullspace reference.
    """

    def __init__(self, physics, controller):
        self.physics = physics
        self.controller = controller
        self._sync()
        self.arrays = dict(_data_arrays(physics._d))
        required = {'data.' + name for name in ('qpos', 'qvel', *physics._PERSISTENT_ACROSS_STEP)}
        if not required.issubset(self.arrays):
            raise ValueError(f'Missing persistent Data arrays: {sorted(required - self.arrays.keys())}')
        size = sum(int(a.size) * wp.types.type_size_in_bytes(a.dtype) for a in self.arrays.values())
        free, _ = torch.cuda.mem_get_info()
        if size >= free // 2:
            raise MemoryError(f'Replay fixture needs {size} bytes; free GPU memory is {free}')
        self.saved_arrays = {name: wp.clone(array) for name, array in self.arrays.items()}
        self.controller_state = {}
        for name, value in vars(controller).items():
            if isinstance(value, wp.array):
                self.controller_state[name] = ('warp', value, wp.clone(value))
            elif torch.is_tensor(value):
                self.controller_state[name] = ('torch', value, value.clone())
            elif value is None or isinstance(value, (int, float, bool, str)):
                self.controller_state[name] = ('value', value, value)
        self.physics_steps = physics._steps

    @staticmethod
    def _sync():
        torch.cuda.synchronize()
        wp.synchronize()

    def restore(self):
        """Return to the captured state and prove every Data array agrees."""
        self._sync()
        for name, array in self.arrays.items():
            wp.copy(array, self.saved_arrays[name])
        for name, (kind, original, saved) in self.controller_state.items():
            if kind == 'warp':
                wp.copy(original, saved)
                setattr(self.controller, name, original)
            elif kind == 'torch':
                original.copy_(saved)
                setattr(self.controller, name, original)
            else:
                setattr(self.controller, name, saved)
        self.physics._steps = self.physics_steps
        self._sync()
        for name, array in self.arrays.items():
            if array.numpy().tobytes() != self.saved_arrays[name].numpy().tobytes():
                raise AssertionError(f'Replay start differs in {name}')
