"""Camera-parent-frame translation and camera-local-y rotation; physics stays authoritative."""
import math

import numpy as np


def apply(model, data, condition: dict) -> dict:
    import mujoco
    name = condition['camera']
    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name)
    if cid < 0:
        raise ValueError('Observation camera is absent: ' + name)
    shift = np.asarray(condition['translation_local_m'], dtype=float)
    angle = math.radians(float(condition['rotation_local_y_deg']))
    if shift.shape != (3,) or not np.isfinite(shift).all() or not math.isfinite(angle):
        raise ValueError('Observation camera condition requires finite translation and angle')
    before = {'pos': model.cam_pos[cid].copy().tolist(), 'quat_wxyz': model.cam_quat[cid].copy().tolist()}
    model.cam_pos[cid] += shift
    original = model.cam_quat[cid].copy()
    rotation = np.array([math.cos(angle/2), 0, math.sin(angle/2), 0])
    mujoco.mju_mulQuat(model.cam_quat[cid], original, rotation)
    mujoco.mj_camlight(model, data)
    return {'condition': condition, 'before': before, 'after': {'pos': model.cam_pos[cid].tolist(), 'quat_wxyz': model.cam_quat[cid].tolist()}}
