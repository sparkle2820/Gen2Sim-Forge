"""Is MJWarp's cam_xmat merely float32-noisy, or is it laid out differently?

The rigid-transform contract rejects anything whose rotation is not orthonormal
to 1e-7.  Two very different faults produce that same rejection -- float32
round-off, and a transposed or column-major matrix -- and they need opposite
fixes.  A CPU ``mj_forward`` on the same qpos gives the answer that is known to
be right, so this compares against it instead of choosing a fix by taste.
"""
import os
import sys

os.environ.setdefault("LIBERO_ROOT", "/root/openvla-oft/LIBERO")
os.environ.setdefault("MUJOCO_GL", "osmesa")
sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline")
import _modpath  # noqa: E402
_modpath.setup_remote()

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import warp as wp  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

import mjwarp_libero_env as mjwarp_env  # noqa: E402

cfg = OmegaConf.create({
    "task_specs": [{"suite": "libero_10", "task_id": 1, "training_task_slot": 0}],
    "total_num_envs": 1, "max_episode_steps": 528,
    "max_steps_per_rollout_epoch": 528, "auto_reset": False,
    "ignore_terminations": False, "seed": 20260824, "group_size": 1,
    "is_eval": True, "physics_solver": "newton", "newton_pivot_floor": True,
    "freeze_worlds_on_success": True,
    "mjwarp_compatibility": "zero_box_mesh_margins",
    "use_fixed_reset_state_ids": True, "use_ordered_reset_state_ids": True,
    "use_rel_reward": True, "reward_mode": "predicate_progress",
    "reset_gripper_open": True, "nonfinite_guard": True,
    "nonfinite_detect_only": False, "nonfinite_summary_every": 100000,
    "init_params": {"camera_heights": 256, "camera_widths": 256},
})
env = mjwarp_env.MJWarpLiberoEnv(cfg, num_envs=1, seed_offset=0)
sub = env.subs[0]
mjm = sub.mjm
env.reset(randomize=False)
d = sub.env._d

st = sub.env.observe(to_host=True)
dc = mujoco.MjData(mjm)
dc.qpos[:] = np.asarray(st["qpos"][0], np.float64)
dc.qvel[:] = np.asarray(st["qvel"][0], np.float64)
mujoco.mj_forward(mjm, dc)

xmat_w = wp.to_torch(d.cam_xmat)[0].detach().cpu().numpy()
xpos_w = wp.to_torch(d.cam_xpos)[0].detach().cpu().numpy()
print("warp cam_xmat array shape:", xmat_w.shape, xmat_w.dtype)
print("warp cam_xpos array shape:", xpos_w.shape)
print()

for cam in ("agentview", "robot0_eye_in_hand"):
    cid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_CAMERA, cam)
    R_w = np.asarray(xmat_w[cid], np.float64).reshape(3, 3)
    R_c = np.asarray(dc.cam_xmat[cid], np.float64).reshape(3, 3)
    p_w = np.asarray(xpos_w[cid], np.float64)
    p_c = np.asarray(dc.cam_xpos[cid], np.float64)
    ortho = np.abs(R_w.T @ R_w - np.eye(3)).max()
    print("=== %s (id %d) ===" % (cam, cid))
    print("  warp R:\n", np.array2string(R_w, precision=8, suppress_small=False))
    print("  cpu  R:\n", np.array2string(R_c, precision=8, suppress_small=False))
    print("  |warp - cpu|      max %.3e" % np.abs(R_w - R_c).max())
    print("  |warp - cpu^T|    max %.3e" % np.abs(R_w - R_c.T).max())
    print("  orthonormality residual |RtR - I| max %.3e (contract tolerance 1e-7)"
          % ortho)
    print("  det(R) = %.12f" % np.linalg.det(R_w))
    print("  position: warp %s cpu %s  |diff| %.3e"
          % (np.round(p_w, 6), np.round(p_c, 6), np.abs(p_w - p_c).max()))
    u, s, vt = np.linalg.svd(R_w)
    R_fix = u @ vt
    print("  singular values %s" % np.round(s, 9))
    print("  after SVD re-orthonormalisation, |R_fix - warp| max %.3e"
          % np.abs(R_fix - R_w).max())
    print("  after SVD, |R_fix - cpu| max %.3e" % np.abs(R_fix - R_c).max())
    print()

env.close()
