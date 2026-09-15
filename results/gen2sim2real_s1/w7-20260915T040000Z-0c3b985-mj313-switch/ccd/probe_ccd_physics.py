"""Decide the ccd remedy by the physics it produces, not by "it didn't crash".

`qpos_finite=True` is what the naconmax fallback reported while convex
narrowphase was silently not running at all, so finiteness proves nothing.
This drives one model through a fixed action sequence and dumps the resulting
qpos, so three conditions can be compared bitwise against a known-good run:

  warm   -- stock upstream, cache already populated by an earlier process
  remark -- fresh cache, Module.mark_modified() + retry on KeyError
  naconmax -- fresh cache, skip the occupancy query and launch naconmax threads

Agreement with `warm` is the contract.  A condition that merely finishes is not
passing.
"""
import json
import sys

sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline")
import _modpath  # noqa: E402

_modpath.setup_remote()

import warp as wp  # noqa: E402
from mujoco_warp._src import collision_convex  # noqa: E402

MODE = sys.argv[1]
OUT = sys.argv[2]
_STATS = {"retries": 0, "fallbacks": 0}


def _remedied(kernel, naconmax, device):
    if device.is_cpu:
        return naconmax
    try:
        block_size, min_grid_size = wp.get_suggested_block_size(kernel, device)
    except KeyError:
        if MODE == "remark":
            _STATS["retries"] += 1
            kernel.module.mark_modified()
            kernel._mangled_name = None
            block_size, min_grid_size = wp.get_suggested_block_size(kernel, device)
        elif MODE == "naconmax":
            _STATS["fallbacks"] += 1
            return naconmax
        else:
            raise
    return max(
        1,
        min(naconmax,
            collision_convex._CCD_OVERSUBSCRIBE_WAVES * block_size * min_grid_size),
    )


if MODE in ("remark", "naconmax"):
    collision_convex._ccd_grid_size = _remedied

import numpy as np  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

import mjwarp_libero_env as mjwarp_env  # noqa: E402

cfg = OmegaConf.create({
    "task_specs": [{"suite": "libero_10", "task_id": 0, "training_task_slot": 0}],
    "total_num_envs": 1, "max_episode_steps": 352,
    "max_steps_per_rollout_epoch": 352, "auto_reset": False,
    "ignore_terminations": False, "seed": 20260824, "group_size": 1,
    "is_eval": True, "physics_solver": "newton",
    "newton_pivot_floor": True, "freeze_worlds_on_success": True,
    "mjwarp_compatibility": "zero_box_mesh_margins",
    "use_fixed_reset_state_ids": True, "use_ordered_reset_state_ids": True,
    "use_rel_reward": True, "reward_mode": "predicate_progress",
    "reset_gripper_open": True, "nonfinite_guard": True,
    "nonfinite_detect_only": False, "nonfinite_summary_every": 100000,
    "init_params": {"camera_heights": 256, "camera_widths": 256},
})

env = mjwarp_env.MJWarpLiberoEnv(cfg, num_envs=1, seed_offset=0)
env.reset(randomize=False)

# A fixed, non-trivial action sequence: a downward push so the gripper and the
# free objects actually make contact.  Convex narrowphase silently not running
# shows up here as objects that never stop falling or never resist.
rng = np.random.default_rng(7)
traj = []
nacon = []
for chunk in range(8):
    act = np.zeros((1, 8, 7), dtype=np.float32)
    act[0, :, 2] = -0.35
    act[0, :, :2] = rng.uniform(-0.05, 0.05, size=(8, 2))
    env.chunk_step(torch.from_numpy(act))
    st = env.subs[0].env.observe(to_host=True)
    q = np.asarray(st["qpos"][0], np.float64).reshape(-1)
    traj.append(q.tolist())
    nacon.append(int(np.asarray(env.subs[0].env._d.nacon.numpy()).reshape(-1)[0]))

st = env.subs[0].env.observe(to_host=True)
q = np.asarray(st["qpos"][0], np.float64).reshape(-1)
ncon = nacon[-1] if nacon else -1
out = {
    "mode": MODE,
    "stats": _STATS,
    "nv": int(env.subs[0].mjm.nv),
    "final_qpos": q.tolist(),
    "traj": traj,
    "ncon_final": ncon,
    "nacon_per_chunk": nacon,
    "qpos_finite": bool(np.isfinite(q).all()),
}
json.dump(out, open(OUT, "w"))
print(f"[phys] mode={MODE} stats={_STATS} nacon_per_chunk={nacon} -> {OUT}")
env.close()
