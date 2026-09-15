"""Does falling back to naconmax actually fix the ccd crash, or just move it?

If the loaded module binary genuinely lacks the kernel, the later launch fails
too and the fallback is useless.  This installs the fallback, runs a real
LIBERO env through reset + a few steps on a FRESH kernel cache (the condition
that reproduces the crash), and reports which of the two happened.
"""
import os
import sys
import traceback

sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline")
import _modpath  # noqa: E402

_modpath.setup_remote()

import warp as wp  # noqa: E402
from mujoco_warp._src import collision_convex  # noqa: E402

_ORIGINAL = collision_convex._ccd_grid_size
_FALLBACKS = {"count": 0}


def _patched_ccd_grid_size(kernel, naconmax, device):
    if device.is_cpu:
        return naconmax
    try:
        block_size, min_grid_size = wp.get_suggested_block_size(kernel, device)
    except KeyError:
        # Upstream's own CPU answer: launch one thread per contact slot. The
        # kernel strides over the real candidate count either way, so this is a
        # grid-width choice, not a semantic one.
        _FALLBACKS["count"] += 1
        return naconmax
    return max(
        1,
        min(naconmax, collision_convex._CCD_OVERSUBSCRIBE_WAVES * block_size * min_grid_size),
    )


collision_convex._ccd_grid_size = _patched_ccd_grid_size

import numpy as np  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

import mjwarp_libero_env as mjwarp_env  # noqa: E402

task_id = int(sys.argv[1]) if len(sys.argv) > 1 else 0
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 352

cfg = OmegaConf.create({
    "task_specs": [{"suite": "libero_10", "task_id": task_id, "training_task_slot": 0}],
    "total_num_envs": 1, "max_episode_steps": steps,
    "max_steps_per_rollout_epoch": steps, "auto_reset": False,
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

print(f"[probe] task {task_id}, cache={os.environ.get('WARP_CACHE_PATH', '<default>')}", flush=True)
try:
    env = mjwarp_env.MJWarpLiberoEnv(cfg, num_envs=1, seed_offset=0)
    sub = env.subs[0]
    print(f"[probe] env built, nv={sub.mjm.nv}", flush=True)
    env.reset(randomize=False)
    print("[probe] reset ok", flush=True)
    act = np.zeros((1, 8, 7), dtype=np.float32)
    import torch
    env.chunk_step(torch.from_numpy(act))
    print("[probe] chunk_step ok", flush=True)
    st = sub.env.observe(to_host=True)
    finite = bool(np.isfinite(np.asarray(st["qpos"])).all())
    print(f"[probe] RESULT ok fallbacks={_FALLBACKS['count']} qpos_finite={finite}", flush=True)
    env.close()
except Exception:
    print(f"[probe] RESULT crashed after fallbacks={_FALLBACKS['count']}", flush=True)
    traceback.print_exc()
    raise SystemExit(1)
