"""Run one LIBERO model through reset+step under a chosen ccd-crash remedy.

Modes:
  none   -- stock upstream, no remedy (control)
  remark -- on KeyError, Module.mark_modified() and retry the occupancy query
  strip  -- set the kernel module's strip_hash option so the emitted symbol
            carries no hash suffix, then retry

A run is only counted as ok if it ALSO logged no "named symbol not found":
the fallback experiment already showed Warp logs that and keeps going, which
turns a loud crash into silently-skipped convex collision.
"""
import io
import os
import sys
import traceback
import contextlib

MODE = sys.argv[1] if len(sys.argv) > 1 else "none"

sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline")
import _modpath  # noqa: E402

_modpath.setup_remote()

import warp as wp  # noqa: E402
from mujoco_warp._src import collision_convex  # noqa: E402

_STATS = {"retries": 0}
_ORIGINAL = collision_convex._ccd_grid_size


def _remedied(kernel, naconmax, device):
    if device.is_cpu:
        return naconmax
    try:
        block_size, min_grid_size = wp.get_suggested_block_size(kernel, device)
    except KeyError:
        _STATS["retries"] += 1
        if MODE == "remark":
            kernel.module.mark_modified()
            kernel._mangled_name = None
        elif MODE == "strip":
            kernel.module.options["strip_hash"] = True
            kernel._mangled_name = None
            kernel.module.mark_modified()
        else:
            raise
        block_size, min_grid_size = wp.get_suggested_block_size(kernel, device)
    return max(
        1,
        min(naconmax,
            collision_convex._CCD_OVERSUBSCRIBE_WAVES * block_size * min_grid_size),
    )


if MODE != "none":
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

buf = io.StringIO()
status = "ok"
try:
    with contextlib.redirect_stderr(buf), contextlib.redirect_stdout(buf):
        env = mjwarp_env.MJWarpLiberoEnv(cfg, num_envs=1, seed_offset=0)
        env.reset(randomize=False)
        env.chunk_step(torch.zeros((1, 8, 7), dtype=torch.float32))
        st = env.subs[0].env.observe(to_host=True)
        finite = bool(np.isfinite(np.asarray(st["qpos"])).all())
        env.close()
except Exception:
    status = "crashed"
    finite = False
    traceback.print_exc(file=buf)

text = buf.getvalue()
silent = text.count("named symbol not found")
verdict = "OK" if (status == "ok" and silent == 0 and finite) else (
    "SILENTLY-BROKEN" if status == "ok" and silent else "CRASHED")
print(f"[probe] mode={MODE} verdict={verdict} status={status} "
      f"retries={_STATS['retries']} silent_lookup_failures={silent} qpos_finite={finite}")
for line in text.splitlines():
    if "KeyError" in line or "named symbol not found" in line:
        print("[probe]  ", line.strip()[:140])
        break
