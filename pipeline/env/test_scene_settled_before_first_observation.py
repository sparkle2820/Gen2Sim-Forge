#!/usr/bin/env python3
"""The policy's first observation must be of a scene at rest.

Measured 2026-08-27 on `libero_10/0`: at the moment `reset()` returns the first
observation, four of the eight free bodies were still in mid-air --

    alphabet_soup_1   z = 1.690  ->  1.374   (falls 0.32 m afterwards)
    ketchup_1         z = 1.076  ->  0.510   (falls 0.57 m)
    orange_juice_1    z = 0.905  ->  0.551   (falls 0.36 m)
    milk_1            z = 0.896  ->  0.562   (falls 0.35 m)

-- while basket, butter, cream_cheese and tomato_sauce sat at z ~ 0.44.  A human
watching the rollout video counted "four objects in the first frame, seven in
every frame after".

This is not cosmetic.  The policy commits to a twelve-step action chunk from
that first observation, and `libero_10/0` asks for the alphabet soup, which is
one of the objects still falling.  It reached for the cream cheese instead --
measured displacement 0.51 m for cream_cheese vs 0.03 m for the actual target --
and scored 0/4 where CPU MuJoCo, whose upstream loop spends `num_steps_wait=10`
dummy steps before the policy acts, scores 70%.

The env does call `settle()`, so this test asserts the OUTCOME (is the scene at
rest?) rather than the mechanism (was settle called?).  A settle that runs but is
too short passes the second and fails the first, which is exactly the bug.

Real MJWarp, real LIBERO: the thing under test is whether the simulator has come
to rest, and there is nothing left to test once that is mocked.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _modpath import setup as _modpath_setup; _modpath_setup()
pytest.importorskip("mujoco_warp")
pytest.importorskip("libero")
torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("MJWarp needs a GPU", allow_module_level=True)

os.environ.setdefault("LIBERO_ROOT", "/root/openvla-oft/LIBERO")
os.environ.setdefault("MUJOCO_GL", "osmesa")

# The scene whose first frame was measured incomplete.
SUITE, TASK = "libero_10", 0

# A body more than this far above where it comes to rest was still falling when
# the policy looked at it.  1 cm is far below the ~0.3 m observed and far above
# the ~1e-5 m of CUDA reduction noise this repo has measured.
REST_TOLERANCE_M = 0.01


def _env(worlds: int = 1):
    from omegaconf import OmegaConf

    import mjwarp_libero_env as mjwarp_env

    cfg = OmegaConf.create({
        "task_specs": [{"suite": SUITE, "task_id": TASK, "training_task_slot": 0}],
        "total_num_envs": worlds, "max_episode_steps": 528,
        "max_steps_per_rollout_epoch": 528, "auto_reset": False,
        "ignore_terminations": False, "seed": 20260824, "group_size": 1,
        "is_eval": True, "physics_solver": "cg",
        "mjwarp_compatibility": "zero_box_mesh_margins",
        "use_fixed_reset_state_ids": True, "use_ordered_reset_state_ids": True,
        "use_rel_reward": True, "reward_mode": "predicate_progress",
        "reset_gripper_open": True, "nonfinite_guard": True,
        "nonfinite_detect_only": False, "nonfinite_summary_every": 100000,
        "init_params": {"camera_heights": 64, "camera_widths": 64},
    })
    torch.cuda.set_device(0)
    return mjwarp_env.MJWarpLiberoEnv(cfg, num_envs=worlds, seed_offset=0)


def _free_body_z(env) -> dict:
    """z of every free body, keyed by name, for world 0."""
    import mujoco

    out = {}
    for sub in env.subs:
        mjm = sub.env.mjm
        xpos = sub.env._d.xpos.numpy()
        if xpos.ndim == 2:
            xpos = xpos[None]
        for b in range(mjm.nbody):
            adr = mjm.body_jntadr[b]
            if adr < 0 or int(mjm.jnt_type[adr]) != int(mujoco.mjtJoint.mjJNT_FREE):
                continue
            name = mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_BODY, b) or str(b)
            out[name] = float(xpos[0, b, 2])
    return out


def test_no_object_is_still_falling_when_the_policy_first_looks():
    """The regression: settle() runs but leaves objects up to 0.57 m in the air."""
    env = _env()
    env.reset(randomize=False)
    at_first_observation = _free_body_z(env)

    # Let the scene actually come to rest: zero action, gripper open, long enough
    # for a 0.6 m fall (0.35 s) plus bounce.
    zero = torch.zeros((env.num_envs, 12, 7), dtype=torch.float32)
    zero[..., -1] = -1.0
    for _ in range(8):                       # 96 control steps ~ 4.8 s
        env.chunk_step(zero)
    at_rest = _free_body_z(env)

    still_falling = {
        name: (at_first_observation[name], at_rest[name])
        for name in at_rest
        if at_first_observation[name] - at_rest[name] > REST_TOLERANCE_M
    }
    assert not still_falling, (
        "objects were still in mid-air when the policy took its first "
        "observation (name: z_at_first_obs -> z_at_rest): "
        + ", ".join(f"{n}: {a:.3f} -> {b:.3f}" for n, (a, b) in still_falling.items())
        + f". The policy commits to a 12-step action chunk from that frame; on "
        f"{SUITE}/{TASK} it reached for the wrong object and scored 0/4 while CPU "
        f"MuJoCo, which waits 10 steps before acting, scores 70%."
    )


def test_free_body_velocities_are_quiescent_at_first_observation():
    """A second, independent reading of the same property.

    Position-vs-rest can be fooled by an object that has already landed but is
    still sliding; velocity catches that.  Both must hold.
    """
    env = _env()
    env.reset(randomize=False)
    qvel = env.subs[0].env._d.qvel.numpy()
    peak = float(np.abs(qvel).max())
    assert peak < 0.05, (
        f"|qvel|max = {peak:.4f} at the first observation; the scene is still "
        f"moving. LIBERO's own evaluation loop spends num_steps_wait=10 dummy "
        f"steps here for exactly this reason."
    )
