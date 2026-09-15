"""Is the residue from creating the render context, or from calling render()?

S4b separated these on 3.10.0.2: a context that exists but is never called was
bit-identical there. On 3.13 a render-ON rollout demonstrably changes later
render-OFF rollouts, so the same split decides whether the carry-over comes
from kernel compilation at context creation or from the render calls.

  A1, A2            clean floor
  CTX               context created, refit_bvh/render/get_rgb NEVER called
  A3                after CTX only
  B                 full render rollout
  A4                after B
"""
import sys
import numpy as np
sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline")
sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline/env")
import _modpath  # noqa: F401
_modpath.setup()
try:
    import mjwarp_ccd_kernel_cache_guard as g
    g.install()
except Exception:
    pass

import mujoco  # noqa: E402
import mujoco_warp as mjw  # noqa: E402
import warp as wp  # noqa: E402
import rc_mod as rc


def rollout_ctx_only():
    """Same as render OFF, but a render context is created and left unused."""
    m, d = rc.fresh()
    mw = mjw.put_model(m)
    dw = mjw.put_data(m, d, nworld=1, nconmax=2048, njmax=2048)
    _rc_ctx = mjw.create_render_context(
        m, nworld=1, cam_res=(rc.W, rc.H), render_rgb=True, render_depth=False,
        use_shadows=False, enabled_geom_groups=[0, 1, 2], cam_active=[True])
    _unused = wp.zeros((1, rc.H, rc.W), dtype=wp.vec3, device=dw.qpos.device)
    nq = dw.qpos.numpy().shape[1]; nv = dw.qvel.numpy().shape[1]
    traj = np.empty((rc.STEPS, nq)); vel = np.empty((rc.STEPS, nv))
    nacon = np.zeros(rc.STEPS, dtype=np.int64)
    for i in range(rc.STEPS):
        mjw.step(mw, dw)
        traj[i] = dw.qpos.numpy()[0]; vel[i] = dw.qvel.numpy()[0]
    wp.synchronize()
    return traj, vel, nacon


a1 = rc.rollout(False)
a2 = rc.rollout(False)
ctx = rollout_ctx_only()
a3 = rc.rollout(False)
b = rc.rollout(True)
a4 = rc.rollout(False)

m, _ = rc.fresh(); layout = rc.joint_layout(m)
rc.compare("A1 vs A2  clean floor", a1, a2, layout)
rc.compare("A1 vs CTX ctx, never called", a1, ctx, layout)
rc.compare("A1 vs A3  after ctx only", a1, a3, layout)
rc.compare("A1 vs A4  after full render", a1, a4, layout)
