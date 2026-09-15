"""Does a render-ON rollout contaminate a later render-OFF rollout?

Order matters, so it is the independent variable: A1, A2 back to back (no
render in between), then one render-ON rollout, then A3.

  A1 vs A2  -- expected bit-identical; this is the clean floor
  A1 vs A3  -- differs only if the render-ON rollout left process state behind

Each rollout builds a fresh MjModel/MjData and its own render context, so any
carry-over is at the Warp module/kernel level, not in the simulation data.
"""
import sys
sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline")
sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline/env")
import _modpath  # noqa: F401
_modpath.setup()
try:
    import mjwarp_ccd_kernel_cache_guard as g
    g.install()
except Exception:
    pass

import rc_mod as rc

a1 = rc.rollout(False)
a2 = rc.rollout(False)
b = rc.rollout(True)
a3 = rc.rollout(False)
a4 = rc.rollout(False)

m, _ = rc.fresh()
layout = rc.joint_layout(m)
print("-- before any render --")
rc.compare("A1 vs A2 (both pre-render)", a1, a2, layout)
print("-- after one render-ON rollout --")
rc.compare("A1 vs A3 (A3 post-render)", a1, a3, layout)
rc.compare("A3 vs A4 (both post-render)", a3, a4, layout)
