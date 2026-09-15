"""Is 3.13's render-off divergence random, or a function of rollout order?

Three identical render-OFF rollouts in one process. If the 2nd and 3rd agree
bitwise while the 1st differs from both, it is a warm-up effect and the
statement is "the first rollout in a process differs", not "rollouts are
random".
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

import rc_mod as rc

runs = [rc.rollout(False) for _ in range(3)]
m, _ = rc.fresh()
layout = rc.joint_layout(m)
for i in range(3):
    for j in range(i + 1, 3):
        rc.compare(f"A{i+1} vs A{j+1}", runs[i], runs[j], layout)
