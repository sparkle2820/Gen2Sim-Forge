"""Two different pairs reported the same onset and the same final difference to
four significant figures.  Independent chaotic divergences do not do that, so
either two of the three rollouts are identical to each other, or the comparison
is not comparing what it claims.  Hash every trajectory and print the full
matrix instead of reasoning about it.
"""
import hashlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline")
sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline/env")
import _modpath  # noqa: F401
_modpath.setup()

import mujoco  # noqa: E402
import mujoco_warp as mjw  # noqa: E402
import warp as wp  # noqa: E402

CANON = Path("/root/stage1a_run/canonical_asset")
STEPS = 600
W = H = 256
XML = """
<mujoco model="probe">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <asset>
    <mesh name="a07" file="{a07}"/><mesh name="a04" file="{a04}"/>
  </asset>
  <worldbody>
    <light pos="0 0 2"/>
    <geom name="floor" type="plane" size="2 2 0.1" pos="0 0 0"/>
    <camera name="cam0" pos="0.6 -0.6 0.5" xyaxes="0.7 0.7 0 -0.35 0.35 0.87"/>
    <body name="bowl" pos="0 0 0.25"><freejoint/>
      <geom type="mesh" mesh="a07" density="800"/></body>
    <body name="mug" pos="0.03 0.01 0.45"><freejoint/>
      <geom type="mesh" mesh="a04" density="800"/></body>
    <body name="ball" pos="-0.02 0.015 0.62"><freejoint/>
      <geom type="sphere" size="0.03" density="1200"/></body>
    <body name="box" pos="0.01 -0.02 0.78"><freejoint/>
      <geom type="box" size="0.025 0.025 0.025" density="900"/></body>
  </worldbody>
</mujoco>
""".format(a07=CANON / "A07" / "canonical.obj", a04=CANON / "A04" / "canonical.obj")


def rollout(render_on):
    m = mujoco.MjModel.from_xml_string(XML)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    mw = mjw.put_model(m)
    dw = mjw.put_data(m, d, nworld=1, nconmax=2048, njmax=2048)
    rc = out = None
    if render_on:
        rc = mjw.create_render_context(
            m, nworld=1, cam_res=(W, H), render_rgb=True, render_depth=False,
            use_shadows=False, enabled_geom_groups=[0, 1, 2], cam_active=[True])
        out = wp.zeros((1, H, W), dtype=wp.vec3, device=dw.qpos.device)
    traj = np.empty((STEPS, dw.qpos.numpy().shape[1]), dtype=np.float64)
    for i in range(STEPS):
        mjw.step(mw, dw)
        if render_on:
            mjw.refit_bvh(mw, dw, rc)
            mjw.render(mw, dw, rc)
            mjw.get_rgb(rc, 0, out)
        traj[i] = dw.qpos.numpy()[0]
    wp.synchronize()
    return traj


names = ["off_1", "render_1", "off_2", "render_2", "render_3"]
runs = {}
for n in names:
    runs[n] = rollout(n.startswith("render"))
    h = hashlib.sha256(runs[n].tobytes()).hexdigest()[:16]
    print("%-10s sha256[:16] = %s" % (n, h), flush=True)

print("\n%-22s %11s %8s %13s" % ("pair", "identical", "onset", "final |dq|"))
for i, a in enumerate(names):
    for b in names[i + 1:]:
        diff = np.abs(runs[a] - runs[b]).max(axis=1)
        nz = np.nonzero(diff > 0)[0]
        print("%-22s %11s %8s %13.6e" % (
            "%s/%s" % (a, b), nz.size == 0,
            int(nz[0]) if nz.size else "never", diff[-1]))
