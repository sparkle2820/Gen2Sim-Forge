"""Pairwise matrix, because pass 3 returned a result too neat to accept.

Pass 3 reported `B vs B'` with exactly the same onset and divergence magnitudes
as `B vs A`, to four significant figures in all three columns.  Two independent
chaotic divergences do not agree to four figures; either the two rendered runs
are identical to each other and one of them equals the reference, or the script
compared something other than what it claimed.  A full pairwise matrix over four
rollouts -- two without rendering, two with -- settles it without guessing.
"""
import json
import sys
from itertools import combinations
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
STEPS = 1200
W = H = 256

XML = """
<mujoco model="isolation_probe">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <asset>
    <mesh name="a07" file="{a07}"/>
    <mesh name="a04" file="{a04}"/>
  </asset>
  <worldbody>
    <light pos="0 0 2"/>
    <geom name="floor" type="plane" size="2 2 0.1" pos="0 0 0"/>
    <camera name="cam0" pos="0.6 -0.6 0.5" xyaxes="0.7 0.7 0 -0.35 0.35 0.87"/>
    <body name="bowl" pos="0 0 0.25">
      <freejoint/>
      <geom type="mesh" mesh="a07" density="800"/>
    </body>
    <body name="mug" pos="0.03 0.01 0.45">
      <freejoint/>
      <geom type="mesh" mesh="a04" density="800"/>
    </body>
    <body name="ball" pos="-0.02 0.015 0.62">
      <freejoint/>
      <geom type="sphere" size="0.03" density="1200"/>
    </body>
    <body name="box" pos="0.01 -0.02 0.78">
      <freejoint/>
      <geom type="box" size="0.025 0.025 0.025" density="900"/>
    </body>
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
            use_shadows=False, enabled_geom_groups=[0, 1, 2], cam_active=[True],
        )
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


order = [("OFF_1", False), ("ON_1", True), ("OFF_2", False), ("ON_2", True)]
runs = {}
for name, flag in order:
    runs[name] = rollout(flag)
    print("ran %s" % name, flush=True)

report = {"steps": STEPS, "pairs": {}}
print("\n%-16s %10s %12s %12s %12s" % ("pair", "onset", "|dq| @400", "|dq| @800", "|dq| @1200"))
for a, b in combinations([n for n, _ in order], 2):
    diff = np.abs(runs[a] - runs[b]).max(axis=1)
    nz = np.nonzero(diff > 0)[0]
    step = int(nz[0]) if nz.size else -1
    row = {"first_differing_step": step, "bitwise_identical": bool(step < 0),
           "abs_diff_at_400": float(diff[399]), "abs_diff_at_800": float(diff[799]),
           "abs_diff_at_1200": float(diff[-1])}
    report["pairs"]["%s vs %s" % (a, b)] = row
    print("%-16s %10s %12.3e %12.3e %12.3e" % (
        "%s/%s" % (a, b), step if step >= 0 else "never",
        row["abs_diff_at_400"], row["abs_diff_at_800"], row["abs_diff_at_1200"]))

off_det = report["pairs"]["OFF_1 vs OFF_2"]["bitwise_identical"]
on_det = report["pairs"]["ON_1 vs ON_2"]["bitwise_identical"]
print("\nrender OFF is reproducible run-to-run : %s" % off_det)
print("render ON  is reproducible run-to-run : %s" % on_det)
report["render_off_reproducible"] = off_det
report["render_on_reproducible"] = on_det
Path("/root/physics_isolation4.json").write_text(json.dumps(report, indent=2))
print("wrote /root/physics_isolation4.json")
