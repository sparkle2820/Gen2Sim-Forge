"""Follow-up to the ON/OFF result: which call perturbs the physics, and does it grow?

The first pass established that render ON diverges from render OFF starting at
step 229, while the same config run twice is bitwise identical -- so the effect
is caused by the render calls, not by run-to-run nondeterminism.

That leaves two questions the first pass could not answer:

  WHICH call?  `render()` only reads, one would hope; `refit_bvh()` writes BVH
  state derived from the same `Data` the integrator owns.  Separating them says
  whether this is a rendering problem or a broadphase-structure problem.

  DOES IT GROW?  A 1e-6 divergence at 0.8 s is meaningless if it stays there and
  fatal if it compounds.  The 1e-9 control amplified to 9.2e-2 over the same
  horizon, so this system's Lyapunov behaviour is established; the question is
  whether the renderer's perturbation rides the same amplification.

Conditions, all from one identical initial state:
  A  nothing              (reference)
  B  refit_bvh + render + get_rgb every step
  D  refit_bvh only       (context built, render never called)
  E  context built, never called
"""
import json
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


def rollout(mode):
    m = mujoco.MjModel.from_xml_string(XML)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    mw = mjw.put_model(m)
    dw = mjw.put_data(m, d, nworld=1, nconmax=2048, njmax=2048)
    rc = out = None
    if mode in ("render", "refit", "context"):
        rc = mjw.create_render_context(
            m, nworld=1, cam_res=(W, H), render_rgb=True, render_depth=False,
            use_shadows=False, enabled_geom_groups=[0, 1, 2], cam_active=[True],
        )
        out = wp.zeros((1, H, W), dtype=wp.vec3, device=dw.qpos.device)

    traj = np.empty((STEPS, dw.qpos.numpy().shape[1]), dtype=np.float64)
    ncon = np.empty(STEPS, dtype=np.int64)
    for i in range(STEPS):
        mjw.step(mw, dw)
        if mode == "render":
            mjw.refit_bvh(mw, dw, rc)
            mjw.render(mw, dw, rc)
            mjw.get_rgb(rc, 0, out)
        elif mode == "refit":
            mjw.refit_bvh(mw, dw, rc)
        traj[i] = dw.qpos.numpy()[0]
        ncon[i] = int(np.asarray(dw.nacon.numpy()).reshape(-1)[0])
    wp.synchronize()
    return traj, ncon


def onset(a, b):
    diff = np.abs(a - b).max(axis=1)
    nz = np.nonzero(diff > 0)[0]
    return (int(nz[0]) if nz.size else -1), diff


print("steps=%d  horizon=%.2f s" % (STEPS, STEPS * 0.002), flush=True)
runs = {}
for mode in ("none", "render", "refit", "context", "none2"):
    runs[mode] = rollout("none" if mode == "none2" else mode)
    print("  ran %s" % mode, flush=True)

ref, ncon_ref = runs["none"]
first_contact = int(np.nonzero(ncon_ref > 0)[0][0]) if (ncon_ref > 0).any() else -1
print("\nfirst contact at step %d; peak ncon %d" % (first_contact, ncon_ref.max()))

report = {"steps": STEPS, "first_contact_step": first_contact,
          "peak_ncon": int(ncon_ref.max()), "conditions": {}}
labels = {"none2": "A' nothing (repeat)", "render": "B refit+render+get_rgb",
          "refit": "D refit_bvh only", "context": "E context built, unused"}
print("\n%-26s %8s %12s %12s %12s" % ("vs A (nothing)", "onset", "|dq| @400",
                                      "|dq| @800", "|dq| @1200"))
for mode in ("none2", "render", "refit", "context"):
    step, diff = onset(ref, runs[mode][0])
    row = {"first_differing_step": step,
           "abs_diff_at_400": float(diff[399]), "abs_diff_at_800": float(diff[799]),
           "abs_diff_at_1200": float(diff[-1]),
           "bitwise_identical": bool(step < 0)}
    report["conditions"][labels[mode]] = row
    print("%-26s %8s %12.3e %12.3e %12.3e" % (
        labels[mode], step if step >= 0 else "never",
        row["abs_diff_at_400"], row["abs_diff_at_800"], row["abs_diff_at_1200"]))

Path("/root/physics_isolation2.json").write_text(json.dumps(report, indent=2))
print("\nwrote /root/physics_isolation2.json")
