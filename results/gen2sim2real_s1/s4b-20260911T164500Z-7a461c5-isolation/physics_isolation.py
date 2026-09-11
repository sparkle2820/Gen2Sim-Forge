"""ADR 0003's fourth unknown: does turning the renderer ON change the physics?

This was recorded as BLOCKED on 2026-09-10 because `mujoco_warp` was reported
missing from every conda env.  That report was wrong -- it came from a shell
quoting failure, and `openvla-oft` carries mujoco_warp 3.10.0.2.  So it runs.

Why it matters: if rendering perturbs the trajectory, then a vision policy and a
state policy are not training on the same dynamics, and every comparison between
them silently conflates "sees pixels" with "lives in a different world".
`mjw.render` takes the same `Data` the integrator writes, and `refit_bvh` writes
BVH state derived from it, so shared-buffer aliasing is a real possibility
rather than a hypothetical one.

Three conditions, identical initial state, contact-rich scene:

  A  render OFF   -- no render context exists at all
  B  render ON    -- refit_bvh + render + get_rgb every single step
  C  perturbed    -- render OFF, but qpos nudged by 1e-9 at step 0

C is the sensitivity control.  If A and B agree bit-for-bit that is only
meaningful if the comparison could have detected a difference; C shows what a
one-part-in-1e9 disturbance grows into over the same horizon.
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
STEPS = 400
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


def fresh():
    m = mujoco.MjModel.from_xml_string(XML)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d


def rollout(render_on, perturb=0.0):
    m, d = fresh()
    if perturb:
        d.qpos[0] += perturb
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
    vel = np.empty((STEPS, dw.qvel.numpy().shape[1]), dtype=np.float64)
    frame = None
    for i in range(STEPS):
        mjw.step(mw, dw)
        if render_on:
            mjw.refit_bvh(mw, dw, rc)
            mjw.render(mw, dw, rc)
            mjw.get_rgb(rc, 0, out)
            if i == STEPS - 1:
                frame = np.clip(out.numpy()[0], 0, 1)
        traj[i] = dw.qpos.numpy()[0]
        vel[i] = dw.qvel.numpy()[0]
    wp.synchronize()
    return traj, vel, frame


def compare(name, x, y):
    dq = np.abs(x[0] - y[0])
    dv = np.abs(x[1] - y[1])
    identical = bool(np.array_equal(x[0], y[0]) and np.array_equal(x[1], y[1]))
    first = int(np.argmax(dq.max(axis=1) > 0)) if dq.max() > 0 else -1
    row = {"identical": identical, "qpos_max_abs_diff": float(dq.max()),
           "qvel_max_abs_diff": float(dv.max()),
           "qpos_final_max_abs_diff": float(dq[-1].max()),
           "first_differing_step": first}
    print("%-28s bitwise-identical=%-5s  max|dqpos|=%.3e  max|dqvel|=%.3e  "
          "final|dqpos|=%.3e  first differing step=%s"
          % (name, identical, row["qpos_max_abs_diff"], row["qvel_max_abs_diff"],
             row["qpos_final_max_abs_diff"],
             first if first >= 0 else "none"), flush=True)
    return row


print("steps=%d  timestep=0.002  horizon=%.2f s" % (STEPS, STEPS * 0.002), flush=True)
off = rollout(False)
on = rollout(True)
pert = rollout(False, perturb=1e-9)
off2 = rollout(False)

report = {
    "steps": STEPS,
    "render_off_vs_render_on": compare("A vs B  render OFF/ON", off, on),
    "render_off_vs_itself": compare("A vs A' same config twice", off, off2),
    "render_off_vs_perturbed_1e-9": compare("A vs C  qpos[0] += 1e-9", off, pert),
}
moved = float(np.abs(off[0][-1] - off[0][0]).max())
report["scene_actually_moved_max_qpos_travel"] = moved
print("\nscene sanity: max |qpos(final) - qpos(0)| = %.4f  (a static scene would "
      "make every comparison vacuous)" % moved)

verdict = ("ISOLATED" if report["render_off_vs_render_on"]["identical"]
           else "NOT ISOLATED")
sensitive = not report["render_off_vs_perturbed_1e-9"]["identical"]
report["verdict"] = verdict
report["comparison_is_sensitive"] = sensitive
print("\nverdict: renderer ON/OFF -> %s" % verdict)
print("comparison sensitivity control: a 1e-9 nudge %s detected"
      % ("WAS" if sensitive else "was NOT"))
if on[2] is not None:
    from PIL import Image
    Image.fromarray((on[2] * 255).astype(np.uint8)).save("/root/physics_isolation_frame.png")
    print("wrote /root/physics_isolation_frame.png (last rendered frame, condition B)")
Path("/root/physics_isolation.json").write_text(json.dumps(report, indent=2))
print("wrote /root/physics_isolation.json")
