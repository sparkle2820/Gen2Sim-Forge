"""Why does render() break MJWarp reproducibility?  Two discriminating tests.

Established previously: physics without rendering is bitwise reproducible;
building a render context and calling refit_bvh every step are both bitwise
reproducible; adding render() makes runs diverge from each other, starting
around step 216 -- well AFTER the first contact at step 113, and nowhere near
step 1, which is where a direct write into Data would show.

Leading hypothesis: the contact solver accumulates with order-dependent atomic
adds.  With nothing else touching the GPU the launch pattern repeats exactly,
so the accumulation order repeats and results are bitwise stable.  render()
perturbs occupancy/scheduling, the order changes, and rounding differences get
amplified by chaotic contact dynamics.

That hypothesis makes two falsifiable predictions:

  T1  UNRELATED GPU WORK should break reproducibility just as rendering does.
      If a dummy kernel that never touches Data also causes divergence, then
      nothing about rendering is special and the cause is generic concurrency.
      If only render() does it, the hypothesis is wrong and something in the
      render path is specific.

  T2  WITHOUT CONTACTS, rendering should be harmless.  If a contact-free scene
      stays bitwise identical with rendering on, the perturbation enters through
      the contact/constraint path, not through integration generally.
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

BODIES = """
    <body name="bowl" pos="0 0 {z0}">
      <freejoint/>
      <geom type="mesh" mesh="a07" density="800"/>
    </body>
    <body name="mug" pos="0.03 0.01 {z1}">
      <freejoint/>
      <geom type="mesh" mesh="a04" density="800"/>
    </body>
    <body name="ball" pos="-0.02 0.015 {z2}">
      <freejoint/>
      <geom type="sphere" size="0.03" density="1200"/>
    </body>
    <body name="box" pos="0.01 -0.02 {z3}">
      <freejoint/>
      <geom type="box" size="0.025 0.025 0.025" density="900"/>
    </body>
"""

SCENES = {
    # the original probe: bodies fall, pile up, contacts everywhere
    "contact": dict(gravity="0 0 -9.81", floor=True,
                    z=(0.25, 0.45, 0.62, 0.78), spread=0.0),
    # same bodies and the same integrator work, but nothing ever touches:
    # no floor, no gravity, and they drift apart forever
    "contactless": dict(gravity="0 0 0", floor=False,
                        z=(0.6, 1.4, 2.2, 3.0), spread=0.0),
}


def xml(scene):
    cfg = SCENES[scene]
    floor = ('<geom name="floor" type="plane" size="2 2 0.1" pos="0 0 0"/>'
             if cfg["floor"] else "")
    return """
<mujoco model="probe">
  <option timestep="0.002" gravity="{g}"/>
  <asset>
    <mesh name="a07" file="{a07}"/>
    <mesh name="a04" file="{a04}"/>
  </asset>
  <worldbody>
    <light pos="0 0 2"/>
    {floor}
    <camera name="cam0" pos="0.6 -0.6 0.5" xyaxes="0.7 0.7 0 -0.35 0.35 0.87"/>
{bodies}
  </worldbody>
</mujoco>
""".format(g=cfg["gravity"], floor=floor,
           a07=CANON / "A07" / "canonical.obj", a04=CANON / "A04" / "canonical.obj",
           bodies=BODIES.format(z0=cfg["z"][0], z1=cfg["z"][1],
                                z2=cfg["z"][2], z3=cfg["z"][3]))


@wp.kernel
def _busy(a: wp.array(dtype=wp.float32), b: wp.array(dtype=wp.float32)):
    i = wp.tid()
    b[i] = wp.sin(a[i]) * wp.cos(a[i]) + wp.sqrt(wp.abs(a[i]) + 1.0)


def rollout(scene, mode, steps=STEPS):
    """mode: 'off' | 'render' | 'busy' -- 'busy' runs a kernel that never sees Data."""
    m = mujoco.MjModel.from_xml_string(xml(scene))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    mw = mjw.put_model(m)
    dw = mjw.put_data(m, d, nworld=1, nconmax=2048, njmax=2048)

    rc = out = None
    if mode == "render":
        rc = mjw.create_render_context(
            m, nworld=1, cam_res=(W, H), render_rgb=True, render_depth=False,
            use_shadows=False, enabled_geom_groups=[0, 1, 2], cam_active=[True])
        out = wp.zeros((1, H, W), dtype=wp.vec3, device=dw.qpos.device)
    busy_a = busy_b = None
    if mode == "busy":
        n = W * H * 3          # comparable element count to one rendered frame
        busy_a = wp.array(np.random.default_rng(0).random(n).astype(np.float32),
                          dtype=wp.float32, device=dw.qpos.device)
        busy_b = wp.zeros(n, dtype=wp.float32, device=dw.qpos.device)

    traj = np.empty((steps, dw.qpos.numpy().shape[1]), dtype=np.float64)
    ncon = np.empty(steps, dtype=np.int64)
    for i in range(steps):
        mjw.step(mw, dw)
        if mode == "render":
            mjw.refit_bvh(mw, dw, rc)
            mjw.render(mw, dw, rc)
            mjw.get_rgb(rc, 0, out)
        elif mode == "busy":
            wp.launch(_busy, dim=busy_a.shape[0], inputs=[busy_a, busy_b],
                      device=dw.qpos.device)
        traj[i] = dw.qpos.numpy()[0]
        ncon[i] = int(np.asarray(dw.nacon.numpy()).reshape(-1)[0])
    wp.synchronize()
    return traj, ncon


def compare(a, b):
    diff = np.abs(a - b).max(axis=1)
    nz = np.nonzero(diff > 0)[0]
    return {"identical": bool(nz.size == 0),
            "onset": int(nz[0]) if nz.size else -1,
            "final": float(diff[-1]), "max": float(diff.max())}


report = {}
for scene in ("contact", "contactless"):
    runs = {}
    for mode in ("off", "off2", "render", "render2", "busy", "busy2"):
        runs[mode] = rollout(scene, mode.rstrip("2"))
    contacts = int((runs["off"][1] > 0).sum())
    print("=== scene: %s  (steps with contacts: %d / %d) ===" % (
        scene, contacts, STEPS), flush=True)
    print("  %-34s %11s %8s %12s" % ("pair", "identical", "onset", "final |dq|"),
          flush=True)
    rows = {}
    for label, x, y in (("off  vs off   (baseline)", "off", "off2"),
                        ("render vs render", "render", "render2"),
                        ("busy vs busy  (unrelated GPU work)", "busy", "busy2"),
                        ("off  vs render", "off", "render"),
                        ("off  vs busy", "off", "busy")):
        r = compare(runs[x][0], runs[y][0])
        rows[label] = r
        print("  %-34s %11s %8s %12.3e" % (
            label, r["identical"], r["onset"] if r["onset"] >= 0 else "never",
            r["final"]), flush=True)
    report[scene] = {"steps_with_contacts": contacts, "pairs": rows}
    print(flush=True)

c, cl = report["contact"]["pairs"], report["contactless"]["pairs"]
print("T1  unrelated GPU work breaks reproducibility too: %s"
      % (not c["busy vs busy  (unrelated GPU work)"]["identical"]))
print("    -> if True, nothing about render() is special; the cause is generic")
print("       concurrency, not anything in the render path touching Data.")
print("T2  rendering is harmless without contacts: %s"
      % cl["render vs render"]["identical"])
print("    -> if True, the perturbation enters through the contact/constraint")
print("       path, not through integration generally.")
Path("/root/why_render_breaks.json").write_text(json.dumps(report, indent=2))
print("\nwrote /root/why_render_breaks.json")
