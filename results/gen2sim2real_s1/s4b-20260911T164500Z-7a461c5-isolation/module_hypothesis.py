"""Is it rendering, or is it per-call Warp module creation?

`render()` defines its megakernel INSIDE the function body with
`@wp.kernel(module="unique", enable_backward=False)`, so every call builds a new
Warp module.  My earlier "busy" control launched a kernel defined once at import
time, which is why it changed nothing -- it exercised GPU concurrency but never
created a module.  That difference, not rendering, may be the whole story.

T3  Does the CONTACT SET diverge, or only the arithmetic?  If the contact count
    trace differs at the divergence step, the perturbation is entering collision
    detection/ordering.  If counts stay identical while qpos drifts, it is
    arithmetic inside the solver.

T4  A kernel that does NOTHING, defined fresh with module="unique" every step and
    never touching Data.  If that alone breaks reproducibility, the mechanism is
    per-call module creation and rendering is merely the thing that happens to do
    it -- which also means there is a fix.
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
STEPS = 600
W = H = 256

XML = """
<mujoco model="probe">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <asset>
    <mesh name="a07" file="{a07}"/>
    <mesh name="a04" file="{a04}"/>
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


def make_throwaway_module(i, device):
    """A fresh Warp module per call that touches nothing MuJoCo owns."""
    @wp.kernel(module="unique", enable_backward=False)
    def _noop(a: wp.array(dtype=wp.float32)):
        t = wp.tid()
        a[t] = a[t]
    return _noop


def rollout(mode, steps=STEPS):
    m = mujoco.MjModel.from_xml_string(XML)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    mw = mjw.put_model(m)
    dw = mjw.put_data(m, d, nworld=1, nconmax=2048, njmax=2048)
    device = dw.qpos.device

    rc = out = None
    if mode == "render":
        rc = mjw.create_render_context(
            m, nworld=1, cam_res=(W, H), render_rgb=True, render_depth=False,
            use_shadows=False, enabled_geom_groups=[0, 1, 2], cam_active=[True])
        out = wp.zeros((1, H, W), dtype=wp.vec3, device=device)
    scratch = wp.zeros(64, dtype=wp.float32, device=device) if mode == "newmodule" else None

    traj = np.empty((steps, dw.qpos.numpy().shape[1]), dtype=np.float64)
    ncon = np.empty(steps, dtype=np.int64)
    for i in range(steps):
        mjw.step(mw, dw)
        if mode == "render":
            mjw.refit_bvh(mw, dw, rc)
            mjw.render(mw, dw, rc)
            mjw.get_rgb(rc, 0, out)
        elif mode == "newmodule":
            k = make_throwaway_module(i, device)
            wp.launch(k, dim=scratch.shape[0], inputs=[scratch], device=device)
        traj[i] = dw.qpos.numpy()[0]
        ncon[i] = int(np.asarray(dw.nacon.numpy()).reshape(-1)[0])
    wp.synchronize()
    return traj, ncon


def compare(a, b):
    diff = np.abs(a - b).max(axis=1)
    nz = np.nonzero(diff > 0)[0]
    return {"identical": bool(nz.size == 0),
            "onset": int(nz[0]) if nz.size else -1,
            "final": float(diff[-1])}


runs = {}
for mode in ("off", "off2", "render", "render2", "newmodule", "newmodule2"):
    runs[mode] = rollout(mode.rstrip("2"))
    print("ran %s" % mode, flush=True)

print("\n%-40s %11s %8s %12s" % ("pair", "identical", "onset", "final |dq|"))
report = {}
for label, x, y in (("off vs off", "off", "off2"),
                    ("render vs render", "render", "render2"),
                    ("newmodule vs newmodule", "newmodule", "newmodule2"),
                    ("off vs newmodule", "off", "newmodule"),
                    ("off vs render", "off", "render")):
    r = compare(runs[x][0], runs[y][0])
    report[label] = r
    print("%-40s %11s %8s %12.3e" % (
        label, r["identical"], r["onset"] if r["onset"] >= 0 else "never", r["final"]))

# T3: does the contact SET diverge, or only the arithmetic?
print("\n=== T3: contact-count traces ===")
for label, x, y in (("render vs render", "render", "render2"),
                    ("off vs render", "off", "render")):
    na, nb = runs[x][1], runs[y][1]
    d = np.nonzero(na != nb)[0]
    qonset = report[label]["onset"]
    print("  %-22s ncon first differs at %s; qpos first differs at %s"
          % (label, int(d[0]) if d.size else "never",
             qonset if qonset >= 0 else "never"))
    report[label]["ncon_onset"] = int(d[0]) if d.size else -1

verdict = not report["newmodule vs newmodule"]["identical"]
print("\nT4  a do-nothing kernel in a fresh module each step breaks it too: %s" % verdict)
print("    -> %s" % ("per-call Warp module creation is the mechanism; rendering is "
                     "just what happens to do it"
                     if verdict else
                     "module creation alone is NOT enough; something else in the "
                     "render path is responsible"))
Path("/root/module_hypothesis.json").write_text(json.dumps(report, indent=2))
print("wrote /root/module_hypothesis.json")
