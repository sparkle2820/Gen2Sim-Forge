"""Make "compare statistically" operational: does the nondeterminism flip OUTCOMES?

Trajectory divergence is not automatically a problem.  8.4e-2 m of drift matters
only if it crosses a decision boundary -- if every rollout still succeeds or
still fails, the S4 comparison is unaffected and the whole concern is moot.

Task: a ball dropped toward a fixed bowl, success = it comes to rest inside.
Drop points straddle the rim on purpose, because that is where a manipulation
success rate actually lives.

Three questions, in order of how much each changes the protocol:

Q1  FLIP RATE.  Same episode, rendering on, repeated: how often does the outcome
    change?  If zero, S4 can ignore all of this.

Q2  IS THE RENDERER A CONFOUND?  Does rendering change the success RATE itself?
    A vision policy renders and a state policy does not, so if p_on != p_off the
    renderer sits inside any vision-vs-state comparison and gets attributed to
    "sees pixels".  The fix would be to render in BOTH arms so the perturbation
    is common-mode -- even in the arm that ignores the images.

Q3  SAMPLE SIZE from the measured rate.

The model, the warp Data and the render context are built ONCE and the episode
is applied by resetting qpos.  A first version rebuilt all three per rollout and
stalled -- and rebuilding per episode is not what an RL harness does anyway.
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline")
sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline/env")
import _modpath  # noqa: F401
_modpath.setup()

import mujoco  # noqa: E402
import mujoco_warp as mjw  # noqa: E402
import trimesh  # noqa: E402
import warp as wp  # noqa: E402

CANON = Path("/root/stage1a_run/canonical_asset")
COACD = Path("/root/coacd_stage1/assets/canonical-5a6ff19153")
STEPS = 700
# A policy observes at CONTROL frequency, not physics frequency.  0.002 s
# timestep and 10 Hz control = one render per 50 steps, which is the setting
# ADR 0003's latency work used.  Rendering every physics step would be both
# 11x slower and a scenario no RL loop actually runs.
RENDER_EVERY = 50
W = H = 256
SEEDS = 30
REPEATS = 3

bowl = trimesh.load(CANON / "A07" / "canonical.obj", process=False, force="mesh")
LO, HI = bowl.bounds
RIM_Z, RADIUS = float(HI[2]), float(max(HI[0] - LO[0], HI[1] - LO[1]) / 2.0)
CX, CY = float((HI[0] + LO[0]) / 2.0), float((HI[1] + LO[1]) / 2.0)
BALL_R = 0.012
PARTS = sorted(COACD.glob("part_*.obj"))
print("bowl: rim z=%.4f radius=%.4f centre=(%.4f,%.4f)" % (RIM_Z, RADIUS, CX, CY),
      flush=True)

XML = """
<mujoco model="s4_protocol">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <asset>
{meshes}
  </asset>
  <worldbody>
    <light pos="0 0 2"/>
    <geom name="floor" type="plane" size="2 2 0.1" pos="0 0 0"/>
    <camera name="cam0" pos="0.4 -0.4 0.35" xyaxes="0.7 0.7 0 -0.35 0.35 0.87"/>
    <body name="bowl" pos="0 0 0">
{geoms}
    </body>
    <body name="ball" pos="0 0 0.3">
      <freejoint/>
      <geom type="sphere" size="{r}" density="1000"/>
    </body>
  </worldbody>
</mujoco>
""".format(meshes="\n".join('    <mesh name="p%d" file="%s"/>' % (i, p)
                            for i, p in enumerate(PARTS)),
           geoms="\n".join('      <geom type="mesh" mesh="p%d"/>' % i
                           for i in range(len(PARTS))),
           r=BALL_R)

model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)
mw = mjw.put_model(model)
dw = mjw.put_data(model, data, nworld=1, nconmax=1024, njmax=1024)
rc = mjw.create_render_context(
    model, nworld=1, cam_res=(W, H), render_rgb=True, render_depth=False,
    use_shadows=False, enabled_geom_groups=[0, 1, 2], cam_active=[True])
rgb_out = wp.zeros((1, H, W), dtype=wp.vec3, device=dw.qpos.device)
NQ = dw.qpos.numpy().shape[1]
NV = dw.qvel.numpy().shape[1]
print("built once: nq=%d nv=%d, %d hull parts" % (NQ, NV, len(PARTS)), flush=True)


def rollout(xy, drop_z, render_on):
    q = np.zeros((1, NQ), dtype=np.float32)
    q[0, 0], q[0, 1], q[0, 2] = xy[0], xy[1], drop_z
    q[0, 3] = 1.0
    dw.qpos.assign(q)
    dw.qvel.assign(np.zeros((1, NV), dtype=np.float32))
    mjw.forward(mw, dw)
    for t in range(STEPS):
        mjw.step(mw, dw)
        if render_on and t % RENDER_EVERY == 0:
            mjw.refit_bvh(mw, dw, rc)
            mjw.render(mw, dw, rc)
            mjw.get_rgb(rc, 0, rgb_out)
    wp.synchronize()
    return dw.qpos.numpy()[0, :3].astype(np.float64).copy()


def succeeded(p):
    return bool(p[2] < RIM_Z and math.hypot(p[0] - CX, p[1] - CY) < RADIUS)


t0 = time.time()
centre = rollout((CX, CY), RIM_Z + 0.08, False)
outside = rollout((CX + RADIUS * 1.6, CY), RIM_Z + 0.08, False)
print("sanity (%.1fs/rollout): centre z=%.4f in=%s ; outside z=%.4f in=%s"
      % ((time.time() - t0) / 2, centre[2], succeeded(centre),
         outside[2], succeeded(outside)), flush=True)
if not (succeeded(centre) and not succeeded(outside)):
    print("!! criterion does not separate the obvious cases -- stopping", flush=True)
    sys.exit(1)
t0 = time.time()
_ = rollout((CX, CY), RIM_Z + 0.08, True)
print("rendered rollout (%d renders @ %d Hz control): %.1f s"
      % (STEPS // RENDER_EVERY, int(1.0 / (0.002 * RENDER_EVERY)),
         time.time() - t0), flush=True)

rng = np.random.default_rng(0)
episodes = []
for _ in range(SEEDS):
    rad = RADIUS * rng.uniform(0.2, 1.5)
    ang = rng.uniform(0, 2 * math.pi)
    episodes.append(((CX + rad * math.cos(ang), CY + rad * math.sin(ang)),
                     RIM_Z + float(rng.uniform(0.05, 0.12))))

rows = []
for i, (xy, z) in enumerate(episodes):
    off = succeeded(rollout(xy, z, False))
    ons = [succeeded(rollout(xy, z, True)) for _ in range(REPEATS)]
    rows.append({"seed": i, "off": off, "on": ons,
                 "flipped_within_on": len(set(ons)) > 1,
                 "on_differs_from_off": any(o != off for o in ons)})
    print("  ep %2d  off=%-5s on=%s %s" % (
        i, off, ons, "<-- FLIP" if len(set(ons)) > 1 else ""), flush=True)

off_rate = float(np.mean([r["off"] for r in rows]))
on_flat = [o for r in rows for o in r["on"]]
on_rate = float(np.mean(on_flat))
flip_within = float(np.mean([r["flipped_within_on"] for r in rows]))
differ = float(np.mean([r["on_differs_from_off"] for r in rows]))

print("\n=== Q1 outcome flip rate ===")
print("  episodes whose %d rendered repeats disagree with each other : %.1f%%"
      % (REPEATS, flip_within * 100))
print("  episodes where a rendered run disagrees with the unrendered : %.1f%%"
      % (differ * 100))
print("\n=== Q2 is the renderer a confound? ===")
print("  success rate OFF %.3f (n=%d)   ON %.3f (n=%d)"
      % (off_rate, len(rows), on_rate, len(on_flat)))
p_pool = (off_rate * len(rows) + on_rate * len(on_flat)) / (len(rows) + len(on_flat))
se = math.sqrt(max(p_pool * (1 - p_pool) * (1 / len(rows) + 1 / len(on_flat)), 1e-12))
z = (on_rate - off_rate) / se
print("  difference %+.3f, z=%+.2f -> %s at this sample size"
      % (on_rate - off_rate, z,
         "NOT distinguishable" if abs(z) < 1.96 else "DISTINGUISHABLE"))
print("\n=== Q3 episodes per arm (two-proportion, alpha=.05, power=.80) ===")
p = max(min(on_rate, 0.99), 0.01)
for delta in (0.20, 0.10, 0.05, 0.02):
    n = 7.849 * (p * (1 - p) + (p + delta) * (1 - p - delta)) / (delta ** 2)
    print("  detect %+.0f pp : %6d episodes per arm" % (delta * 100, math.ceil(n)))

Path("/root/s4_protocol.json").write_text(json.dumps({
    "task": {"rim_z_m": RIM_Z, "radius_m": RADIUS, "ball_radius_m": BALL_R,
             "steps": STEPS, "seeds": SEEDS, "rendered_repeats": REPEATS,
             "render_every_steps": RENDER_EVERY,
             "control_hz": int(1.0 / (0.002 * RENDER_EVERY))},
    "flip_rate_within_rendered_repeats": flip_within,
    "rate_any_rendered_differs_from_unrendered": differ,
    "success_rate_off": off_rate, "success_rate_on": on_rate,
    "two_proportion_z": z, "episodes": rows}, indent=2))
print("\nwrote /root/s4_protocol.json", flush=True)
