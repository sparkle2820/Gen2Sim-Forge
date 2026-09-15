"""计划 §5 step 4: does calling render() inside the step loop change the physics,
and if so, by how much in units a person can act on?

S4b answered the yes/no on MJWarp 3.10.0.2: render OFF/OFF is bit-identical, a
render context that exists but is never called is bit-identical, refit_bvh alone
is bit-identical, and adding render() diverges at step 216.  What it could not
answer is *how much*, because its headline number was ``max|dqpos|``, which
takes the max over a vector that mixes metres with unitless quaternion
components (F09).  A pure 4.81 degree rotation reports 0.042 there with zero
displacement, so the figure cannot be read as a distance.

This re-measures on 3.13 and reports per-degree-of-freedom-type instead:

* free joints  -> translation ``||dp||`` in metres and rotation angle in radians,
  computed from the quaternion pair rather than from raw component differences;
* other joints -> ``|dq|`` kept separate, since a hinge is radians and a slide is
  metres and they must not share a max;
* active contacts per step, because S4b established contact is necessary for the
  divergence, so the contact count is where a mechanism should show first.

Four arms, identical initial state, one process, one contact-rich scene:

  A1  render OFF
  B   render ON   -- refit_bvh + render + get_rgb every step
  A2  render OFF again -- the in-process floor. Without it, "B differs from A1"
      cannot be separated from "this stack does not repeat at all".
  C   render OFF, qpos[0] nudged by 1e-9 -- the sensitivity control. If A1 and
      A2 agree bitwise, that is only informative when the comparison could have
      detected something; C shows what one part in 1e9 grows into.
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

# This probe drives mujoco_warp directly rather than through MJWarpLiberoEnv,
# so it does not inherit the guard that env installs. On 3.13 the CCD occupancy
# query raises on a variant this process is the first to need.
try:
    import mjwarp_ccd_kernel_cache_guard as _ccd_guard
    print("[probe] ccd guard:", _ccd_guard.install())
except Exception as exc:  # 3.10.0.2 has no such defect; the guard refuses there
    print("[probe] ccd guard not installed:", type(exc).__name__, str(exc)[:80])

CANON = Path("/root/stage1a_run/canonical_asset")
STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 400
OUT = sys.argv[2] if len(sys.argv) > 2 else "/root/render_coupling/render_coupling.json"
READ_NACON = (len(sys.argv) < 4) or (sys.argv[3] != "no-nacon")
W = H = 256

XML = """
<mujoco model="render_coupling_probe">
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


def joint_layout(m):
    """Group qpos indices by joint type so units are never mixed in one max.

    ``int()`` on both sides deliberately: from MuJoCo 3.13 the pybind enum does
    not compare equal to a numpy integer inside a membership test, which is the
    trap recorded in CLAUDE.md.
    """
    free, hinge, slide, ball = [], [], [], []
    for j in range(m.njnt):
        t = int(m.jnt_type[j])
        adr = int(m.jnt_qposadr[j])
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or f"jnt{j}"
        body = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.jnt_bodyid[j])) or "?"
        if t == int(mujoco.mjtJoint.mjJNT_FREE):
            free.append((name, body, adr))
        elif t == int(mujoco.mjtJoint.mjJNT_BALL):
            ball.append((name, body, adr))
        elif t == int(mujoco.mjtJoint.mjJNT_SLIDE):
            slide.append((name, body, adr))
        elif t == int(mujoco.mjtJoint.mjJNT_HINGE):
            hinge.append((name, body, adr))
    return {"free": free, "ball": ball, "slide": slide, "hinge": hinge}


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

    nq = dw.qpos.numpy().shape[1]
    nv = dw.qvel.numpy().shape[1]
    traj = np.empty((STEPS, nq), dtype=np.float64)
    vel = np.empty((STEPS, nv), dtype=np.float64)
    nacon = np.empty(STEPS, dtype=np.int64)
    for i in range(STEPS):
        mjw.step(mw, dw)
        if render_on:
            mjw.refit_bvh(mw, dw, rc)
            mjw.render(mw, dw, rc)
            mjw.get_rgb(rc, 0, out)
        traj[i] = dw.qpos.numpy()[0]
        vel[i] = dw.qvel.numpy()[0]
        nacon[i] = (int(np.asarray(dw.nacon.numpy()).reshape(-1)[0])
                    if READ_NACON else 0)
    wp.synchronize()
    return traj, vel, nacon


def quat_angle(qa, qb):
    """Geodesic angle between two unit quaternions, radians. Sign-insensitive."""
    na = np.linalg.norm(qa, axis=-1, keepdims=True)
    nb = np.linalg.norm(qb, axis=-1, keepdims=True)
    qa = qa / np.where(na == 0, 1, na)
    qb = qb / np.where(nb == 0, 1, nb)
    dot = np.abs(np.sum(qa * qb, axis=-1))
    return 2.0 * np.arccos(np.clip(dot, -1.0, 1.0))


def first_exceeding(series, thr):
    idx = np.nonzero(series > thr)[0]
    return int(idx[0]) + 1 if idx.size else None  # 1-based step number


def compare(name, a, b, layout):
    (qa, va, ca), (qb, vb, cb) = a, b
    identical = bool(np.array_equal(qa, qb) and np.array_equal(va, vb))
    row = {"pair": name, "bitwise_identical": identical}

    # free joints: translation (m) and rotation (rad), never mixed
    tr, rot = [], []
    for _n, _body, adr in layout["free"]:
        dp = np.linalg.norm(qa[:, adr:adr + 3] - qb[:, adr:adr + 3], axis=1)
        dth = quat_angle(qa[:, adr + 3:adr + 7], qb[:, adr + 3:adr + 7])
        tr.append(dp)
        rot.append(dth)
    if tr:
        tr = np.max(np.stack(tr), axis=0)
        rot = np.max(np.stack(rot), axis=0)
        row["max_translation_m"] = float(tr.max())
        row["final_translation_m"] = float(tr[-1])
        row["max_rotation_rad"] = float(rot.max())
        row["max_rotation_deg"] = float(np.degrees(rot.max()))
        row["onset_step_translation_1um"] = first_exceeding(tr, 1e-6)
        row["onset_step_translation_1mm"] = first_exceeding(tr, 1e-3)
        row["onset_step_rotation_0p01deg"] = first_exceeding(rot, np.radians(0.01))
        row["onset_step_rotation_1deg"] = first_exceeding(rot, np.radians(1.0))

    for kind, unit in (("hinge", "rad"), ("slide", "m")):
        adrs = [adr for _n, _b, adr in layout[kind]]
        if adrs:
            dq = np.abs(qa[:, adrs] - qb[:, adrs]).max(axis=1)
            row[f"max_{kind}_{unit}"] = float(dq.max())

    row["contacts_a_mean"] = float(ca.mean())
    row["contacts_b_mean"] = float(cb.mean())
    row["contacts_max_abs_diff"] = int(np.abs(ca - cb).max())
    row["contacts_first_differing_step"] = first_exceeding(np.abs(ca - cb).astype(float), 0.5)
    print(f"{name:26s} bitwise={str(identical):5s} "
          f"max_dp={row.get('max_translation_m', float('nan')):.3e} m  "
          f"max_dtheta={row.get('max_rotation_deg', float('nan')):.3e} deg  "
          f"onset(1um)={row.get('onset_step_translation_1um')}  "
          f"contacts_first_diff={row['contacts_first_differing_step']}")
    return row


def main() -> int:
    m, _ = fresh()
    layout = joint_layout(m)
    print(f"steps={STEPS}  free joints={[b for _n, b, _a in layout['free']]}  "
          f"nq={m.nq} nv={m.nv}")

    a1 = rollout(False)
    b1 = rollout(True)
    a2 = rollout(False)
    b2 = rollout(True)
    c = rollout(False, perturb=1e-9)

    rows = [
        compare("A1 vs A2  off  vs off", a1, a2, layout),
        compare("B1 vs B2  on   vs on", b1, b2, layout),
        compare("A1 vs B1  off  vs on", a1, b1, layout),
        compare("A1 vs C   +1e-9 qpos", a1, c, layout),
    ]
    # The rotation metric is 2*arccos(|dot|) in float64, which cannot resolve
    # angles below its own floor near dot=1. Measure that floor on an array
    # compared with itself, so a reported angle can be read against it.
    floor = compare("A1 vs A1  metric floor", a1, a1, layout)
    rows.append(floor)
    travel = float(np.abs(a1[0][-1] - a1[0][0]).max())
    report = {
        "steps": STEPS, "resolution": [W, H],
        "stack": {"mujoco": mujoco.__version__,
                  "mujoco_warp": getattr(mjw, "__version__", "?"),
                  "warp": wp.__version__},
        "free_bodies": [b for _n, b, _a in layout["free"]],
        "scene_travel_max_abs_qpos": travel,
        "comparisons": rows,
        "rotation_metric_noise_floor_deg": floor.get("max_rotation_deg"),
    }
    Path(OUT).parent.mkdir(parents=True, exist_ok=True)
    Path(OUT).write_text(json.dumps(report, indent=1))
    print(f"\nscene sanity: max |qpos(final) - qpos(0)| = {travel:.4f}")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
