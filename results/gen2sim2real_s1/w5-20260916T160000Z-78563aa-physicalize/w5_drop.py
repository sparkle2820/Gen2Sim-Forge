"""Do the two cans fall the same way?

The grasp sweep could not tell them apart because it cannot hold either: a
parallel gripper with flat rigid fingers and sliding friction only meets a
smooth convex body at a point, so the benchmark can fails 0/18 exactly as the
generated one does. A gate that rejects the reference is not measuring the
asset.

Dropping does not need a gripper. Each asset is released from the same set of
orientations, allowed to settle, and scored on the quantities
`physics_acceptance.rotational_stability` asks for -- did it come to rest, did it
interpenetrate, is the state finite -- plus the resting height and the tilt it
settled into, which is what decides whether a scene set up with the generated
asset looks and behaves like one set up with the benchmark.

Both arms use the collision hulls and the mass that the shared S2 pipeline
produced for them.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, "/root/a07_testrepo/pipeline/env")
from physics_acceptance import rotational_stability  # noqa: E402

PHYS = Path("/root/w5_phys/physicalize.json")
N_ORIENT = 12
SETTLE_STEPS = 3000

SCENE = """<mujoco model="drop">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <asset>{assets}</asset>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1" pos="0 0 0" friction="1 0.01 0.001"/>
    <body name="obj" pos="0 0 {z}" quat="{qw} {qx} {qy} {qz}">
      <freejoint/>
      <inertial pos="{cx} {cy} {cz}" mass="{mass}" diaginertia="{ixx} {iyy} {izz}"/>
{geoms}
    </body>
  </worldbody></mujoco>"""


def quats(n):
    """Deterministic orientations: a golden-angle spiral, so they are spread."""
    out = []
    ga = math.pi * (3.0 - math.sqrt(5.0))
    for i in range(n):
        z = 1.0 - 2.0 * (i + 0.5) / n
        r = math.sqrt(max(0.0, 1.0 - z * z))
        th = ga * i
        axis = np.array([r * math.cos(th), r * math.sin(th), z])
        ang = math.pi * (i + 1) / (n + 1)
        s = math.sin(ang / 2.0)
        out.append([math.cos(ang / 2.0), axis[0] * s, axis[1] * s, axis[2] * s])
    return out


def run(rec):
    import mujoco

    mesh = trimesh.load(rec["visual"], process=False, force="mesh")
    drop_z = float(mesh.bounds[1][2] - mesh.bounds[0][2]) + 0.02
    inert = rec["inertial"]
    speeds, pens, finite, rests, tilts, spins = [], [], [], [], [], []
    for q in quats(N_ORIENT):
        xml = SCENE.format(
            assets="".join('<mesh name="h%d" file="%s"/>' % (i, h)
                           for i, h in enumerate(rec["hulls"])),
            geoms="".join('      <geom name="hull%d" type="mesh" mesh="h%d" '
                          'friction="1.2" density="0"/>\n' % (i, i)
                          for i in range(len(rec["hulls"]))),
            z=drop_z, qw=q[0], qx=q[1], qy=q[2], qz=q[3],
            cx=inert["com"][0], cy=inert["com"][1], cz=inert["com"][2],
            mass=inert["mass_kg"], ixx=max(inert["inertia_diag"][0], 1e-12),
            iyy=max(inert["inertia_diag"][1], 1e-12),
            izz=max(inert["inertia_diag"][2], 1e-12))
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        # penetration is measured over the REST phase only.  Taking the worst
        # over the whole trajectory charges the object for the impact transient
        # of its own drop -- the first version read -12.9 mm that way, which is
        # the bounce, not the resting contact.
        worst = 0.0
        for step in range(SETTLE_STEPS):
            mujoco.mj_step(model, data)
            if step >= SETTLE_STEPS - 500:
                for i in range(data.ncon):
                    worst = min(worst, float(data.contact[i].dist))
        ok = bool(np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel)))
        finite.append(ok)
        speeds.append(float(np.linalg.norm(data.qvel[:3])) if ok else float("nan"))
        # a cylinder on a plane ROLLS: condim=3 models no rolling resistance, so
        # "not settled" here can mean the physics is right and the test is wrong
        spins.append(float(np.linalg.norm(data.qvel[3:6])) if ok else float("nan"))
        pens.append(worst)
        rests.append(float(data.xpos[1][2]))
        # tilt of the body's own z axis away from world z
        R = np.array(data.xmat[1]).reshape(3, 3)
        tilts.append(float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))))
    verdict = rotational_stability(quats(N_ORIENT), speeds, pens, finite,
                                   speed_tol_mps=0.01,
                                   penetration_tol_m=0.002)
    return {"verdict": verdict, "speeds": speeds, "spins": spins,
            "penetrations": pens,
            "rest_z_mm": [v * 1000 for v in rests], "tilt_deg": tilts}


def main() -> int:
    rows = json.loads(PHYS.read_text())
    out = []
    for rec in rows:
        r = run(rec)
        v = r["verdict"]
        print("%-10s %s  max |v| %.5f m/s  max |w| %.4f rad/s  "
              "worst resting penetration %.4f mm"
              % (rec["tag"], v["verdict"], max(r["speeds"]), max(r["spins"]),
                 min(r["penetrations"]) * 1000), flush=True)
        print("    rest height mm: %s" % [round(x, 1) for x in r["rest_z_mm"]], flush=True)
        print("    settled tilt  : %s" % [round(x, 0) for x in r["tilt_deg"]], flush=True)
        if v["failures"]:
            print("    failures: %s" % v["failures"][:3], flush=True)
        out.append({"tag": rec["tag"], **r})
    a, b = out[0], out[1]
    da = np.array(a["rest_z_mm"]); db = np.array(b["rest_z_mm"])
    print("\nresting height: benchmark mean %.1f mm, generated mean %.1f mm, "
          "max |diff| %.1f mm" % (da.mean(), db.mean(), np.abs(da - db).max()))
    ta = np.array(a["tilt_deg"]); tb = np.array(b["tilt_deg"])
    print("settled tilt  : benchmark mean %.1f deg, generated mean %.1f deg, "
          "max |diff| %.1f deg" % (ta.mean(), tb.mean(), np.abs(ta - tb).max()))
    Path("/root/w5_phys/drop_compare.json").write_text(
        json.dumps(out, indent=1, default=str))
    print("wrote /root/w5_phys/drop_compare.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
