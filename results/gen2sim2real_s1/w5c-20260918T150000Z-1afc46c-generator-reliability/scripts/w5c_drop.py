"""Do the three seeds fall the same way the benchmark can does?

Same test as `w5_drop.py` (the grasp sweep cannot discriminate here: a parallel
gripper with flat rigid fingers fails 0/18 on the BENCHMARK can too, so a gate that
rejects the reference is not measuring the asset).  What changes is the arms: four
instead of two, so the spread across seeds can be read against the gap to the
benchmark.  If the seed-to-seed spread is as large as the generated-to-benchmark
gap, "a generated can behaves like the benchmark can" is a statement about seed 43,
not about the pipeline.

Code is copied from `w5_drop.py` rather than imported so that the physics stays what
it was when G01 was judged.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, "/root/a07_testrepo/pipeline/env")
from physics_acceptance import rotational_stability  # noqa: E402

OUT = Path(os.environ.get("OUT", "/root/w5c"))
PHYS = OUT / "physicalize.json"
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
        # penetration over the REST phase only; the whole-trajectory worst charges
        # the object for the impact transient of its own drop.
        worst = 0.0
        for step in range(SETTLE_STEPS):
            mujoco.mj_step(model, data)
            if step >= SETTLE_STEPS - 500:
                for i in range(data.ncon):
                    worst = min(worst, float(data.contact[i].dist))
        ok = bool(np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel)))
        finite.append(ok)
        speeds.append(float(np.linalg.norm(data.qvel[:3])) if ok else float("nan"))
        # a cylinder on a plane ROLLS: condim=3 has no rolling resistance, so
        # "not settled" can mean the physics is right and the test is wrong
        spins.append(float(np.linalg.norm(data.qvel[3:6])) if ok else float("nan"))
        pens.append(worst)
        rests.append(float(data.xpos[1][2]))
        R = np.array(data.xmat[1]).reshape(3, 3)
        tilts.append(float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))))
    verdict = rotational_stability(quats(N_ORIENT), speeds, pens, finite,
                                   speed_tol_mps=0.01, penetration_tol_m=0.002)
    return {"verdict": verdict, "speeds": speeds, "spins": spins,
            "penetrations": pens, "rest_z_mm": [v * 1000 for v in rests],
            "tilt_deg": tilts}


def main() -> int:
    rows = json.loads(PHYS.read_text())
    out = []
    for rec in rows:
        if "s2_failed" in rec:
            print("%-10s skipped: S2 failed at the watertight step" % rec["tag"],
                  flush=True)
            continue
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

    by = {o["tag"]: o for o in out}
    base = by["benchmark"]
    ba, bt = np.array(base["rest_z_mm"]), np.array(base["tilt_deg"])
    got = [t for t in ("seed42", "seed43", "seed44") if t in by]
    print("\n%-8s %14s %14s %14s %14s" % ("arm", "rest mean mm", "|d rest| max",
                                          "tilt mean deg", "|d tilt| max"))
    print("%-8s %14.1f %14s %14.1f %14s" % ("benchmark", ba.mean(), "-", bt.mean(), "-"))
    for tag in got:
        a, t = np.array(by[tag]["rest_z_mm"]), np.array(by[tag]["tilt_deg"])
        print("%-8s %14.1f %14.1f %14.1f %14.1f"
              % (tag, a.mean(), np.abs(a - ba).max(), t.mean(), np.abs(t - bt).max()))
    if len(got) < 2:
        print("\nonly %d generated arm survived S2; seed-to-seed spread is undefined"
              % len(got))
    else:
        seeds = np.array([np.array(by[t]["rest_z_mm"]) for t in got])
        spread = float(np.abs(seeds.max(axis=0) - seeds.min(axis=0)).max())
        gap = max(float(np.abs(np.array(by[t]["rest_z_mm"]) - ba).max()) for t in got)
        print("\nseed-to-seed rest-height spread %.1f mm across %d seeds, against a "
              "worst generated-to-benchmark gap of %.1f mm" % (spread, len(got), gap))
    (OUT / "drop.json").write_text(json.dumps(out, indent=1, default=str))
    print("wrote %s" % (OUT / "drop.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
