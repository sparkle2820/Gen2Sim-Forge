"""Is A01 pushed out of the grip, or simply unconstrained in it?

The trace says the grip itself is fine -- 2 contacts, 3.6-13.2 N, 0.6-1.3 deg of
tilt at the end of closing -- and the object starts rotating 30-50 steps into
the lift, i.e. as soon as the floor stops holding it. Two very different causes
fit that:

  torque        the centre of mass is off the line joining the two contacts, so
                gravity applies a deterministic moment about it;
  no constraint two opposing point contacts resist rotation about their own
                axis only through friction at the patches, so ANY perturbation
                grows and the direction is incidental.

They are told apart by measuring, at the moment the fingers are closed: where
the contact points are, how many there are per finger, and how far the centre of
mass is from the axis they define. A patch (several points per finger) resists
the moment; a single point per finger does not.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/root")
import mujoco  # noqa: E402
from a07_grasplib import CLOSE, SETTLE, build, load_package  # noqa: E402

PKG = Path("/root/asset_packages")


def measure(manifest, root, az, hf):
    xml, g = build(manifest, root, az, hf, "coacd")
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    gid = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i): i
           for i in range(model.ngeom)}
    fl, fr = gid["finger_l"], gid["finger_r"]
    hulls = {i for n, i in gid.items() if n and n.startswith("hull")}
    ids = {n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
           for n in ("lift", "fl", "fr")}
    obj = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "object")

    for _ in range(SETTLE):
        mujoco.mj_step(model, data)
    delta = g["open_x"] - g["close_x"]
    for t in range(CLOSE):
        f = (t + 1) / CLOSE
        data.ctrl[ids["fl"]] = -delta * f
        data.ctrl[ids["fr"]] = delta * f
        mujoco.mj_step(model, data)

    pts = {fl: [], fr: []}
    buf = np.zeros(6)
    for i in range(data.ncon):
        c = data.contact[i]
        a, b = c.geom1, c.geom2
        if (a in (fl, fr) and b in hulls) or (b in (fl, fr) and a in hulls):
            key = a if a in (fl, fr) else b
            mujoco.mj_contactForce(model, data, i, buf)
            pts[key].append((np.array(c.pos), abs(float(buf[0]))))

    com = np.array(data.xipos[obj])
    res = {"azimuth_deg": az, "height_fraction": hf,
           "n_left": len(pts[fl]), "n_right": len(pts[fr]),
           "mass_kg": float(model.body_mass[obj]),
           "weight_N": float(model.body_mass[obj] * 9.81)}
    if pts[fl] and pts[fr]:
        cl = np.average([p for p, _ in pts[fl]], axis=0,
                        weights=[w + 1e-12 for _, w in pts[fl]])
        cr = np.average([p for p, _ in pts[fr]], axis=0,
                        weights=[w + 1e-12 for _, w in pts[fr]])
        axis = cr - cl
        n = np.linalg.norm(axis)
        u = axis / n
        d = (com - cl) - np.dot(com - cl, u) * u          # perpendicular offset
        res.update({
            "grip_span_mm": float(n * 1000),
            "com_offset_from_axis_mm": float(np.linalg.norm(d) * 1000),
            "com_offset_vertical_mm": float(d[2] * 1000),
            "com_offset_horizontal_mm": float(np.linalg.norm(d[:2]) * 1000),
            "patch_spread_left_mm": float(
                np.linalg.norm(np.ptp([p for p, _ in pts[fl]], axis=0)) * 1000),
            "patch_spread_right_mm": float(
                np.linalg.norm(np.ptp([p for p, _ in pts[fr]], axis=0)) * 1000),
            "normal_left_N": float(sum(w for _, w in pts[fl])),
            "normal_right_N": float(sum(w for _, w in pts[fr])),
        })
    return res


def main() -> int:
    out = []
    for asset in ("A01", "A04", "A07"):
        manifest = load_package(PKG / asset / "package.json", expected_asset_id=asset)
        for az in (0.0, 90.0):
            for hf in (0.3, 0.7):
                r = measure(manifest, PKG / asset, az, hf)
                r["asset"] = asset
                out.append(r)
                if "grip_span_mm" in r:
                    print(f"{asset} az{int(az):3d} h{hf}  pts L/R={r['n_left']}/{r['n_right']}"
                          f"  patch L/R={r['patch_spread_left_mm']:5.2f}/"
                          f"{r['patch_spread_right_mm']:5.2f}mm"
                          f"  span={r['grip_span_mm']:6.2f}mm"
                          f"  CoM off axis={r['com_offset_from_axis_mm']:5.2f}mm"
                          f" (v{r['com_offset_vertical_mm']:+6.2f} h"
                          f"{r['com_offset_horizontal_mm']:5.2f})"
                          f"  N L/R={r['normal_left_N']:6.2f}/{r['normal_right_N']:6.2f}"
                          f"  weight={r['weight_N']:5.3f}N")
                else:
                    print(f"{asset} az{int(az):3d} h{hf}  pts L/R={r['n_left']}/{r['n_right']}"
                          f"  -- no two-sided contact")
    Path("/root/grip_geom.json").write_text(json.dumps(out, indent=1))
    print("\nwrote /root/grip_geom.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
