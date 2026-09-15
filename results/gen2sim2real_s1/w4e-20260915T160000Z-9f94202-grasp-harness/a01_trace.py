"""Why does A01 lose the object in all 18 poses? Traced, not guessed.

w1c proposed "a flat object topples when lifted from a low grip point" and
marked it unverified. On MuJoCo 3.13 the failure mode moved: `d` (gripped then
dropped) now happens mostly at h=0.7, four of six poses, against one of six at
h=0.3 -- the opposite of that story. And W4d's coverage ruler says A01's single
hull deviates from its visual surface by at most 1.24 mm, so this is not a
collision-geometry problem at all.

So the rollout is traced instead of sampled at its endpoints: per step, the
object's tilt from its settled orientation, its position relative to the hand,
the number of finger-hull contacts, and the normal force through them. Toppling
and sliding make different traces -- toppling turns the object while it stays
between the fingers, sliding keeps it upright while the relative position walks
down -- and the step at which contact is lost says which came first.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/root")
os.environ.setdefault("ASSETS", "A01")
import mujoco  # noqa: E402
from a07_grasplib import (  # noqa: E402
    CLOSE, HOLD, LIFT, LIFT_M, SETTLE, build, load_package)

PKG = Path("/root/asset_packages")


def quat_angle(q0, q1) -> float:
    """Angle of the rotation taking q0 to q1, in degrees."""
    d = abs(float(np.dot(np.asarray(q0), np.asarray(q1))))
    return float(np.degrees(2.0 * np.arccos(min(1.0, d))))


def trace(manifest, root, az, hf):
    xml, g = build(manifest, root, az, hf, "coacd")
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    gid = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i): i
           for i in range(model.ngeom)}
    fingers = {gid["finger_l"], gid["finger_r"]}
    hulls = {i for n, i in gid.items() if n and n.startswith("hull")}
    floor = gid.get("floor")
    ids = {n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
           for n in ("lift", "fl", "fr")}
    obj = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "object")
    hand = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hand")

    def contacts():
        hits, force, on_floor = set(), 0.0, False
        buf = np.zeros(6)
        for i in range(data.ncon):
            c = data.contact[i]
            a, b = c.geom1, c.geom2
            if (a in fingers and b in hulls) or (b in fingers and a in hulls):
                hits.add(a if a in fingers else b)
                mujoco.mj_contactForce(model, data, i, buf)
                force += abs(float(buf[0]))
            if floor is not None and (a == floor or b == floor) and (a in hulls or b in hulls):
                on_floor = True
        return len(hits), force, on_floor

    for _ in range(SETTLE):
        mujoco.mj_step(model, data)
    q0 = np.array(data.xquat[obj])
    rel0 = np.array(data.xpos[obj]) - np.array(data.xpos[hand])
    settled_z = float(data.xpos[obj][2])

    rows, delta = [], g["open_x"] - g["close_x"]
    phases = ([("close", CLOSE)] + [("lift", LIFT)] + [("hold", HOLD)])
    step = 0
    for phase, n in phases:
        for t in range(n):
            if phase == "close":
                f = (t + 1) / CLOSE
                data.ctrl[ids["fl"]] = -delta * f
                data.ctrl[ids["fr"]] = delta * f
            elif phase == "lift":
                data.ctrl[ids["lift"]] = LIFT_M * (t + 1) / LIFT
            mujoco.mj_step(model, data)
            step += 1
            if step % 10:
                continue
            nc, force, on_floor = contacts()
            rel = np.array(data.xpos[obj]) - np.array(data.xpos[hand])
            rows.append({"step": step, "phase": phase,
                         "tilt_deg": quat_angle(q0, data.xquat[obj]),
                         "rel_dx_mm": float((rel - rel0)[0] * 1000),
                         "rel_dy_mm": float((rel - rel0)[1] * 1000),
                         "rel_dz_mm": float((rel - rel0)[2] * 1000),
                         "obj_dz_mm": float((data.xpos[obj][2] - settled_z) * 1000),
                         "contacts": nc, "normal_N": force, "on_floor": on_floor})
    return rows, g


def main() -> int:
    asset = sys.argv[1] if len(sys.argv) > 1 else "A01"
    manifest = load_package(PKG / asset / "package.json", expected_asset_id=asset)
    out = {}
    for az, hf in ((0.0, 0.3), (90.0, 0.3), (0.0, 0.7), (90.0, 0.7)):
        rows, g = trace(manifest, PKG / asset, az, hf)
        key = f"az{int(az)}_h{hf}"
        out[key] = {"width_m": g["width"], "rows": rows}
        lost = next((r for r in rows if r["phase"] != "close" and r["contacts"] == 0), None)
        peak_tilt = max(r["tilt_deg"] for r in rows)
        end = rows[-1]
        at_loss = lost or end
        print(f"{asset} {key:12s} width={g['width']*1000:6.2f}mm  "
              f"peak_tilt={peak_tilt:6.2f}deg  "
              f"lost_contact@{at_loss['step'] if lost else -1:5d} "
              f"(tilt {at_loss['tilt_deg']:5.2f}deg, rel dz {at_loss['rel_dz_mm']:+7.2f}mm, "
              f"dxy {np.hypot(at_loss['rel_dx_mm'], at_loss['rel_dy_mm']):6.2f}mm)  "
              f"| end: obj_dz {end['obj_dz_mm']:+7.2f}mm tilt {end['tilt_deg']:5.2f}deg "
              f"contacts {end['contacts']}")
    Path(f"/root/{asset}_trace.json").write_text(json.dumps(out, indent=1))
    print(f"\nwrote /root/{asset}_trace.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
