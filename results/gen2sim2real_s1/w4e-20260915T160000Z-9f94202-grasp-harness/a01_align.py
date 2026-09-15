"""Is the finger face parallel to the object face it grips?

A01 is a cream-cheese box and its single hull has exactly the volume of its
bounding box, so the surfaces being pinched are flat rectangles. A flat finger
on a flat face should make a wide patch; the measured patch is 1.2-1.9 mm, which
is what an EDGE contact looks like. The sweep chooses its approach azimuth in
the WORLD frame and never asks which way the object is actually facing, so a few
degrees of settled yaw would turn every face-on grip into an edge-on one.

Measured here, at the end of closing: the object's yaw after settling, the angle
between each contact normal and the finger's closing direction, and the angle
between the closing direction and the nearest face normal of the hull. If the
faces are square to the fingers these are all near zero and the narrow patch
needs another explanation; if they are not, the sweep has been gripping corners.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/root")
import mujoco  # noqa: E402
import trimesh  # noqa: E402
from a07_grasplib import CLOSE, SETTLE, build, geometry, load_package  # noqa: E402

PKG = Path("/root/asset_packages")


def yaw_of(quat) -> float:
    w, x, y, z = [float(v) for v in quat]
    return math.degrees(math.atan2(2.0 * (w * z + x * y),
                                   1.0 - 2.0 * (y * y + z * z)))


def main() -> int:
    out = []
    for asset in ("A01", "A04", "A07"):
        manifest = load_package(PKG / asset / "package.json", expected_asset_id=asset)
        _, hull_paths, _ = geometry(manifest, PKG / asset)
        hulls = [trimesh.load(h, process=False, force="mesh") for h in hull_paths]
        for az in (0.0, 90.0):
            for hf in (0.3, 0.7):
                xml, g = build(manifest, PKG / asset, az, hf, "coacd")
                model = mujoco.MjModel.from_xml_string(xml)
                data = mujoco.MjData(model)
                mujoco.mj_forward(model, data)
                gid = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i): i
                       for i in range(model.ngeom)}
                fl, fr = gid["finger_l"], gid["finger_r"]
                hset = {i for n, i in gid.items() if n and n.startswith("hull")}
                ids = {n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
                       for n in ("fl", "fr")}
                obj = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "object")

                for _ in range(SETTLE):
                    mujoco.mj_step(model, data)
                settled_yaw = yaw_of(data.xquat[obj])
                delta = g["open_x"] - g["close_x"]
                for t in range(CLOSE):
                    f = (t + 1) / CLOSE
                    data.ctrl[ids["fl"]] = -delta * f
                    data.ctrl[ids["fr"]] = delta * f
                    mujoco.mj_step(model, data)

                u = np.array([math.cos(math.radians(az)),
                              math.sin(math.radians(az)), 0.0])
                normals = []
                for i in range(data.ncon):
                    c = data.contact[i]
                    a, b = c.geom1, c.geom2
                    if (a in (fl, fr) and b in hset) or (b in (fl, fr) and a in hset):
                        n = np.array(c.frame[:3])
                        normals.append(math.degrees(math.acos(
                            min(1.0, abs(float(np.dot(n, u)))))))
                # the hull face most nearly square to the closing direction
                R = np.array(data.xmat[obj]).reshape(3, 3)
                best = 90.0
                for h in hulls:
                    nw = np.asarray(h.face_normals) @ R.T
                    ang = np.degrees(np.arccos(np.clip(np.abs(nw @ u), 0, 1)))
                    area = np.asarray(h.area_faces)
                    big = area > 0.3 * area.max()
                    if big.any():
                        best = min(best, float(ang[big].min()))
                row = {"asset": asset, "az": az, "hf": hf,
                       "settled_yaw_deg": settled_yaw,
                       "contact_normal_vs_close_deg": normals,
                       "best_large_face_vs_close_deg": best}
                print(f"{asset} az{int(az):3d} h{hf}  settled_yaw={settled_yaw:+7.2f}deg  "
                      f"contact normals off close dir: "
                      f"{['%.2f' % v for v in normals]}  "
                      f"largest face off close dir: {best:6.2f}deg")
                out.append(row)
    Path("/root/align.json").write_text(json.dumps(out, indent=1))
    print("\nwrote /root/align.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
