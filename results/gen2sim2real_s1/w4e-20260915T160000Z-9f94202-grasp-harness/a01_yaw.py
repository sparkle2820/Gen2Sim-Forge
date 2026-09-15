"""How far does the hand actually rotate for each of the six azimuths?

The scene writes the hand's orientation as `euler="0 0 {yaw}"` with
`yaw = math.radians(azimuth_deg)`, and defines no `<compiler angle=...>`.
MuJoCo's default is DEGREES. If that is what is happening, `az=90` asks for
90 degrees and gets 1.5708 of them, every pose in the sweep approaches from
almost the same direction, and the gripper opening -- which IS computed along
the requested azimuth -- belongs to a direction the fingers never take.

This reads the built model rather than the XML: where the finger actually slides
in world coordinates, and the angle between that and the direction the width was
measured along.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/root")
import mujoco  # noqa: E402
from a07_grasplib import AZIMUTHS_DEG, build, load_package  # noqa: E402

PKG = Path("/root/asset_packages")


def main() -> int:
    asset = sys.argv[1] if len(sys.argv) > 1 else "A01"
    manifest = load_package(PKG / asset / "package.json", expected_asset_id=asset)
    print(f"{'requested az':>13} {'hand yaw in model':>18} {'close dir (world)':>26} "
          f"{'off requested':>14} {'width used':>11}")
    for az in AZIMUTHS_DEG:
        xml, g = build(manifest, PKG / asset, az, 0.5, "coacd")
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        hand = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hand")
        R = np.array(data.xmat[hand]).reshape(3, 3)
        close = R @ np.array([1.0, 0.0, 0.0])       # the fingers' slide axis
        actual = math.degrees(math.atan2(close[1], close[0]))
        u = np.array([math.cos(math.radians(az)), math.sin(math.radians(az)), 0.0])
        off = math.degrees(math.acos(min(1.0, abs(float(np.dot(close, u))))))
        print(f"{az:12.1f}° {actual:16.4f}° {str(np.round(close, 4)):>26} "
              f"{off:12.2f}° {g['width']*1000:9.2f}mm")
    print("\nIf the second column tracks the first, the sweep rotates the hand.")
    print("If it stays near zero, every pose approaches from the same side and")
    print("the six azimuths are one azimuth.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
