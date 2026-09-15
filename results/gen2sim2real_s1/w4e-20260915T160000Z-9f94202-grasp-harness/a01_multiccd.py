"""Does A01 fail because the contact is a point where it should be a patch?

The grip geometry says the two finger contacts span only 1.2-2.7 mm of the
object while the finger face is 42.6 x 16 mm pressed flat against a 43 x 19 mm
end face. A face-to-face contact that narrow is not a property of the object:
MuJoCo's convex collision returns very few points per geom pair unless
`multiccd` is enabled, and two near-point contacts give a flat slab nothing to
resist rotation about the line joining them -- which is exactly the failure the
trace shows, starting 30-50 steps into the lift with the grip otherwise intact.

So the flag is flipped and the whole 18-pose sweep re-run. If A01's 0/18 is an
artifact of point contacts, poses start holding; if it is a property of the
object and this gripper, 0/18 survives. Both outcomes are informative, and the
same run is done for A04 and A07 so the flag's effect is not read off one asset.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/root")
import a07_grasplib as G  # noqa: E402
import mujoco  # noqa: E402

PKG = Path("/root/asset_packages")
PATCHED = G.SCENE.replace(
    '<option timestep="{dt}" gravity="0 0 -9.81"/>',
    '<option timestep="{dt}" gravity="0 0 -9.81">\n'
    '    <flag multiccd="enable"/>\n  </option>')


def sweep(asset: str, multiccd: bool) -> dict:
    G.SCENE = PATCHED if multiccd else ORIGINAL
    manifest = G.load_package(PKG / asset / "package.json", expected_asset_id=asset)
    grid, passed = [], 0
    for hf in G.HEIGHT_FRACTIONS:
        for az in G.AZIMUTHS_DEG:
            r = G.grasp(manifest, PKG / asset, az, hf, "coacd")
            grid.append({"az": az, "hf": hf, "verdict": r["verdict"],
                         "reason": r.get("reason", ""),
                         "contacts_at_close": r.get("contacts_at_close", -1),
                         "contacts_at_end": r.get("contacts_at_end", -1)})
            passed += r["verdict"] == "PASS"
    return {"asset": asset, "multiccd": multiccd, "passed": passed,
            "total": len(grid), "grid": grid}


def show(res: dict) -> None:
    sym = {"PASS": "P", "FAIL": "s", "ERROR": "!"}
    print(f"{res['asset']} multiccd={str(res['multiccd']):5s} "
          f"-> {res['passed']:2d}/{res['total']}")
    for hf in G.HEIGHT_FRACTIONS:
        row = [g for g in res["grid"] if g["hf"] == hf]
        marks = []
        for g in row:
            m = sym.get(g["verdict"], "?")
            if m == "s" and g["contacts_at_close"] and not g["contacts_at_end"]:
                m = "d"
            marks.append(m)
        print(f"     h={hf}: " + "  ".join(marks))


def main() -> int:
    assets = sys.argv[1].split(",") if len(sys.argv) > 1 else ["A01"]
    out = []
    for asset in assets:
        for flag in (False, True):
            r = sweep(asset, flag)
            show(r)
            out.append(r)
    Path("/root/multiccd_sweep.json").write_text(json.dumps(out, indent=1))
    print("\nwrote /root/multiccd_sweep.json")
    return 0


ORIGINAL = G.SCENE

if __name__ == "__main__":
    raise SystemExit(main())
