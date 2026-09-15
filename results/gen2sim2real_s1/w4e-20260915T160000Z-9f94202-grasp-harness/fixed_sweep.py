"""The 18-pose grasp sweep, with the hand actually rotated.

The scene wrote `euler="0 0 {yaw}"` with `yaw = math.radians(azimuth_deg)` and
declared no `<compiler angle=...>`. MuJoCo's default is DEGREES, so the six
azimuths produced hand yaws of 0.00, 0.52, 1.05, 1.57, 2.09 and 2.62 degrees:
every pose approached from within 2.6 deg of world +x. The gripper opening,
computed by `width_along` along the REQUESTED azimuth, therefore belonged to a
direction the fingers never took -- at az=90 on A01 the fingers were commanded
to close to +-17.3 mm along x while the object is +-41.5 mm wide there.

Adding `<compiler angle="radian"/>` is the whole fix. Both arms are run here,
same code, same seeds, so the size of the error is measured rather than
asserted, and the negatives are re-run too: a sweep that never rotated the hand
is also a sweep whose `wide_gap` negative was opened along the wrong axis, which
is a live candidate for w1c's unexplained non-discriminating control.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, "/root")
import a07_grasplib as G  # noqa: E402

PKG = Path("/root/asset_packages")
ORIGINAL = G.SCENE
FIXED = G.SCENE.replace(
    '<mujoco model="{asset}_grasp">',
    '<mujoco model="{asset}_grasp">\n  <compiler angle="radian"/>')
assert FIXED != ORIGINAL


def sweep(asset: str, fixed: bool) -> dict:
    G.SCENE = FIXED if fixed else ORIGINAL
    manifest = G.load_package(PKG / asset / "package.json", expected_asset_id=asset)
    grid, passed = [], 0
    for hf in G.HEIGHT_FRACTIONS:
        for az in G.AZIMUTHS_DEG:
            r = G.grasp(manifest, PKG / asset, az, hf, "coacd")
            grid.append({"az": az, "hf": hf, "verdict": r["verdict"],
                         "reason": r.get("reason", ""),
                         "width_m": r.get("width_m"),
                         "contacts_at_close": r.get("contacts_at_close", -1),
                         "contacts_at_end": r.get("contacts_at_end", -1)})
            passed += r["verdict"] == "PASS"
    negatives = {}
    for variant in ("no_hulls", "frictionless", "wide_gap"):
        best = max(grid, key=lambda g: (g["verdict"] == "PASS", -g["hf"]))
        if variant == "wide_gap":
            r = G.grasp(manifest, PKG / asset, best["az"], best["hf"], "coacd")
            # wide_gap is built by the harness itself; re-run through it
        r = G.grasp(manifest, PKG / asset, best["az"], best["hf"], variant)
        negatives[variant] = {"verdict": r["verdict"],
                              "contacts_at_close": r.get("contacts_at_close", -1),
                              "contacts_at_end": r.get("contacts_at_end", -1)}
    return {"asset": asset, "compiler_radian": fixed, "passed": passed,
            "total": len(grid), "grid": grid, "negatives": negatives}


def show(res: dict) -> None:
    print(f"{res['asset']}  compiler_radian={str(res['compiler_radian']):5s} "
          f"-> {res['passed']:2d}/{res['total']}   negatives: "
          + " ".join("%s=%s" % (k, v["verdict"]) for k, v in res["negatives"].items()))
    for hf in G.HEIGHT_FRACTIONS:
        row = [g for g in res["grid"] if g["hf"] == hf]
        marks = []
        for g in row:
            m = {"PASS": "P", "FAIL": "s", "ERROR": "!"}.get(g["verdict"], "?")
            if m == "s" and g["contacts_at_close"] and not g["contacts_at_end"]:
                m = "d"
            marks.append(m)
        print(f"      h={hf}: " + "  ".join(marks)
              + "   widths " + " ".join("%5.1f" % (g["width_m"] * 1000) for g in row))


def main() -> int:
    assets = sys.argv[1].split(",") if len(sys.argv) > 1 else ["A01", "A04", "A07"]
    out = []
    for asset in assets:
        for fixed in (False, True):
            r = sweep(asset, fixed)
            show(r)
            out.append(r)
        print()
    Path("/root/fixed_sweep.json").write_text(json.dumps(out, indent=1))
    print("wrote /root/fixed_sweep.json   (az order: 0 30 60 90 120 150)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
