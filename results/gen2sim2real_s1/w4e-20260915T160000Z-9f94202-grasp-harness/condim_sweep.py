"""The scene declares torsional friction and MuJoCo never reads it.

Every geom in the grasp scene carries `friction="1.2 0.02 0.002"` -- sliding,
TORSIONAL, rolling. `condim` is left at its default of 3, which models sliding
friction only, so the torsional coefficient is declared and discarded.

That matters here specifically. A01's gripped face is domed by 0.83 mm (a
property of the scanned mesh: its own convex hull has the same dome, and raising
CoACD's preprocess resolution does not change it), so the fingers meet it over
about 1.9 mm. Rotation about the line joining two such contacts IS rotation
about the contact normal, which is exactly what torsional friction resists and
exactly what A01 does 30-50 steps into every lift.

So `condim="4"` is set on the finger and hull geoms -- using the coefficient the
scene already declares, not a new one -- and the corrected sweep is re-run for
all three assets. Reported against the condim=3 arm so the effect is measured,
including whether it also makes the negatives pass, which would mean the setting
buys success by making everything stick.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, "/root")
import a07_grasplib as G  # noqa: E402

PKG = Path("/root/asset_packages")
BASE = G.SCENE.replace('<mujoco model="{asset}_grasp">',
                       '<mujoco model="{asset}_grasp">\n  <compiler angle="radian"/>')
CONDIM = (BASE
          .replace('type="box" size="0.006 {fw} {fh}"',
                   'type="box" size="0.006 {fw} {fh}" condim="4"')
          .replace("'friction=\"%s\" density=\"0\"'", "'friction=\"%s\" density=\"0\"'"))
assert 'condim="4"' in CONDIM


def patch_hull_condim(scene: str) -> str:
    return scene  # hull geoms are formatted in build(); patched there instead


ORIG_BUILD = G.build


def build_condim(*a, **k):
    xml, g = ORIG_BUILD(*a, **k)
    xml = xml.replace('group="3" friction=', 'group="3" condim="4" friction=')
    return xml, g


def sweep(asset: str, condim4: bool) -> dict:
    G.SCENE = CONDIM if condim4 else BASE
    G.build = build_condim if condim4 else ORIG_BUILD
    manifest = G.load_package(PKG / asset / "package.json", expected_asset_id=asset)
    grid, passed = [], 0
    for hf in G.HEIGHT_FRACTIONS:
        for az in G.AZIMUTHS_DEG:
            r = G.grasp(manifest, PKG / asset, az, hf, "coacd")
            grid.append({"az": az, "hf": hf, "verdict": r["verdict"],
                         "contacts_at_close": r.get("contacts_at_close", -1),
                         "contacts_at_end": r.get("contacts_at_end", -1)})
            passed += r["verdict"] == "PASS"
    best = next((g for g in grid if g["verdict"] == "PASS"), grid[0])
    negatives = {}
    for variant in ("no_hulls", "frictionless", "wide_gap"):
        r = G.grasp(manifest, PKG / asset, best["az"], best["hf"], variant)
        negatives[variant] = r["verdict"]
    return {"asset": asset, "condim4": condim4, "passed": passed,
            "total": len(grid), "grid": grid, "negatives": negatives}


def show(res: dict) -> None:
    print(f"{res['asset']}  condim={'4' if res['condim4'] else '3'}  "
          f"-> {res['passed']:2d}/{res['total']}   negatives: "
          + " ".join(f"{k}={v}" for k, v in res["negatives"].items()))
    for hf in G.HEIGHT_FRACTIONS:
        row = [g for g in res["grid"] if g["hf"] == hf]
        marks = []
        for g in row:
            m = {"PASS": "P", "FAIL": "s", "ERROR": "!"}.get(g["verdict"], "?")
            if m == "s" and g["contacts_at_close"] and not g["contacts_at_end"]:
                m = "d"
            marks.append(m)
        print(f"      h={hf}: " + "  ".join(marks))


def main() -> int:
    assets = sys.argv[1].split(",") if len(sys.argv) > 1 else ["A01", "A04", "A07"]
    out = []
    for asset in assets:
        for c4 in (False, True):
            r = sweep(asset, c4)
            show(r)
            out.append(r)
        print()
    Path("/root/condim_sweep.json").write_text(json.dumps(out, indent=1))
    print("wrote /root/condim_sweep.json   (both arms have compiler angle=radian)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
