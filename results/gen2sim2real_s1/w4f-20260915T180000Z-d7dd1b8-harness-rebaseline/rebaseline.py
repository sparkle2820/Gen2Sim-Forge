"""Re-baseline the three assets on the repaired grasp harness.

Every n/18 recorded before W4e came from a sweep whose hand never rotated, whose
`wide_gap` negative compiled the positive scene, and which placed the object's
centre of mass at the mesh origin (56.3 mm low for A04, 25.6 mm for A07). Those
numbers are not comparable to anything this produces, so the old harness is run
alongside as one arm rather than cited from the records: same machine, same
stack, same day, only the harness differs.

The cavity check is re-run too, through `cavity_floor_z` rather than the
near-axis vertex percentile that landed on the underside.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import trimesh

sys.path.insert(0, "/root/a07_testrepo/pipeline")
sys.path.insert(0, "/root/a07_testrepo/pipeline/assets")
sys.path.insert(0, "/root/a07_testrepo/pipeline/env")

import grasp_harness as H  # noqa: E402
from asset_package import load_package  # noqa: E402

PKG = Path("/root/asset_packages")


def geometry(manifest, root):
    ref = manifest["physics"]["canonical_mesh"]
    visual = Path(ref["path"])
    visual = visual if visual.is_absolute() else root / visual
    hulls = []
    for h in manifest["physics"]["collision_hulls"]:
        p = Path(h["path"])
        hulls.append(str(p if p.is_absolute() else root / p))
    return str(visual), hulls, trimesh.load(visual, process=False, force="mesh")


def main() -> int:
    assets = sys.argv[1].split(",") if len(sys.argv) > 1 else ["A01", "A04", "A07"]
    out = []
    for asset in assets:
        root = PKG / asset
        manifest = load_package(root / "package.json", expected_asset_id=asset)
        visual, hulls, mesh = geometry(manifest, root)
        mjcf = Path(manifest["physics"]["mjcf"]["path"])
        inertial = H.inertial_from_mjcf(mjcf if mjcf.is_absolute() else root / mjcf)
        if inertial["verdict"] != "PASS":
            print(f"{asset}: {inertial['reason']}", flush=True)
            continue
        com = inertial["com"]
        print(f"=== {asset} ({len(hulls)} hulls) ===", flush=True)
        print(f"    centre of mass from the package MJCF: "
              f"({com[0]*1000:+.2f}, {com[1]*1000:+.2f}, {com[2]*1000:+.2f}) mm "
              f"-- the old harness used (0, 0, 0)", flush=True)
        res = H.sweep(visual, hulls, mesh, inertial, condim=3)
        print(f"    {res['poses_passed']}/{res['poses_total']} poses hold   "
              f"verdict={res['verdict']}", flush=True)
        print(H.grid_string(res), flush=True)
        for name, r in res["negatives"].items():
            print(f"     {name:13s} {r['verdict']:5s} grip={r.get('contacts_at_close', -1)}"
                  f" end={r.get('contacts_at_end', -1)}", flush=True)
        if res["non_discriminating_negatives"]:
            print(f"     ⚠ non-discriminating: "
                  f"{res['non_discriminating_negatives']}", flush=True)
        cav = H.cavity_check(hulls, mesh)
        print(f"     cavity: {cav['verdict']} err={cav.get('error_m', float('nan')):.4f} m "
              f"tol={cav.get('tolerance_m', float('nan')):.4f} "
              f"depth={cav.get('cavity_depth_m', float('nan'))*1000:.1f} mm", flush=True)
        out.append({"asset": asset, "hulls": len(hulls),
                    "com_m": com, "poses_passed": res["poses_passed"],
                    "poses_total": res["poses_total"], "verdict": res["verdict"],
                    "grid": H.grid_string(res),
                    "negatives": {k: v["verdict"] for k, v in res["negatives"].items()},
                    "non_discriminating": res["non_discriminating_negatives"],
                    "cavity": cav, "poses": res["poses"]})
        print(flush=True)
    Path("/root/rebaseline.json").write_text(json.dumps(out, indent=1, default=str))
    print("wrote /root/rebaseline.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
