#!/usr/bin/env python3
"""Run the physics checks over a whole batch of packages.

A batch that produces fourteen manifests has proved that fourteen manifests can
be written.  What it has not proved is that anything can USE them, and the
cheapest end-to-end proof is the check the packages exist for: load each one
through `load_package` (which verifies every file against its recorded sha256),
read its inertial block, and run the grasp sweep and the cavity probe.

This also puts the family's physics face in one table, which is the first time
this line has had more than three objects to look at.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import trimesh

_p = os.path.abspath(__file__)
while os.path.basename(_p) != "pipeline" and _p != "/":
    _p = os.path.dirname(_p)
sys.path.insert(0, _p)
from _modpath import setup_remote  # noqa: E402

setup_remote()

import grasp_harness as H  # noqa: E402
from asset_package import load_package  # noqa: E402


def geometry(manifest, root: Path):
    ref = Path(manifest["physics"]["canonical_mesh"]["path"])
    visual = ref if ref.is_absolute() else root / ref
    hulls = [str(Path(h["path"]) if Path(h["path"]).is_absolute() else root / h["path"])
             for h in manifest["physics"]["collision_hulls"]]
    return str(visual), hulls, trimesh.load(visual, process=False, force="mesh")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--packages", required=True)
    ap.add_argument("--assets", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-sweep", action="store_true",
                    help="cavity probe only; the sweep is the slow half")
    args = ap.parse_args()
    root_all = Path(args.packages)
    ids = ([a.strip() for a in args.assets.split(",") if a.strip()]
           or sorted(d.name for d in root_all.iterdir() if (d / "package.json").is_file()))

    import mujoco
    rows = []
    print("stack: mujoco %s" % mujoco.__version__)
    print("%-5s %6s %10s %8s %7s %-9s %-26s %s" % (
        "asset", "hulls", "mass kg", "poses", "verdict", "cavity", "non-discriminating", "s"))
    for aid in ids:
        t0 = time.time()
        root = root_all / aid
        try:
            manifest = load_package(root / "package.json", expected_asset_id=aid)
            visual, hulls, mesh = geometry(manifest, root)
            mjcf = Path(manifest["physics"]["mjcf"]["path"])
            inertial = H.inertial_from_mjcf(mjcf if mjcf.is_absolute() else root / mjcf)
            if inertial["verdict"] != "PASS":
                raise RuntimeError(inertial["reason"])
            cav = H.cavity_check(hulls, mesh)
            row = {"asset": aid, "hulls": len(hulls), "mass_kg": inertial["mass_kg"],
                   "com_m": inertial["com"], "inertia_frame": inertial.get("inertia_frame"),
                   "cavity": {k: v for k, v in cav.items() if not isinstance(v, (list, dict))}}
            if not args.skip_sweep:
                res = H.sweep(visual, hulls, mesh, inertial, condim=3)
                row.update(poses_passed=res["poses_passed"], poses_total=res["poses_total"],
                           verdict=res["verdict"], grid=H.grid_string(res),
                           negatives={k: v["verdict"] for k, v in res["negatives"].items()},
                           non_discriminating=res["non_discriminating_negatives"])
            row["seconds"] = round(time.time() - t0, 1)
            rows.append(row)
            print("%-5s %6d %10.6f %8s %7s %-9s %-26s %.1f" % (
                aid, row["hulls"], row["mass_kg"],
                "%d/%d" % (row.get("poses_passed", -1), row.get("poses_total", -1))
                if not args.skip_sweep else "-",
                row.get("verdict", "-"), cav.get("verdict", "-"),
                ",".join(row.get("non_discriminating", [])) or "-", row["seconds"]), flush=True)
        except Exception as exc:
            rows.append({"asset": aid, "error": "%s: %s" % (type(exc).__name__, exc)})
            print("%-5s ERROR %s" % (aid, exc), flush=True)
    Path(args.out).write_text(json.dumps(
        {"mujoco": mujoco.__version__, "packages": str(root_all), "assets": rows},
        indent=2, default=str), encoding="utf-8")
    ok = sum(1 for r in rows if "error" not in r)
    print("\n%d/%d packages loaded and checked -> %s" % (ok, len(rows), args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
