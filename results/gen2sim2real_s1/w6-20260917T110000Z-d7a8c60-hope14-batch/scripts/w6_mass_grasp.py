"""Does the package mass defect change what the grasp sweep concluded?

The three W1 packages record the STANDALONE compiled mass of their source
MJCF, which counts the visual mesh's own density; a LIBERO task scene does not
(robosuite gives visual copies no mass).  A01 is 2.00x, A04 7.33x and A07 8.21x
heavier in the package than in the benchmark.  `grasp_harness.inertial_from_mjcf`
reads mass straight out of the package MJCF, so every n/18 in W4e/W4f was
measured on an object that heavy.

This runs the same sweep twice per asset, identical in every way except the
mass and the inertia scaled with it, and prints both grids.  A friction-limited
grasp gets easier as the object gets lighter, so the corrected arm should do no
worse; what matters is whether any VERDICT moves, because the verdicts are what
the earlier rounds concluded from.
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
from libero_asset_mass import simulated_mass_kg  # noqa: E402

PKG = Path("/root/asset_packages")
SOURCE_MJCF = {
    "A01": "/root/openvla-oft/LIBERO/libero/libero/assets/stable_hope_objects/cream_cheese/cream_cheese.xml",
    "A04": "/root/openvla-oft/LIBERO/libero/libero/assets/turbosquid_objects/porcelain_mug/porcelain_mug.xml",
    "A07": "/root/openvla-oft/LIBERO/libero/libero/assets/stable_scanned_objects/akita_black_bowl/akita_black_bowl.xml",
}


def geometry(manifest, root):
    ref = Path(manifest["physics"]["canonical_mesh"]["path"])
    visual = ref if ref.is_absolute() else root / ref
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
        corrected = simulated_mass_kg(SOURCE_MJCF[asset])["mass_kg"]
        factor = corrected / inertial["mass_kg"]
        arms = {
            "as_shipped": dict(inertial),
            # inertia scales linearly with mass at fixed geometry, so the
            # corrected arm is the same object, not a lighter differently-shaped one
            "corrected_mass": dict(inertial, mass_kg=corrected,
                                   inertia_diag=[v * factor
                                                 for v in inertial["inertia_diag"]]),
        }
        print(f"=== {asset}: package {inertial['mass_kg']:.6f} kg -> simulated "
              f"{corrected:.6f} kg ({1/factor:.2f}x lighter), {len(hulls)} hulls ===",
              flush=True)
        row = {"asset": asset, "package_mass_kg": inertial["mass_kg"],
               "simulated_mass_kg": corrected, "overweight_factor": 1 / factor, "arms": {}}
        for name, inert in arms.items():
            res = H.sweep(visual, hulls, mesh, inert, condim=3)
            print(f"  {name:15s} {res['poses_passed']}/{res['poses_total']} "
                  f"verdict={res['verdict']}", flush=True)
            print(H.grid_string(res), flush=True)
            row["arms"][name] = {"poses_passed": res["poses_passed"],
                                 "poses_total": res["poses_total"],
                                 "verdict": res["verdict"],
                                 "grid": H.grid_string(res),
                                 "negatives": {k: v["verdict"] for k, v in res["negatives"].items()},
                                 "non_discriminating": res["non_discriminating_negatives"]}
        a, b = row["arms"]["as_shipped"], row["arms"]["corrected_mass"]
        print(f"  -> {a['poses_passed']}/18 -> {b['poses_passed']}/18, "
              f"verdict {a['verdict']} -> {b['verdict']}\n", flush=True)
        out.append(row)
    Path("/root/w6_mass_grasp.json").write_text(json.dumps(out, indent=1, default=str))
    print("wrote /root/w6_mass_grasp.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
