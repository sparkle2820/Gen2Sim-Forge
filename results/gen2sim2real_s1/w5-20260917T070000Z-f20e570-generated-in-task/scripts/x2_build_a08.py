#!/usr/bin/env python
"""W5 step 4: the A08 package -- LIBERO's tomato_sauce benchmark can with the
same two faces as G01 (physics: voxel-repaired mesh + CoACD from the
physicalize round; appearance: dense-300 fit from the A08 S3 run), so the
gsplat-original arm of step 7 renders the benchmark through exactly the
pipeline the generated one goes through.  Object frame = LIBERO's own (the S3
canonical is the MJCF body frame), so T_object_splat is the identity."""
import json
import shutil
import sys
from pathlib import Path

import mujoco
import numpy as np
import trimesh

for d in ("", "assets", "appearance", "env"):
    sys.path.insert(0, "/root/a07_testrepo/pipeline/" + d)
import _modpath  # noqa: F401,E402
from asset_package import build_package, load_package, write_package  # noqa: E402
from appearance_gsplat_artifact import COLOR_DIRECT_RGB, write_gsplat_npz_v2  # noqa: E402

AID = "A08"
PKG = Path("/root/asset_packages") / AID
RUN = Path("/root/w5_appearance/run_a08")
CANON = RUN / "canonical_asset" / AID / "canonical.obj"          # S3 canonical (LIBERO body frame)
REPAIRED = Path("/root/w5_phys/benchmark/canonical.obj")           # watertight, same frame
HULLS = sorted(Path("/root/w5_phys/benchmark/coacd/assets/canonical-b8f14ac86f").glob("part_*.obj"))
DENSE = Path("/root/x2/gs_dense_A08.npz")
IMPORT = next(a for a in json.loads((RUN / "import_report.json").read_text())["assets"] if a["asset_id"] == AID)
PHYSICALIZE = json.loads(Path("/root/w5_phys/physicalize.json").read_text())[0]
BENCH_MASS = 0.02663
BENCH_MASS_SRC = ("libero_10 t0 compiled body mass of tomato_sauce_1_main, 0.02663 kg (LIBERO tomato_sauce.xml "
                  "density=100 over its 24 collision boxes), read from warp_vec_env.libero_model_and_inits on 2026-09-17; "
                  "import_report total_mass_kg=%s" % IMPORT.get("total_mass_kg"))


def main():
    canon = trimesh.load(CANON, process=False, force="mesh")
    rep = trimesh.load(REPAIRED, process=False, force="mesh")
    assert rep.is_watertight
    d = np.abs(np.asarray(canon.bounds) - np.asarray(rep.bounds)).max() * 1000
    print("S3 canonical vs repaired bounds differ by %.2f mm (same frame check)" % d)
    assert d < 1.0, d
    I = rep.moment_inertia * (BENCH_MASS / rep.mass)
    eig = np.linalg.eigvalsh((I + I.T) / 2); com = rep.center_mass
    full = [I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]]
    if PKG.exists():
        shutil.rmtree(PKG)
    PKG.mkdir(parents=True)
    mjcf = PKG / ("%s.xml" % AID)
    mjcf.write_text("""<mujoco model="{aid}_package">
  <compiler angle="radian" meshdir=""/>
  <asset>
    <mesh name="{aid}_visual" file="{canon}"/>
{hull_assets}
  </asset>
  <worldbody>
    <body name="{aid}" pos="0 0 0">
      <freejoint name="{aid}_free"/>
      <inertial pos="{cx} {cy} {cz}" mass="{mass}" fullinertia="{f0} {f1} {f2} {f3} {f4} {f5}"/>
      <geom name="{aid}_visual" type="mesh" mesh="{aid}_visual" group="2" contype="0" conaffinity="0" density="0"/>
{hull_geoms}
    </body>
  </worldbody>
</mujoco>
""".format(aid=AID, canon=CANON, hull_assets="\n".join('    <mesh name="%s_hull%d" file="%s"/>' % (AID, i, h) for i, h in enumerate(HULLS)),
           hull_geoms="\n".join('      <geom name="%s_hull%d" type="mesh" mesh="%s_hull%d" group="3"/>' % (AID, i, AID, i) for i in range(len(HULLS))),
           cx=com[0], cy=com[1], cz=com[2], mass=BENCH_MASS, f0=full[0], f1=full[1], f2=full[2], f3=full[3], f4=full[4], f5=full[5]))
    model = mujoco.MjModel.from_xml_path(str(mjcf)); bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, AID)
    print("package MJCF compiles: mass %.5f kg inertia %s" % (model.body_mass[bid], model.body_inertia[bid].round(9).tolist()))
    dense = dict(np.load(DENSE)); art = PKG / ("%s_gs_dense300.npz" % AID)
    art_sha = write_gsplat_npz_v2(art, color_encoding=COLOR_DIRECT_RGB, means_splat_m=dense["means"].astype(np.float32),
                                  quats_wxyz=dense["quats"].astype(np.float32), scales_m=dense["scales"].astype(np.float32),
                                  opacities=dense["opac"].astype(np.float32), sh_coefficients=dense["rgb"].astype(np.float32)[:, None, :])
    fit_rep = json.loads(Path(str(DENSE) + ".report.json").read_text())
    qa = PKG / ("%s_qa.json" % AID)
    qa.write_text(json.dumps({"geometry_gate": {"status": "NOT_SCORED", "note": "gate v4 calibrated on A01/A04/A07 only"},
                              "appearance_fit": fit_rep, "mjcf": {"compiles": True, "body_mass_total_kg": float(model.body_mass.sum()), "declared_mass_kg": BENCH_MASS},
                              "canonical_is_watertight": bool(canon.is_watertight), "repaired_is_watertight": True,
                              "physicalize": {k: PHYSICALIZE[k] for k in ("extents_mm", "repaired", "coacd")}, "frame": "LIBERO tomato_sauce (S3 canonical = MJCF body frame)"}, indent=2))
    manifest = build_package(
        asset_id=AID, canonical_mesh=CANON, mjcf=mjcf, collision_hulls=HULLS,
        properties={"mass_kg": BENCH_MASS, "source": BENCH_MASS_SRC, "inertia_source": "repaired watertight mesh inertia rescaled to the benchmark mass",
                    "inertia_diag_kg_m2": [float(v) for v in eig], "inertia_full_object_frame": [float(v) for v in full], "repaired_volume_m3": float(rep.volume)},
        appearance_artifact=art, color_encoding=COLOR_DIRECT_RGB, T_object_splat=np.eye(4).tolist(), qa_report=qa, root=PKG,
        extra={"canonical_geometry_hash": IMPORT.get("canonical_geometry_hash"), "physics_snapshot_sha256": IMPORT.get("physics_snapshot_sha256"),
               "coacd_directory": "canonical-b8f14ac86f", "appearance_release_status": "candidate",
               "appearance_release_reason": "300-view fit @8333 on A08's own renders (%.3f dB); geometry gate not scored" % fit_rep["psnr_mean"],
               "appearance_artifact_sha256": art_sha, "s3_run_dir": str(RUN), "role": "benchmark counterpart of G01 for W5 step 7"})
    write_package(PKG / "package.json", manifest)
    back = load_package(PKG / "package.json", expected_asset_id=AID)
    print("package written and re-loaded:", back["asset_id"], "artifact", art.name, art_sha[:12])


if __name__ == "__main__":
    main()
