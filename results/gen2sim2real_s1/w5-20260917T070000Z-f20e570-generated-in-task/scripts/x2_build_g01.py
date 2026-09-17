#!/usr/bin/env python
"""W5 step 4: the G01 asset package, plus the LIBERO object XML that step 6
drops into the t0 scene in place of tomato_sauce.

Frame decision.  G01's two faces were built in the TRELLIS frame (can axis z).
The package's OBJECT frame is defined as LIBERO's tomato_sauce frame (can axis
y, the frame the task's init states and the bottom_site are written in), so
the package can be the scene object without any further transform:
  - hull and visual geoms carry T_bench_from_gen as geom pos/quat;
  - the inertial block is the canonical mesh's inertia, rotated by T and
    rescaled to the benchmark's compiled mass (nominal, per the plan);
  - T_object_splat = T_bench_from_gen, because the splat was fitted in the
    TRELLIS frame -- this is exactly what that manifest field exists for.
The canonical mesh file itself stays in the TRELLIS frame (the provenance
records T), so nothing on disk is silently re-saved in a new frame.

Run in rlinf-train (trimesh + mujoco), with the repo's pipeline on sys.path.
"""
import hashlib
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

AID = "G01"
PKG = Path("/root/asset_packages") / AID
PHYS = Path("/root/w5_phys/generated")
CANON = PHYS / "canonical.obj"
HULLS = sorted((PHYS / "coacd" / "assets" / "canonical-8232415299").glob("part_*.obj"))
VIS_OBJ = Path("/root/w5_appearance/source/G01/G01.obj")
VIS_PNG = Path("/root/w5_appearance/source/G01/G01_texture.png")
DENSE = Path("/root/x2/gs_dense_G01.npz")
TJSON = Path("/root/x2/T_bench_from_gen.json")
PHYSICALIZE = json.loads(Path("/root/w5_phys/physicalize.json").read_text())[1]
IMPORT_G01 = next(a for a in json.loads(Path("/root/w5_appearance/run/import_report.json").read_text())["assets"] if a["asset_id"] == "G01")
BENCH_MASS = 0.02663        # libero_10 t0 compiled tomato_sauce_1_main (density 100 over LIBERO's 24 collision boxes)
BENCH_MASS_SRC = ("nominal: libero_10 t0 compiled body mass of tomato_sauce_1_main, 0.02663 kg "
                  "(LIBERO tomato_sauce.xml density=100 over its 24 collision boxes), read from "
                  "warp_vec_env.libero_model_and_inits on 2026-09-17; inertia_source nominal, "
                  "to be replaced by W5b measurements")
LIBERO_XML = Path("/root/openvla-oft/LIBERO/libero/libero/assets/stable_hope_objects/tomato_sauce/tomato_sauce.xml")


def sha256(p):
    h = hashlib.sha256(); h.update(Path(p).read_bytes()); return h.hexdigest()


def quat_wxyz(R):
    q = np.empty(4); mujoco.mju_mat2Quat(q, np.asarray(R, np.float64).reshape(9)); return q


def main():
    T = np.array(json.loads(TJSON.read_text())["T_bench_from_gen"], np.float64)
    R, t = T[:3, :3], T[:3, 3]
    assert abs(np.linalg.det(R) - 1) < 1e-6
    q = quat_wxyz(R)
    pos_s = "%r %r %r" % tuple(t.tolist()); quat_s = "%r %r %r %r" % tuple(q.tolist())

    mesh = trimesh.load(CANON, process=False, force="mesh")
    assert mesh.is_watertight, "physics canonical must be watertight"
    vol = float(mesh.volume)
    # inertia about the mesh CoM in the TRELLIS frame, rescaled to the nominal mass, then rotated
    I_gen = mesh.moment_inertia * (BENCH_MASS / mesh.mass)
    I_obj = R @ I_gen @ R.T
    com_obj = R @ mesh.center_mass + t
    eig = np.linalg.eigvalsh((I_obj + I_obj.T) / 2)
    full = [I_obj[0, 0], I_obj[1, 1], I_obj[2, 2], I_obj[0, 1], I_obj[0, 2], I_obj[1, 2]]

    if PKG.exists():
        shutil.rmtree(PKG)
    PKG.mkdir(parents=True)
    # ---- package MJCF (object frame = LIBERO tomato_sauce frame) -----------
    hull_assets = "\n".join('    <mesh name="%s_hull%d" file="%s"/>' % (AID, i, h) for i, h in enumerate(HULLS))
    hull_geoms = "\n".join('      <geom name="%s_hull%d" type="mesh" mesh="%s_hull%d" group="3" pos="%s" quat="%s"/>' % (AID, i, AID, i, pos_s, quat_s) for i in range(len(HULLS)))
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
      <!-- object frame = LIBERO tomato_sauce frame: every geom carries
           T_bench_from_gen (see provenance); mass is the benchmark's nominal,
           inertia the watertight canonical mesh's, rotated and rescaled -->
      <inertial pos="{cx} {cy} {cz}" mass="{mass}" fullinertia="{f0} {f1} {f2} {f3} {f4} {f5}"/>
      <geom name="{aid}_visual" type="mesh" mesh="{aid}_visual" group="2" pos="{pos}" quat="{quat}"
            contype="0" conaffinity="0" density="0"/>
{hull_geoms}
    </body>
  </worldbody>
</mujoco>
""".format(aid=AID, canon=CANON, hull_assets=hull_assets, hull_geoms=hull_geoms, pos=pos_s, quat=quat_s,
           cx=com_obj[0], cy=com_obj[1], cz=com_obj[2], mass=BENCH_MASS, f0=full[0], f1=full[1], f2=full[2], f3=full[3], f4=full[4], f5=full[5]))
    model = mujoco.MjModel.from_xml_path(str(mjcf))
    ncollide = int(sum(1 for g in range(model.ngeom) if model.geom_contype[g]))
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, AID)
    print("package MJCF compiles: mass %.5f kg, inertia %s, %d collision geoms" % (model.body_mass[bid], model.body_inertia[bid].round(9).tolist(), ncollide))

    # ---- LIBERO object XML for the scene swap (step 6) ---------------------
    lib = PKG / "libero_object"; lib.mkdir()
    # sites copied verbatim from LIBERO's tomato_sauce.xml
    src = LIBERO_XML.read_text()
    sites = "\n".join(l.strip() for l in src.splitlines() if "<site" in l)
    contact = 'solimp="0.998 0.998 0.001" solref="0.001 1" friction="0.95 0.3 0.1"'
    hull_lib_assets = "\n".join('  <mesh name="%s_hull%d" file="%s"/>' % (AID, i, h) for i, h in enumerate(HULLS))
    hull_lib_geoms = "\n".join('      <geom name="%s_hull%d" %s type="mesh" mesh="%s_hull%d" group="0" pos="%s" quat="%s" rgba="0.8 0.8 0.8 0.3"/>' % (AID, i, contact, AID, i, pos_s, quat_s) for i in range(len(HULLS)))
    lib_xml = lib / "tomato_sauce.xml"
    lib_xml.write_text("""<mujoco model="textured">
  <asset>
  <texture file="{png}" name="tex-{aid}" type="2d" />
  <material name="{aid}_mat" reflectance="0.5" texrepeat="1 1" texture="tex-{aid}" texuniform="false" />
  <mesh file="{obj}" name="{aid}_vis" scale="1 1 1" />
{hull_assets}
  </asset>
  <worldbody>
    <body>
      <body name="object">
      <inertial pos="{cx} {cy} {cz}" mass="{mass}" fullinertia="{f0} {f1} {f2} {f3} {f4} {f5}"/>
      <geom name="{aid}_visual" {contact} density="100" type="mesh" mesh="{aid}_vis" pos="{pos}" quat="{quat}" conaffinity="0" contype="0" group="1" material="{aid}_mat" />
{hull_geoms}
      </body>
      {sites}
    </body>
  </worldbody>
</mujoco>
""".format(aid=AID, png=VIS_PNG, obj=VIS_OBJ, hull_assets=hull_lib_assets, hull_geoms=hull_lib_geoms, pos=pos_s, quat=quat_s, contact=contact,
           cx=com_obj[0], cy=com_obj[1], cz=com_obj[2], mass=BENCH_MASS, f0=full[0], f1=full[1], f2=full[2], f3=full[3], f4=full[4], f5=full[5], sites=sites))
    m2 = mujoco.MjModel.from_xml_path(str(lib_xml))
    b2 = mujoco.mj_name2id(m2, mujoco.mjtObj.mjOBJ_BODY, "object")
    print("LIBERO object XML compiles: mass %.5f kg, inertia %s, %d geoms, %d sites" % (m2.body_mass[b2], m2.body_inertia[b2].round(9).tolist(), m2.ngeom, m2.nsite))
    # geometric check in the object frame: the hull's bottom must match the benchmark's
    hull = trimesh.load(HULLS[0], process=False, force="mesh"); hull.apply_transform(T)
    bench = trimesh.load(LIBERO_XML.parent / "textured.obj", process=False, force="mesh"); bench.apply_scale(0.01)
    print("object-frame bounds mm: hull %s / bench %s" % (np.round(hull.bounds * 1000, 1).tolist(), np.round(bench.bounds * 1000, 1).tolist()))

    # ---- appearance artifact ------------------------------------------------
    dense = dict(np.load(DENSE))
    art = PKG / ("%s_gs_dense300.npz" % AID)
    art_sha = write_gsplat_npz_v2(art, color_encoding=COLOR_DIRECT_RGB,
                                  means_splat_m=dense["means"].astype(np.float32), quats_wxyz=dense["quats"].astype(np.float32),
                                  scales_m=dense["scales"].astype(np.float32), opacities=dense["opac"].astype(np.float32),
                                  sh_coefficients=dense["rgb"].astype(np.float32)[:, None, :])
    fit_rep = json.loads(Path(str(DENSE) + ".report.json").read_text())
    qa = PKG / ("%s_qa.json" % AID)
    qa.write_text(json.dumps({
        "geometry_gate": {"status": "NOT_SCORED", "note": "geometry gate v4 was calibrated on A01/A04/A07 only (audit F06); not scored for G01"},
        "appearance_fit": fit_rep,
        "mjcf": {"compiles": True, "body_mass_total_kg": float(model.body_mass.sum()), "collision_geom_count": ncollide, "declared_mass_kg": BENCH_MASS},
        "canonical_is_watertight": True, "canonical_volume_m3": vol,
        "physicalize": {k: PHYSICALIZE[k] for k in ("extents_mm", "repaired", "coacd")},
        "frame": {"object_frame": "LIBERO tomato_sauce (can axis y)", "T_bench_from_gen": T.tolist(),
                  "registration": json.loads(TJSON.read_text())},
    }, indent=2))
    manifest = build_package(
        asset_id=AID, canonical_mesh=CANON, mjcf=mjcf, collision_hulls=HULLS,
        properties={"mass_kg": BENCH_MASS, "source": BENCH_MASS_SRC, "inertia_source": "nominal",
                    "inertia_diag_kg_m2": [float(v) for v in eig], "inertia_full_object_frame": [float(v) for v in full],
                    "canonical_volume_m3": vol, "canonical_mass_at_density_100": float(PHYSICALIZE["inertial"]["mass_kg"])},
        appearance_artifact=art, color_encoding=COLOR_DIRECT_RGB, T_object_splat=T.tolist(), qa_report=qa, root=PKG,
        extra={"canonical_geometry_hash": IMPORT_G01.get("canonical_geometry_hash"), "physics_snapshot_sha256": IMPORT_G01.get("physics_snapshot_sha256"),
               "coacd_directory": "canonical-8232415299", "appearance_release_status": "candidate",
               "appearance_release_reason": "300-view fit @8333 on G01's own renders (%.3f dB); geometry gate not scored" % fit_rep["psnr_mean"],
               "appearance_artifact_sha256": art_sha, "object_frame": "LIBERO tomato_sauce frame; canonical mesh file stays in the TRELLIS frame, T_bench_from_gen in qa",
               "libero_object_xml": str(lib_xml), "generation": "TRELLIS.2-4B seed 43 pipeline_type 512 from a MuJoCo render of LIBERO tomato_sauce (W5 step 1)",
               "physics_face": "voxel repair 1/256 + largest component + CoACD threshold 0.02 real_metric no_merge (W5 step 2)"})
    write_package(PKG / "package.json", manifest)
    back = load_package(PKG / "package.json", expected_asset_id=AID)
    print("package written and re-loaded:", back["asset_id"], "hulls", back["physics"]["hull_count"], "artifact", art.name, art_sha[:12])


if __name__ == "__main__":
    main()
