"""W1: assemble a loadable physics + appearance package for each pilot asset.

One manifest per asset, naming the exact canonical mesh, the exact CoACD hulls,
a generated MJCF that references them, and the exact GS artifact -- every file
bound by sha256 so a missing part, a swapped asset or a rescaled mesh is
rejected at load.

Two decisions worth stating, because both could reasonably go the other way:

MASS is written explicitly from the benchmark's own MJCF (`total_mass_kg`,
recorded by stage1a_asset_import) rather than inferred from hull density, which
preserves the physics identity Pipeline A exists to keep.  The obvious reason to
prefer it -- "convex parts overlap and double-count shared volume" -- turns out
NOT to apply here: sampling says the parts do not overlap at all.  The real
reason is that all three canonical meshes are non-watertight, so no density can
be derived from their volume in the first place.  Both facts are measured and
recorded rather than assumed.

The APPEARANCE release is the 300-view fit, marked `candidate`.  It passes the
repaired geometry gate where the shipped 72-view artifact fails all three
assets -- but those thresholds are still calibration-internal (audit F06), so
the package records the gate verdict and the caveat instead of claiming
acceptance the evidence does not support.
"""
import json
import sys
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline")
sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline/assets")
sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline/appearance")
import _modpath  # noqa: F401
_modpath.setup()

import mujoco  # noqa: E402
from asset_package import (  # noqa: E402
    build_package, hull_overlap_fraction, inertial_consistency, load_package,
    write_package)
from appearance_gsplat_artifact import (  # noqa: E402
    COLOR_DIRECT_RGB, file_sha256, write_gsplat_npz_v2)

RUN = Path("/root/stage1a_run")
COACD = Path("/root/coacd_stage1/assets")
OUT = Path("/root/asset_packages")
HULL_DIR = {"A01": "canonical-43248c4c33", "A04": "canonical-40bf35bd2b",
            "A07": "canonical-5a6ff19153"}
IMPORT = {a["asset_id"]: a for a in
          json.loads((RUN / "import_report.json").read_text())["assets"]}
RESCORE = json.loads(Path("/root/geom_gate/rescore.json").read_text())
GATES = json.loads(Path("/root/geom_gate/gates_geometry.json").read_text())

MJCF_TEMPLATE = """<mujoco model="{asset}_package">
  <compiler angle="radian" meshdir="{meshdir}"/>
  <asset>
    <mesh name="{asset}_visual" file="{visual}"/>
{hull_assets}
  </asset>
  <worldbody>
    <body name="{asset}" pos="0 0 0">
      <freejoint name="{asset}_free"/>
      <!-- mass and inertia are the benchmark's, written explicitly: the
           canonical mesh is not watertight, so no density can be derived from
           its volume to infer them from -->
      <inertial pos="{cx} {cy} {cz}" mass="{mass}" diaginertia="{ixx} {iyy} {izz}"/>
      <geom name="{asset}_visual" type="mesh" mesh="{asset}_visual" group="2"
            contype="0" conaffinity="0" density="0"/>
{hull_geoms}
    </body>
  </worldbody>
</mujoco>
"""


def build(asset: str) -> dict:
    info = IMPORT[asset]
    canonical = RUN / "canonical_asset" / asset / "canonical.obj"
    hulls = sorted((COACD / HULL_DIR[asset]).glob("part_*.obj"))
    if not hulls:
        raise SystemExit("%s: no CoACD hull parts found" % asset)
    mass = float(info["total_mass_kg"])

    mesh = trimesh.load(canonical, process=False, force="mesh")
    volume = float(abs(mesh.volume))
    # inertia of the canonical geometry, rescaled to the benchmark's mass
    inertia = mesh.moment_inertia * (mass / max(mesh.mass, 1e-12))
    eig = np.linalg.eigvalsh((inertia + inertia.T) / 2.0)
    com = mesh.center_mass

    pkg_dir = OUT / asset
    pkg_dir.mkdir(parents=True, exist_ok=True)
    mjcf_path = pkg_dir / ("%s.xml" % asset)
    mjcf_path.write_text(MJCF_TEMPLATE.format(
        asset=asset, meshdir="", visual=str(canonical),
        hull_assets="\n".join('    <mesh name="%s_hull%d" file="%s"/>'
                              % (asset, i, h) for i, h in enumerate(hulls)),
        hull_geoms="\n".join(
            '      <geom name="%s_hull%d" type="mesh" mesh="%s_hull%d" group="3"/>'
            % (asset, i, asset, i) for i in range(len(hulls))),
        mass=mass, cx=com[0], cy=com[1], cz=com[2],
        ixx=max(eig[0], 1e-12), iyy=max(eig[1], 1e-12), izz=max(eig[2], 1e-12),
    ), encoding="utf-8")

    # the MJCF must actually compile, and carry the mass we asked for
    model = mujoco.MjModel.from_xml_path(str(mjcf_path))
    inferred_total = float(model.body_mass.sum())
    ncollide = int(sum(1 for g in range(model.ngeom) if model.geom_contype[g]))

    # Diagnostics, measured rather than inferred.  An earlier version computed
    # hull_volume / mesh_volume and reported 4.6x as "overlapping parts
    # double-count shared volume".  Both halves were wrong: the parts do not
    # overlap at all, and the canonical meshes are not watertight, so the
    # denominator was a divergence integral over an open surface.
    part_meshes = [trimesh.load(h, process=False, force="mesh") for h in hulls]
    overlap = hull_overlap_fraction(part_meshes)
    mass_check = inertial_consistency(
        mass, volume, mass / volume if volume > 0 else 0.0,
        reference_is_watertight=bool(mesh.is_watertight))
    hull_union = overlap.get("union_volume_m3", float("nan"))

    # appearance: the 300-view fit, written as a v2 artifact that declares its
    # colour encoding rather than leaving a consumer to guess
    dense = dict(np.load("/root/geom_gate/gs_dense_%s.npz" % asset))
    art_path = pkg_dir / ("%s_gs_dense300.npz" % asset)
    if art_path.exists():
        art_path.unlink()
    art_sha = write_gsplat_npz_v2(
        art_path, color_encoding=COLOR_DIRECT_RGB,
        means_splat_m=dense["means"].astype(np.float32),
        quats_wxyz=dense["quats"].astype(np.float32),
        scales_m=dense["scales"].astype(np.float32),
        opacities=dense["opac"].astype(np.float32),
        sh_coefficients=dense["rgb"].astype(np.float32)[:, None, :])

    qa_path = pkg_dir / ("%s_qa.json" % asset)
    qa = {
        "geometry_gate": {
            "thresholds": GATES["thresholds_per_asset"][asset],
            "dense300": RESCORE[asset]["dense300"],
            "frozen72_for_reference": RESCORE[asset]["frozen72"],
            "caveat": ("thresholds are still calibration-internal (audit F06); "
                       "an independent acceptance view set is W2's job"),
        },
        "mjcf": {"compiles": True, "body_mass_total_kg": inferred_total,
                 "collision_geom_count": ncollide,
                 "declared_mass_kg": mass},
        "hull_overlap_measured": overlap,
        "mass_vs_reference_volume": mass_check,
        "canonical_is_watertight": bool(mesh.is_watertight),
        "canonical_volume_note": (
            "trimesh volume of a non-watertight mesh is not a volume; "
            "recorded for traceability only"),
        "hull_union_volume_m3": hull_union,
    }
    qa_path.write_text(json.dumps(qa, indent=2), encoding="utf-8")

    manifest = build_package(
        asset_id=asset,
        canonical_mesh=canonical,
        mjcf=mjcf_path,
        collision_hulls=hulls,
        properties={
            "mass_kg": mass,
            "source": ("benchmark MJCF total mass, recorded by "
                       "stage1a_asset_import as total_mass_kg (mjcf_used=%s)"
                       % info.get("mjcf_used", "unknown")),
            "inertia_diag_kg_m2": [float(v) for v in eig],
            "inertia_source": ("canonical mesh moment of inertia rescaled to the "
                               "benchmark mass; NOT inferred from the hulls"),
            "canonical_volume_m3": volume,
        },
        appearance_artifact=art_path,
        color_encoding=COLOR_DIRECT_RGB,
        # the GS was fitted to renders of the canonical mesh in its own body
        # frame, so object and splat frames coincide.  Stated, not assumed.
        T_object_splat=np.eye(4).tolist(),
        qa_report=qa_path,
        root=pkg_dir,
        extra={
            "canonical_geometry_hash": info.get("canonical_geometry_hash"),
            "physics_snapshot_sha256": info.get("physics_snapshot_sha256"),
            "coacd_directory": HULL_DIR[asset],
            "appearance_release_status": "candidate",
            "appearance_release_reason": (
                "300-view fit; passes the repaired geometry gate where the "
                "shipped 72-view artifact fails, but W2 independent-view "
                "acceptance has not run"),
            "appearance_artifact_sha256": art_sha,
        },
    )
    path = pkg_dir / "package.json"
    write_package(path, manifest)
    back = load_package(path, expected_asset_id=asset)
    return {"asset": asset, "package": str(path), "hulls": len(hulls),
            "mass_kg": mass, "mjcf_mass_kg": inferred_total,
            "collision_geoms": ncollide, "overlap": overlap,
            "watertight": bool(mesh.is_watertight), "hull_union_m3": hull_union,
            "gate": RESCORE[asset]["dense300"]["verdict"],
            "verified": back["asset_id"] == asset}


rows = [build(a) for a in ("A01", "A04", "A07")]
print("%-6s %6s %10s %12s %9s %11s %12s %6s" % (
    "asset", "hulls", "mass kg", "mjcf mass", "col geoms", "watertight",
    "overlap frac", "gate"))
for r in rows:
    print("%-6s %6d %10.5f %12.5f %9d %11s %12.4f %6s" % (
        r["asset"], r["hulls"], r["mass_kg"], r["mjcf_mass_kg"],
        r["collision_geoms"], r["watertight"],
        r["overlap"]["overlap_fraction"], r["gate"]))
print("")
print("mass is written explicitly from the benchmark MJCF.  The parts were")
print("MEASURED for overlap by point sampling, not inferred from summed")
print("volumes -- none of them overlap, so an earlier reading of 4.6x")
print("double-counting was an artefact of dividing by a non-watertight")
print("mesh volume, which is a divergence integral rather than a volume.")
print("\nall packages re-loaded and verified: %s" % all(r["verified"] for r in rows))
Path("/root/asset_packages/summary.json").write_text(json.dumps(rows, indent=2))
print("wrote /root/asset_packages/summary.json")
