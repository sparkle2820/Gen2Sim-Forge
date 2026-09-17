#!/usr/bin/env python3
"""Stage1 A: source-asset import into metric body-local canonical form.

Reads the frozen Stage-1 planning inventory, compiles each pilot asset's MJCF
on CPU MuJoCo, and writes one ``canonical_asset/<AID>/`` directory:

- ``canonical.obj`` + ``canonical.mtl``: the MJCF-referenced visual mesh,
  reconstructed into the base body's local metric frame (meters) with UVs and
  the original texture file copied alongside.
- ``physics_snapshot.json``: the compiled model's invariant physics fields
  (bodies, geoms, joints, sites, materials), hash-frozen.
- ``provenance.json``: the XML->compiled transform chain, the reconstruction
  formula, and the OBJ-vs-MSH identity bridge via ``geometry_hash``.

The source tree is never written to.  Nothing here runs a generator, a GPU, or
an admission path: outputs are research candidates, not registered assets.

Reconstruction semantics (validated by the bake-back control in
``stage1a_controls.py``, not assumed): MuJoCo 3.9 stores mesh vertices
re-centred and aligned to principal axes in ``mesh_vert`` and places the geom
frame at that processed-mesh frame, so ``geom_pos``/``geom_quat`` equal
``mesh_pos``/``mesh_quat`` for mesh geoms without explicit XML pose.  A world
vertex is therefore ``body_xmat @ (R(geom_quat) @ v_compiled + geom_pos) +
body_pos`` at ``qpos0``; we express it back into the base body frame.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

# Walk up to `pipeline/` by name, not by a fixed dirname() count: the
# 2026-09-04 split moved modules a level deeper and broke every hardcoded-depth
# bootstrap silently.  Pinned by `meta/test_modpath_bootstrap.py`.
_p = os.path.abspath(__file__)
while os.path.basename(_p) != "pipeline" and _p != "/":
    _p = os.path.dirname(_p)
sys.path.insert(0, _p)
from _modpath import setup as _modpath_setup  # noqa: E402
_modpath_setup()

import mujoco  # noqa: E402

from asset_registry import geometry_hash  # noqa: E402


SCHEMA = "stage1a_asset_import_v1"

# Every id this module knows how to import.  A06 stays here so the frozen
# Stage1 A run remains reproducible; it is no longer in ACTIVE_IDS because it
# ships no source texture (Stage1 A had to synthesise a checker as tool truth)
# and is the only pilot with zero coverage in the repo's CoACD results
# (0 files under results/coacd_* mention basic_popup_toaster, against 411 for
# porcelain_mug and 24 for cream_cheese).  A07 akita_black_bowl replaces it:
# real scanned texture, complete CoACD coverage (20 hulls, 5.59 mm Hausdorff),
# and a concave shape neither the A01 box nor the A04 mug covers.
# G01 is the first GENERATED asset (TRELLIS.2 of LIBERO's tomato_sauce, seed 43).
# It is kept out of ACTIVE_IDS: the frozen Stage1 A run and the gates hashed from
# it must stay reproducible, and a generated asset is not a pilot -- it is the
# thing the pilots exist to be compared against.
KNOWN_IDS = ("A01", "A04", "A06", "A07", "G01", "A08")
ACTIVE_IDS = ("A01", "A04", "A07")
PILOT_IDS = ACTIVE_IDS  # kept as the historical name used by callers

#: Keys an inventory entry's ``semantic_constraints`` must carry for an asset
#: this module does not know by heart.  W6 turned a six-asset module into one
#: that can import a whole family: the pilots keep their frozen constraints in
#: ``SEMANTIC_CONSTRAINTS`` below, and anything else declares its own in the
#: inventory it arrives with.  A batch cannot run without stating, per asset,
#: what the import must preserve -- that is the one thing no generator can
#: infer and a reviewer has to be able to see.
REQUIRED_CONSTRAINT_KEYS = ("identity", "task_relevance", "must_preserve", "source")

# Kitchen.xml facts for the toaster wrapper, verified against
# /home/sparkle1128/sim/mujoco_warp/benchmarks/kitchen/kitchen.xml on 2026-09-05
# (body line ~3312, mesh line ~121, materials lines ~71-72).
TOASTER = {
    "id": "A06",
    "candidate_id": "basic_popup_toaster",
    "body_name": "toaster_right_group_main",
    "visual_geom": "toaster_right_group_g0",
    "collision_geom": "toaster_right_group_g1",
    "site": "toaster_right_group_default_site",
    "mesh_name": "toaster_right_group_model_0_vis",
    "mesh_file": "toasters/toaster_model_0.obj",
    "mesh_scale": "0.3 0.3 0.3",
    "kitchen_pos": "6.04472 -1.93433 1.01787",
    "kitchen_quat": "0.707106 0 0 -0.707108",
    "material_name": "toaster_right_group_main",
    "material_rgba": "0.68 0.68 0.68 1.0",
    "material_shininess": "0.25",
    "license_path": "/home/sparkle1128/sim/mujoco_warp/benchmarks/kitchen/assets/toasters/LICENSE.md",
}

SEMANTIC_CONSTRAINTS = {
    "A01": {
        "identity": "cream cheese packaging box; printed label is part of the object identity",
        "task_relevance": "label/text identity is referenced by LIBERO task language",
        "must_preserve": ["box silhouette", "label layout", "packaging colour scheme"],
        "source": "plan execution-plan.md section 2 / L05",
    },
    "A04": {
        "identity": "white porcelain mug",
        "task_relevance": "'white mug' is a distinct BDDL goal object from "
        "'yellow and white mug' in LIVING_ROOM_SCENE5",
        "must_preserve": ["white body colour identity", "open handle hole", "open cavity"],
        "source": "plan execution-plan.md section 2 / L05",
    },
    "A06": {
        "identity": "basic pop-up toaster (RoboCasa-derived, UV-free)",
        "task_relevance": "slot openings are contact-relevant; no source texture exists",
        "must_preserve": ["slot openings", "procedural truth clearly marked synthetic"],
        "source": "plan execution-plan.md sections 3 and 5 / L06, L08",
    },
    "G01": {
        "identity": "generated tomato-sauce can (TRELLIS.2-4B, seed 43, from a "
        "MuJoCo render of LIBERO's own tomato_sauce)",
        "task_relevance": "the object LIVING_ROOM_SCENE2's task language names; "
        "this is the generated stand-in whose fidelity the line is measuring",
        "must_preserve": ["cylindrical silhouette", "label layout and colours",
                          "lid rim profile"],
        "source": "W5 2026-09-16; appearance face uses the ORIGINAL textured mesh, "
        "physics face the voxel-repaired one, differing by ~0.3 mm",
    },
    "A08": {
        "identity": "tomato-sauce can (LIBERO stable_hope_objects, the benchmark "
        "G01 was generated from)",
        "task_relevance": "the grasp target LIVING_ROOM_SCENE2's task names "
        "(libero_10 t0); the original whose rendering face the "
        "gsplat-original arm of W5 step 7 uses",
        "must_preserve": ["cylindrical silhouette", "label layout and colours",
                          "lid rim profile"],
        "source": "W5 step 4, 2026-09-17; same S3 chain as G01 so the two "
        "appearance faces are comparable",
    },
    "A07": {
        "identity": "black ceramic bowl (LIBERO stable_scanned_objects)",
        "task_relevance": "'black bowl' is a BDDL goal object across several "
        "libero_spatial and libero_object tasks; its colour is the discriminator "
        "against the red/white bowls in the same scenes",
        "must_preserve": ["black body colour identity", "open cavity", "rim profile"],
        "source": "A06 replacement, 2026-09-10; see KNOWN_IDS/ACTIVE_IDS above",
    },
}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(payload) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


# --------------------------------------------------------------------------
# Toaster wrapper
# --------------------------------------------------------------------------

def build_toaster_wrapper(out_dir: Path) -> Path:
    """Extract the toaster body from kitchen.xml into a standalone MJCF.

    The wrapper reproduces the toaster's geoms, site, material and mesh scale
    verbatim, places the base body at the origin, and records the original
    kitchen-world placement in provenance comments.  The mesh stays at its
    original path (referenced, not copied); the file is deterministic.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    wrapper = out_dir / "basic_popup_toaster_wrapper.xml"
    kitchen = Path("/home/sparkle1128/sim/mujoco_warp/benchmarks/kitchen/kitchen.xml")
    mesh_abs = kitchen.parent / "assets" / TOASTER["mesh_file"]
    if not mesh_abs.is_file():
        raise FileNotFoundError(f"toaster mesh missing: {mesh_abs}")
    t = TOASTER
    wrapper.write_text(
        f"""<mujoco model="basic_popup_toaster_stage1a_wrapper">
  <!-- Extracted from {kitchen} for Stage1 A06; body '{t['body_name']}' was at
       pos="{t['kitchen_pos']}" quat="{t['kitchen_quat']}" in kitchen world.
       Placed at origin here; the original placement lives in provenance.json.
       Single-object wrapper, NOT the RoboCasa kitchen benchmark. -->
  <compiler meshdir="/home/sparkle1128/sim/mujoco_warp/benchmarks/kitchen/assets"/>
  <asset>
    <mesh name="{t['mesh_name']}" file="{t['mesh_file']}" scale="{t['mesh_scale']}"/>
    <material name="{t['material_name']}" rgba="{t['material_rgba']}" shininess="{t['material_shininess']}"/>
  </asset>
  <worldbody>
    <body name="object" pos="0 0 0" quat="1 0 0 0">
      <geom name="{t['visual_geom']}" type="mesh" contype="0" conaffinity="0" group="1"
            friction="0.95 0.3 0.1" solref="0.001" solimp="0.998 0.998" density="100"
            material="{t['material_name']}" mesh="{t['mesh_name']}"/>
      <geom name="{t['collision_geom']}" size="0.0780197 0.15 0.0978722" type="box" rgba="0.5 0 0 0.5"/>
      <site name="{t['site']}" pos="0 0 0" size="0.0006" rgba="1 0 0 0"/>
    </body>
  </worldbody>
</mujoco>
""",
        encoding="utf-8",
    )
    # Compile immediately: the inventory lists A06 cpu_xml_compile NOT_RUN;
    # this is where it first becomes a compiled, checked asset.
    mujoco.MjModel.from_xml_path(str(wrapper))
    return wrapper


# --------------------------------------------------------------------------
# XML parsing (audit trail, independent of the compiler)
# --------------------------------------------------------------------------

def _floats(text: str | None, default=None):
    if text is None:
        return default
    return [float(v) for v in text.replace(",", " ").split()]


def parse_asset_xml(mjcf_path: Path) -> dict:
    """Parse the XML side of the transform chain (what the compiler was given)."""
    root = ET.parse(mjcf_path).getroot()
    compiler = root.find("compiler")
    out = {
        "model_name": root.get("model", mjcf_path.stem),
        "compiler_meshdir": compiler.get("meshdir") if compiler is not None else None,
        "compiler_angle": (compiler.get("angle", "degree") if compiler is not None else "degree"),
        "meshes": [],
        "textures": [],
        "materials": [],
        "bodies": [],
    }
    asset_el = root.find("asset")
    if asset_el is not None:
        for tex in asset_el.findall("texture"):
            out["textures"].append({k: tex.get(k) for k in ("name", "file", "type") if tex.get(k)})
        for mesh in asset_el.findall("mesh"):
            out["meshes"].append(
                {"name": mesh.get("name"), "file": mesh.get("file"), "scale": mesh.get("scale")}
            )
        for mat in asset_el.findall("material"):
            out["materials"].append(
                {k: mat.get(k) for k in ("name", "texture", "rgba", "reflectance", "shininess", "texrepeat", "texuniform") if mat.get(k)}
            )
    for body in root.iter("body"):
        out["bodies"].append(
            {
                "name": body.get("name", "(anonymous)"),
                "pos": body.get("pos", "0 0 0"),
                "quat": body.get("quat", "1 0 0 0"),
                "geoms": [
                    {
                        "name": g.get("name"),
                        "type": g.get("type", "sphere"),
                        "mesh": g.get("mesh"),
                        "material": g.get("material"),
                        "pos": g.get("pos", "0 0 0"),
                        "quat": g.get("quat", "1 0 0 0"),
                        "size": g.get("size"),
                        "group": g.get("group", "0"),
                        "contype": g.get("contype", "1"),
                        "conaffinity": g.get("conaffinity", "1"),
                        "rgba": g.get("rgba"),
                        "density": g.get("density"),
                        "mass": g.get("mass"),
                    }
                    for g in body.findall("geom")
                ],
                "sites": [
                    {k: s.get(k) for k in ("name", "pos", "size", "rgba") if s.get(k)}
                    for s in body.findall("site")
                ],
                "joints": [
                    {k: j.get(k) for k in ("name", "type", "axis", "range") if j.get(k)}
                    for j in body.findall("joint")
                ],
            }
        )
    return out


# --------------------------------------------------------------------------
# Compiled-model physics snapshot
# --------------------------------------------------------------------------

def _quat_to_mat(quat) -> np.ndarray:
    mat = np.zeros(9, dtype=np.float64)
    mujoco.mju_quat2Mat(mat, np.asarray(quat, dtype=np.float64))
    return mat.reshape(3, 3)


def physics_snapshot(model: mujoco.MjModel) -> dict:
    """Invariant compiled-model fields, frozen as JSON with a content hash."""
    bodies = []
    for i in range(model.nbody):
        bodies.append(
            {
                "id": i,
                "name": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i),
                "pos": [round(float(v), 12) for v in model.body_pos[i]],
                "quat": [round(float(v), 12) for v in model.body_quat[i]],
                "mass_kg": round(float(model.body_mass[i]), 12),
                "inertia": [round(float(v), 12) for v in model.body_inertia[i]],
                "ipos": [round(float(v), 12) for v in model.body_ipos[i]],
            }
        )
    geoms = []
    for i in range(model.ngeom):
        gtype = int(model.geom_type[i])
        geoms.append(
            {
                "id": i,
                "name": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i),
                "type": int(gtype),
                "type_name": mujoco.mjtGeom(gtype).name,
                "pos": [round(float(v), 12) for v in model.geom_pos[i]],
                "quat": [round(float(v), 12) for v in model.geom_quat[i]],
                "size": [round(float(v), 12) for v in model.geom_size[i]],
                "contype": int(model.geom_contype[i]),
                "conaffinity": int(model.geom_conaffinity[i]),
                "group": int(model.geom_group[i]),
                "friction": [round(float(v), 12) for v in model.geom_friction[i]],
                "solref": [round(float(v), 12) for v in model.geom_solref[i]],
                "solimp": [round(float(v), 12) for v in model.geom_solimp[i]],
                "bodyid": int(model.geom_bodyid[i]),
                "matid": int(model.geom_matid[i]),
            }
        )
    joints = []
    for i in range(model.njnt):
        joints.append(
            {
                "id": i,
                "name": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i),
                "type": int(model.jnt_type[i]),
                "axis": [round(float(v), 12) for v in model.jnt_axis[i]],
                "range": [round(float(v), 12) for v in model.jnt_range[i]],
            }
        )
    sites = []
    for i in range(model.nsite):
        sites.append(
            {
                "id": i,
                "name": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, i),
                "pos": [round(float(v), 12) for v in model.site_pos[i]],
                "quat": [round(float(v), 12) for v in model.site_quat[i]],
                "size": [round(float(v), 12) for v in model.site_size[i]],
            }
        )
    materials = []
    for i in range(model.nmat):
        materials.append(
            {
                "id": i,
                "name": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MATERIAL, i),
                "rgba": [round(float(v), 12) for v in model.mat_rgba[i]],
                "shininess": round(float(model.mat_shininess[i]), 12),
                "texid": np.atleast_1d(model.mat_texid[i]).astype(int).tolist(),
            }
        )
    meshes = []
    for i in range(model.nmesh):
        meshes.append(
            {
                "id": i,
                "name": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, i),
                "pos": [round(float(v), 12) for v in model.mesh_pos[i]],
                "quat": [round(float(v), 12) for v in model.mesh_quat[i]],
                "scale": [round(float(v), 12) for v in model.mesh_scale[i]],
                "vert_count": int(model.mesh_vertnum[i]),
                "face_count": int(model.mesh_facenum[i]),
                "texcoord_count": int(model.mesh_texcoordnum[i]),
            }
        )
    snapshot = {
        "compiler": {"mujoco_version": mujoco.__version__},
        "counts": {
            "nbody": model.nbody,
            "ngeom": model.ngeom,
            "njnt": model.njnt,
            "nsite": model.nsite,
            "nmesh": model.nmesh,
            "nmat": model.nmat,
            "ntex": model.ntex,
        },
        "total_mass_kg": round(float(model.body_mass.sum()), 12),
        "bodies": bodies,
        "geoms": geoms,
        "joints": joints,
        "sites": sites,
        "materials": materials,
        "meshes": meshes,
    }
    snapshot["content_sha256"] = sha256_json(snapshot)
    return snapshot


# --------------------------------------------------------------------------
# Canonical mesh reconstruction
# --------------------------------------------------------------------------

def canonical_mesh_body_local(model: mujoco.MjModel) -> dict:
    """Reconstruct the visual mesh in the base body's local metric frame.

    Returns vertices (N,3), faces (M,3 int), texcoords (N,2) or None, plus the
    recorded transform chain.  Base body = first non-world body.
    """
    vis = [
        g
        for g in range(model.ngeom)
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
    ]
    if len(vis) != 1:
        raise ValueError(f"expected exactly 1 visual mesh geom, found {len(vis)}")
    gid = vis[0]
    mid = model.geom_dataid[gid]
    vadr = model.mesh_vertadr[mid]
    vnum = model.mesh_vertnum[mid]
    fadr = model.mesh_faceadr[mid]
    fnum = model.mesh_facenum[mid]
    tadr = model.mesh_texcoordadr[mid]
    vertices = np.array(model.mesh_vert[vadr : vadr + vnum], dtype=np.float64)
    faces = np.array(model.mesh_face[fadr : fadr + fnum], dtype=np.int64)
    texcoords = (
        np.array(model.mesh_texcoord[tadr : tadr + vnum], dtype=np.float64)
        if tadr >= 0 and model.mesh_texcoordnum[mid] == vnum
        else None
    )

    geom_pos = np.array(model.geom_pos[gid], dtype=np.float64)
    geom_R = _quat_to_mat(model.geom_quat[gid])
    body_id = int(model.geom_bodyid[gid])
    body_pos = np.array(model.body_pos[body_id], dtype=np.float64)
    body_R = _quat_to_mat(model.body_quat[body_id])

    # world at qpos0 = body_R @ (geom_R @ v + geom_pos) + body_pos;
    # base-body-local = body_R^T @ (world - body_pos) = geom_R @ v + geom_pos.
    body_local = vertices @ geom_R.T + geom_pos

    provenance = {
        "reconstruction_formula": (
            "v_body_local = R(geom_quat) @ mesh_vert[compiled] + geom_pos; "
            "base body at qpos0 with body_quat/body_pos removed by the same frames "
            "(body frame equals world for these wrappers)"
        ),
        "mesh_name": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, mid),
        "mesh_id": int(mid),
        "compiled_mesh_pos": [float(v) for v in model.mesh_pos[mid]],
        "compiled_mesh_quat": [float(v) for v in model.mesh_quat[mid]],
        "compiled_mesh_scale": [float(v) for v in model.mesh_scale[mid]],
        "geom_id": int(gid),
        "geom_name": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid),
        "compiled_geom_pos": [float(v) for v in model.geom_pos[gid]],
        "compiled_geom_quat": [float(v) for v in model.geom_quat[gid]],
        "geom_frame_equals_mesh_frame": bool(
            np.allclose(model.geom_pos[gid], model.mesh_pos[mid], atol=1e-12)
            and np.allclose(model.geom_quat[mid], model.geom_quat[gid], atol=1e-12)
        ),
        "base_body_id": body_id,
        "base_body_name": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id),
        "base_body_pos": [float(v) for v in body_pos],
        "base_body_quat": [float(v) for v in model.body_quat[body_id]],
        "vertex_count": int(vnum),
        "face_count": int(fnum),
        "has_texcoords": texcoords is not None,
        "bbox_min_m": [float(v) for v in body_local.min(axis=0)],
        "bbox_max_m": [float(v) for v in body_local.max(axis=0)],
        "bbox_diag_m": float(np.linalg.norm(body_local.max(axis=0) - body_local.min(axis=0))),
    }
    return {
        "vertices": body_local,
        "faces": faces,
        "texcoords": texcoords,
        "provenance": provenance,
    }


def write_obj(
    path: Path,
    vertices: np.ndarray,
    faces: np.ndarray,
    texcoords: np.ndarray | None,
    mtl_name: str,
    mtl_file: str | None,
) -> None:
    """Deterministic OBJ writer keeping MuJoCo's compiled vertex order.

    MuJoCo's internal texcoord origin is top-left; the OBJ vt convention is
    bottom-left and MuJoCo's OBJ decoder flips v on load.  We therefore emit
    ``vt = (u, 1 - v)`` -- measured empirically on A01: identity v round-trips
    at MAE 2.45/255, flipped v at 0.005/255 (probe recorded in the run log).
    """
    lines = [f"# stage1a canonical mesh; generated {SCHEMA}", f"mtllib {mtl_file}" if mtl_file else ""]
    lines += [f"v {x:.9f} {y:.9f} {z:.9f}" for x, y, z in vertices]
    if texcoords is not None:
        lines += [f"vt {u:.9f} {1.0 - v:.9f}" for u, v in texcoords]
    if texcoords is not None:
        lines += [f"f {a+1}/{a+1} {b+1}/{b+1} {c+1}/{c+1}" for a, b, c in faces]
    else:
        lines += [f"f {a+1} {b+1} {c+1}" for a, b, c in faces]
    lines.append(f"usemtl {mtl_name}")
    path.write_text("\n".join(x for x in lines if x) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------
# Per-asset driver
# --------------------------------------------------------------------------

def diagnose_identity_bridge(
    source_obj_path: str, canonical_vertices: np.ndarray, xml_mesh_scale
) -> dict:
    """Classify a canonical-vs-OBJ geometry_hash mismatch instead of hiding it.

    geometry_hash is pose/uniform-scale invariant but NOT tessellation
    invariant, so a mismatch can mean anything from a resampled copy of the
    same shape to genuinely different geometry.  This measures which:
    extents agreement (axis ratios, after the XML mesh scale) plus sampled
    point-to-point surface distance after centre+own-diagonal normalisation.
    """
    import trimesh
    from scipy.spatial import cKDTree

    mesh = trimesh.load(source_obj_path, force="mesh", process=False)
    obj_v = np.asarray(mesh.vertices, dtype=np.float64) * np.asarray(xml_mesh_scale, dtype=np.float64)
    obj_ext = obj_v.max(axis=0) - obj_v.min(axis=0)
    can_ext = canonical_vertices.max(axis=0) - canonical_vertices.min(axis=0)
    # axis order may differ between conventions: compare sorted extents
    ext_ratio = float(np.abs(np.sort(obj_ext) - np.sort(can_ext)).max() / np.sort(can_ext).max())

    def _norm(points: np.ndarray) -> np.ndarray:
        centred = points - points.mean(axis=0)
        diag = float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))
        return centred / diag

    obj_s = _norm(obj_v)
    can_s = _norm(canonical_vertices)
    d_oc = cKDTree(can_s).query(obj_s, k=1)[0]
    d_co = cKDTree(obj_s).query(can_s, k=1)[0]
    p95 = float(max(np.percentile(d_oc, 95), np.percentile(d_co, 95)))
    if ext_ratio < 0.01 and p95 < 0.005:
        verdict = "SAME_SHAPE_RETESSELLATED"
    elif ext_ratio < 0.01:
        verdict = "SAME_EXTENTS_LOCAL_SURFACE_DEVIATION"
    else:
        verdict = "DIFFERENT_GEOMETRY"
    return {
        "verdict": verdict,
        "extents_max_relative_diff": ext_ratio,
        "sampled_p2p_p95_normalized": p95,
        "sampled_p2p_mean_normalized": float(0.5 * (d_oc.mean() + d_co.mean())),
        "note": (
            "OBJ vertices scaled by the XML mesh scale before comparison; "
            "distances normalized by each cloud's own bbox diagonal"
        ),
    }


def _mass_fields(mjcf_path: Path) -> dict:
    """Mass, centre of mass and inertia as a task scene would simulate them.

    ``physics_snapshot``'s ``total_mass_kg`` is the STANDALONE compile, which
    counts the visual mesh's own density -- LIBERO writes ``density="100"`` on
    it -- while a task scene does not, because robosuite gives visual copies no
    mass.  The three W1 packages recorded the standalone number and came out
    2.00x (A01), 7.33x (A04) and 8.21x (A07) heavier than the benchmark
    simulates.  Both numbers are recorded: consumers must take the simulated
    one, and the other is what lets a rebuilt package be checked against the one
    it replaces.
    """
    try:
        from libero_asset_mass import simulated_mass_kg
        m = simulated_mass_kg(mjcf_path)
    except Exception as exc:  # a wrapper MJCF, or a family this rule has not met
        return {"simulated_mass_kg": None,
                "simulated_mass_unavailable": f"{type(exc).__name__}: {exc}"}
    return {
        "simulated_mass_kg": m["mass_kg"],
        "standalone_mass_kg": m["standalone_mass_kg"],
        "mass_ratio_standalone_over_simulated": m["ratio_standalone_over_simulated"],
        "simulated_com_m": m["com"],
        "simulated_inertia_diag_kg_m2": m["inertia_diag"],
        "visual_geoms_stripped": m["visual_geoms_stripped"],
    }


def resolve_semantic_constraints(asset_id: str, entry: dict) -> dict:
    """The frozen constraints for a pilot, the inventory's for anyone else.

    A pilot id is refused an inventory override on purpose: the frozen Stage1 A
    run and the gates hashed from it must stay reproducible, and an inventory is
    an input any caller can rewrite.
    """
    declared = entry.get("semantic_constraints")
    if asset_id in SEMANTIC_CONSTRAINTS:
        if declared is not None:
            raise SystemExit(
                f"{asset_id}: semantic constraints for this id are frozen in "
                "stage1a_asset_import; an inventory may not override them")
        return dict(SEMANTIC_CONSTRAINTS[asset_id])
    if not isinstance(declared, dict):
        raise SystemExit(
            f"{asset_id}: not one of the ids this module knows "
            f"({sorted(SEMANTIC_CONSTRAINTS)}), so its inventory entry must "
            f"carry semantic_constraints with {list(REQUIRED_CONSTRAINT_KEYS)}")
    missing = [k for k in REQUIRED_CONSTRAINT_KEYS if not declared.get(k)]
    if missing:
        raise SystemExit(
            f"{asset_id}: inventory semantic_constraints is missing {missing}")
    return dict(declared)


def process_asset(asset_id: str, inventory: dict, run_dir: Path) -> dict:
    entry = next(a for a in inventory["assets"] if a["id"] == asset_id)
    out_dir = run_dir / "canonical_asset" / asset_id
    (out_dir / "textures").mkdir(parents=True, exist_ok=True)

    if asset_id == "A06":
        wrapper = build_toaster_wrapper(out_dir / "wrapper")
        mjcf_path = wrapper
        source_mjcf = Path(entry["mjcf_path"])
    else:
        mjcf_path = Path(entry["mjcf_path"])
        source_mjcf = mjcf_path

    xml_view = parse_asset_xml(mjcf_path)
    model = mujoco.MjModel.from_xml_path(str(mjcf_path))
    snapshot = physics_snapshot(model)

    canon = canonical_mesh_body_local(model)
    verts, faces, uv = canon["vertices"], canon["faces"], canon["texcoords"]

    texture_files = []
    if asset_id == "A06":
        # No source texture: the "original" look is the kitchen's flat grey
        # material; the procedural checker truth lives in stage1a_conditioning.
        mtl_name = "canonical_original_grey"
        mtl_text = (
            f"newmtl {mtl_name}\nKd 0.68 0.68 0.68\nKa 0 0 0\nKs 0.2 0.2 0.2\nNs 8\n"
        )
        (out_dir / "canonical.mtl").write_text(mtl_text, encoding="utf-8")
        mtl_file = "canonical.mtl"
    else:
        tex_src = Path(entry["texture_path"])
        tex_dst = out_dir / "textures" / tex_src.name
        if not tex_dst.exists():
            shutil.copy2(tex_src, tex_dst)
        texture_files.append(
            {"role": "original_texture", "source_path": str(tex_src),
             "copied_path": str(tex_dst), "sha256": sha256_file(tex_src)}
        )
        mtl_name = "canonical_original"
        (out_dir / "canonical.mtl").write_text(
            f"newmtl {mtl_name}\nKd 1 1 1\nmap_Kd textures/{tex_src.name}\n",
            encoding="utf-8",
        )
        mtl_file = "canonical.mtl"

    obj_path = out_dir / "canonical.obj"
    write_obj(obj_path, verts, faces, uv, mtl_name, mtl_file)

    # Identity bridge: geometry_hash is pose/uniform-scale invariant, so the
    # canonical (compiled-MSH-derived) mesh can be compared against the
    # inventory's candidate hash computed on the source OBJ.
    canonical_ghash = geometry_hash(verts)
    # Some LIBERO assets ship only the compiled `.msh` their MJCF references
    # -- `cookies` is the one in the hope family -- so there is no source OBJ
    # to bridge against.  Record that, rather than hashing an MSH through a
    # loader that cannot read it, or reporting a bridge that was never made.
    source_obj = entry.get("mesh_path") or None
    obj_ghash = geometry_hash(source_obj) if source_obj else None

    provenance = dict(canon["provenance"])
    provenance.update(
        {
            "asset_id": asset_id,
            "candidate_id": entry["candidate_id"],
            "source_family": entry["source_family"],
            "mjcf_used": str(mjcf_path),
            "mjcf_is_wrapper": asset_id == "A06",
            "source_mjcf": str(source_mjcf),
            "source_obj": source_obj,
            "xml_mesh_scale": entry["mjcf_mesh_scale"],
            "xml_view": xml_view,
            "canonical_obj": str(obj_path),
            "canonical_geometry_hash": canonical_ghash,
            "source_obj_geometry_hash": obj_ghash,
            "inventory_candidate_geometry_hash": entry.get("candidate_geometry_hash"),
            "identity_bridge": (
                "SOURCE_OBJ_ABSENT" if source_obj is None
                else "MATCH_SOURCE_OBJ"
                if canonical_ghash == obj_ghash == entry.get("candidate_geometry_hash")
                else "CHECK_MISMATCH_BELOW"
            ),
            "canonical_matches_candidate_hash":
                canonical_ghash == entry.get("candidate_geometry_hash"),
            "canonical_matches_source_obj_hash": canonical_ghash == obj_ghash,
            "source_files_sha256": {
                "mjcf_used": sha256_file(mjcf_path),
                **({"source_obj": sha256_file(source_obj)} if source_obj else {}),
            },
        }
    )
    if source_obj is not None and canonical_ghash != obj_ghash:
        provenance["identity_bridge_diagnosis"] = diagnose_identity_bridge(
            source_obj, verts, entry["mjcf_mesh_scale"]
        )

    constraints = resolve_semantic_constraints(asset_id, entry)
    constraints["asset_id"] = asset_id
    constraints["license"] = entry.get("source_asset_license", "UNKNOWN")
    if asset_id == "A06":
        constraints["license_path"] = TOASTER["license_path"]
        constraints["kitchen_world_placement"] = {
            "pos": [float(v) for v in TOASTER["kitchen_pos"].split()],
            "quat": [float(v) for v in TOASTER["kitchen_quat"].split()],
        }

    (out_dir / "physics_snapshot.json").write_text(
        json.dumps(snapshot, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "provenance.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "semantic_constraints.json").write_text(
        json.dumps(constraints, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    return {
        "asset_id": asset_id,
        "candidate_id": entry["candidate_id"],
        "mjcf_used": str(mjcf_path),
        "canonical_obj": str(obj_path),
        "vertex_count": int(len(verts)),
        "face_count": int(len(faces)),
        "has_texcoords": uv is not None,
        "bbox_diag_m": provenance["bbox_diag_m"],
        "canonical_geometry_hash": canonical_ghash,
        "source_obj_geometry_hash": obj_ghash,
        "canonical_matches_candidate_hash": provenance["canonical_matches_candidate_hash"],
        "physics_snapshot_sha256": snapshot["content_sha256"],
        "joint_count": len(snapshot["joints"]),
        "site_count": len(snapshot["sites"]),
        "geom_counts": {
            "visual_mesh": sum(
                1 for g in snapshot["geoms"] if g["type_name"] == "mjGEOM_MESH"
            ),
            "collision": sum(
                1 for g in snapshot["geoms"] if g["contype"] != 0 or g["conaffinity"] != 0
            ),
        },
        "total_mass_kg": snapshot["total_mass_kg"],
        **_mass_fields(mjcf_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", required=True, help="asset-inventory.json path")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--assets", default=",".join(PILOT_IDS))
    args = parser.parse_args()

    inventory = json.loads(Path(args.inventory).read_text(encoding="utf-8"))
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    ids = [a.strip() for a in args.assets.split(",") if a.strip()]
    # An id this module does not know by heart is allowed when its inventory
    # entry declares what the import must preserve; `resolve_semantic_constraints`
    # is that gate and it runs per asset below.  What is checked here is only
    # that the inventory has an entry at all, because the failure otherwise is a
    # StopIteration several frames deep.
    listed = {a["id"] for a in inventory["assets"]}
    absent = [a for a in ids if a not in listed]
    if absent:
        raise SystemExit(
            f"{args.inventory} has no entry for {absent}; it lists {sorted(listed)}")

    results = [process_asset(a, inventory, run_dir) for a in ids]

    # Merge rather than replace: adding one asset to an existing run must not
    # drop the others from import_report.json, which stage1a_conditioning and
    # stage1a_controls read as their asset table.  On a clean run dir there is
    # nothing to merge, so the frozen three-asset command is unchanged.
    report_path = run_dir / "import_report.json"
    previous = []
    if report_path.exists():
        try:
            previous = json.loads(report_path.read_text(encoding="utf-8")).get("assets", [])
        except (OSError, ValueError):
            previous = []
    fresh = {r["asset_id"] for r in results}
    merged = [r for r in previous if r["asset_id"] not in fresh] + results
    merged.sort(key=lambda r: r["asset_id"])

    report = {
        "schema": SCHEMA,
        "inventory": args.inventory,
        "code_baseline": inventory.get("code_baseline"),
        "assets": merged,
    }
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    for r in results:
        bridge = "OK" if r["canonical_matches_candidate_hash"] else "MISMATCH"
        print(
            f"{r['asset_id']} {r['candidate_id']}: verts={r['vertex_count']} "
            f"faces={r['face_count']} diag={r['bbox_diag_m']:.4f}m "
            f"ghash={r['canonical_geometry_hash']} bridge={bridge}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
