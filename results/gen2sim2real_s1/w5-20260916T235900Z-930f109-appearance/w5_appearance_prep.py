"""Prepare the generated can as a Stage-1A asset, so the frozen S3 chain can run.

The appearance face is fitted from renders of the ORIGINAL textured mesh, not
the voxel-repaired one: the remesh discards UVs and texture, and the whole point
of the dual-face asset is that the physics face and the rendering face are two
descriptions of the SAME object frame rather than the same mesh.

⚠️ So the two faces of this asset differ by the repair's own error, which W5
measured at about 0.3 mm on this object. They are bound by the frame, not by the
geometry, and that is a property of the pipeline, not a mistake here.

`stage1a_asset_import` consumes an MJCF plus an inventory entry, so the GLB has
to become something MuJoCo can compile: an OBJ with UVs beside a PNG. The scale
is the one the ICP registration recovered (0.0875762 m per unit box), which puts
this mesh in the same metric frame as the physics face built from the same
number.

Nothing here re-derives a camera convention: that comes from
`stage1a_camera_plan`, which the S3 chain already froze.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

GLB = Path("/root/w5_gen/tomato_sauce_seed43.glb")
SCALE = 0.0875762
AID = "G01"                      # generated asset 01
ROOT = Path("/root/w5_appearance")
ASSET_DIR = ROOT / "source" / AID

MJCF = """<mujoco model="{aid}">
  <compiler angle="radian" meshdir="." texturedir="."/>
  <asset>
    <mesh name="{aid}_vis" file="{obj}" scale="1 1 1"/>
    <texture name="{aid}_tex" type="2d" file="{png}"/>
    <material name="{aid}_mat" texture="{aid}_tex" specular="0.1" shininess="0.1"/>
  </asset>
  <worldbody>
    <body name="object" pos="0 0 0">
      <geom name="{aid}_visual" type="mesh" mesh="{aid}_vis" material="{aid}_mat"
            group="1" contype="0" conaffinity="0" density="0"/>
      <geom name="{aid}_coll" type="box" size="{sx} {sy} {sz}" pos="{px} {py} {pz}"
            group="0" rgba="0.8 0.8 0.8 0.3"/>
    </body>
  </worldbody>
</mujoco>
"""


def candidate_hash(obj_path: Path) -> str:
    """The inventory field the identity bridge checks against.

    It wants `asset_registry.geometry_hash` -- pose- and uniform-scale-invariant
    -- not a file digest. The first version put a sha256 of the .obj there, so
    the bridge reported MISMATCH on an asset that was perfectly fine, which is
    worse than no bridge: it trains the reader to ignore the check.
    """
    import sys as _sys
    for d in ("assets", "appearance", "env", ""):
        _sys.path.insert(0, "/root/a07_testrepo/pipeline/" + d)
    from asset_registry import geometry_hash
    return geometry_hash(str(obj_path))


def sha16(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def main() -> int:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    sc = trimesh.load(str(GLB), process=False)
    geoms = list(sc.geometry.values()) if isinstance(sc, trimesh.Scene) else [sc]
    m = max((g for g in geoms if isinstance(g, trimesh.Trimesh)),
            key=lambda g: len(g.faces))
    m = m.copy()
    m.apply_scale(SCALE)
    lo, hi = m.bounds
    print("generated mesh: %d verts %d faces, extents %s mm"
          % (len(m.vertices), len(m.faces),
             [round(float(v) * 1000, 1) for v in (hi - lo)]), flush=True)

    uv = getattr(m.visual, "uv", None)
    img = getattr(getattr(m.visual, "material", None), "baseColorTexture", None)
    if uv is None or img is None:
        raise SystemExit("mesh has no UV texture; the appearance face needs one")
    print("uv %s, texture %s" % (np.asarray(uv).shape, img.size), flush=True)

    png = ASSET_DIR / ("%s_texture.png" % AID)
    img.convert("RGB").save(png)
    obj = ASSET_DIR / ("%s.obj" % AID)
    # trimesh writes the .mtl and rewrites the texture next to the obj; the copy
    # above is the one the MJCF and the inventory point at, so both exist and
    # neither depends on trimesh's naming
    # include_texture=True writes the `vt` lines and `v/vt` faces.  The first
    # version passed False: the OBJ had no texcoords, MuJoCo painted the 4096²
    # texture along one axis, and the whole S3 chain -- 416 conditioning renders
    # and the 3DGS fit scored against them -- ran on a streaked can.  The fit
    # numbers from that run (38.5 / 40.4 dB) are a fit to streaks and are
    # withdrawn; see the corrected appearance record.
    obj.write_text(trimesh.exchange.obj.export_obj(
        m, include_texture=True, include_normals=False, write_texture=False))
    print("wrote %s (%.1f MB) and %s (%.1f MB)"
          % (obj.name, obj.stat().st_size / 2**20,
             png.name, png.stat().st_size / 2**20), flush=True)

    mjcf = ASSET_DIR / ("%s.xml" % AID)
    # a BOX collision geom, not a second mesh: `stage1a_asset_import` requires
    # exactly one mesh geom in the model, and LIBERO's own tomato_sauce.xml has
    # the same shape -- one textured mesh for looks, primitives for contact.
    # The real physics face is the CoACD decomposition built elsewhere; this box
    # only exists so the model compiles.
    half = (hi - lo) / 2.0
    mid = (hi + lo) / 2.0
    mjcf.write_text(MJCF.format(
        aid=AID, obj=obj.name, png=png.name,
        sx=half[0], sy=half[1], sz=half[2],
        px=mid[0], py=mid[1], pz=mid[2]))

    inventory = ROOT / ("asset-inventory-%s.json" % AID)
    inventory.write_text(json.dumps({
        "schema": "asset_inventory_v1_addendum",
        "code_baseline": "930f109",
        "note": ("G01 is the TRELLIS.2 generation of LIBERO's tomato_sauce "
                 "(seed 43, pipeline_type 512), scaled by the 0.0875762 m/unit-box "
                 "recovered by ICP registration against the benchmark asset. The "
                 "appearance face uses the ORIGINAL textured mesh; the physics "
                 "face is the voxel-repaired one, which differs by ~0.3 mm."),
        "assets": [{
            "id": AID,
            "candidate_id": "trellis2_tomato_sauce_seed43",
            "mesh_path": str(obj),
            "mjcf_path": str(mjcf),
            "texture_path": str(png),
            "source_family": "TRELLIS.2-4B",
            "mjcf_mesh_scale": [1.0, 1.0, 1.0],
            "candidate_geometry_hash": candidate_hash(obj),
            "source_asset_license": "MIT (TRELLIS.2 weights); derived from LIBERO render",
            "cpu_xml_compile": "NOT_RUN",
        }],
    }, indent=2))
    print("wrote %s" % inventory, flush=True)

    # compile check: if MuJoCo cannot read it, the whole chain stops here
    import mujoco
    model = mujoco.MjModel.from_xml_path(str(mjcf))
    print("MuJoCo compiled it: %d meshes, %d geoms, %d textures"
          % (model.nmesh, model.ngeom, model.ntex), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
