#!/usr/bin/env python3
"""Swap a generated mesh and texture into a LIBERO object MJCF, in place.

Every rule here was paid for by an evaluation that came out wrong first
(Gen2Sim2Real round w5g, decision.md §48-§61):

* **Pose** (``gen_asset_pose``): upright by generator convention, yaw and in-box
  slide by registration against the original visual mesh.
* **Multi-part objects are written once.**  ``moka_pot`` has a body and a handle
  mesh; the old rule squeezed the whole generated pot into *each* part's box and
  left a pot three times too thin where the handle was.  Now the whole mesh goes
  into the first visual mesh, fitted to the union of all visual parts, and the
  other visual geoms are removed from the XML.  Parts at different mesh scales
  (``wine_bottle``: label 0.505, body and cork 0.5) are converted into the first
  mesh's units first; at equal scales the ratio is exactly 1.0, so objects that
  worked before are written bit-for-bit as before.
* **Texcoords are written in the msh convention** (``v -> 1 - v``) and seam
  vertices are **not** welded.  Both mistakes together scrambled every generated
  texture the round had evaluated (§58); a textured mesh without UVs is an error.
* **The texture replaced is the one used by the written geom's material**, not the
  first texture in the file (they differ for ``wine_bottle``).  When that material
  has no texture at all (the wine bottle's body is a flat ``rgba``), a texture slot
  freed by a removed part is borrowed and the material's rgba is set to white,
  because MuJoCo multiplies rgba into the texture.  The borrowed file and the XML
  are both in the original asset, so restoring from backup undoes everything.
* **Mass is pinned** to the original by scaling collision-geom density
  (``pin_mass``), with MuJoCo's own mass computation as the source of truth.

Nothing here decides *which* generator or source to use; see
``experiments/gen_asset_swap.py``.
"""
from __future__ import annotations

import os
import shutil
import sys
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import trimesh

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from _modpath import setup as _modpath_setup; _modpath_setup()  # noqa: E702

import gen_asset_pose as POSE  # noqa: E402
from libero_msh import read_msh, write_msh  # noqa: E402


def mesh_to_msh_arrays(mesh: trimesh.Trimesh):
    """Vertices, normals, msh-convention texcoords and faces, seams left intact."""
    if not POSE.has_uv(mesh):
        raise ValueError("generated mesh has no per-vertex UV; refusing to invent a projection")
    uv = np.asarray(mesh.visual.uv, np.float32).copy()
    uv[:, 1] = 1.0 - uv[:, 1]
    return (np.asarray(mesh.vertices, np.float32), np.asarray(mesh.vertex_normals, np.float32),
            uv, np.asarray(mesh.faces, np.int32))


def _visual_msh_geoms(root: ET.Element) -> tuple[list[ET.Element], dict[str, ET.Element]]:
    assets = {m.get("name"): m for m in root.iter("mesh")}
    vis = [g for g in root.iter("geom")
           if g.get("type") == "mesh" and g.get("group") == "1"
           and assets.get(g.get("mesh")) is not None
           and assets[g.get("mesh")].get("file", "").endswith(".msh")]
    return vis, assets


def _scale(asset: ET.Element) -> np.ndarray:
    return np.array([float(x) for x in asset.get("scale", "1 1 1").split()])


def reference_visual(xml_path: str | Path) -> trimesh.Trimesh:
    """Union of an object's visual meshes, in the first visual mesh's units."""
    root = ET.parse(xml_path).getroot()
    vis, assets = _visual_msh_geoms(root)
    if not vis:
        raise ValueError(f"{xml_path}: no .msh visual geom")
    s0 = _scale(assets[vis[0].get("mesh")])
    parts = []
    for g in vis:
        a = assets[g.get("mesh")]
        o = read_msh(Path(xml_path).parent / a.get("file"))
        parts.append(trimesh.Trimesh(np.asarray(o["vert"], float) * (_scale(a) / s0),
                                     np.asarray(o["face"]), process=False))
    return trimesh.util.concatenate(parts) if len(parts) > 1 else parts[0]


@dataclass
class SwapRecord:
    xml: str
    generator: str
    yaw: int
    offset: tuple[float, float, float]
    score: float
    worst: float
    flat: bool
    n_parts: int
    removed_geoms: list[str] = field(default_factory=list)
    written: str = ""
    faces: int = 0
    texture_file: str | None = None
    texture_slot_borrowed: str | None = None
    texture_swapped: bool = False

    def as_dict(self) -> dict:
        return asdict(self)


def replace_object_visual(xml_path: str | Path, src_mesh: str | Path, *, generator: str,
                          backup_dir: str | Path | None = None,
                          max_faces: int | None = POSE.MAX_FACES) -> SwapRecord:
    """Write ``src_mesh`` into the object's first visual msh; drop the other visual geoms."""
    xml_path = Path(xml_path)
    tree = ET.parse(xml_path); root = tree.getroot()
    vis, assets = _visual_msh_geoms(root)
    if not vis:
        raise ValueError(f"{xml_path}: no .msh visual geom")
    if any(g.get("pos") or g.get("quat") for g in vis):
        raise ValueError(f"{xml_path}: a visual geom carries pos/quat; msh coordinates not comparable")
    ref = reference_visual(xml_path)
    src = trimesh.load(src_mesh, force="mesh", process=False)
    src = POSE.upright(POSE.decimate(src, max_faces), generator)
    reg = POSE.register_pose(src, ref)
    m = src.copy(); T = np.eye(4); T[:3, :3] = POSE.yaw_matrix(reg.yaw); m.apply_transform(T)
    rv = np.asarray(ref.vertices, float)
    m = POSE.fit_into_box(m, rv.max(0) - rv.min(0), (rv.max(0) + rv.min(0)) / 2, reg.offset)

    paths = [xml_path.parent / assets[g.get("mesh")].get("file") for g in vis]
    if backup_dir:
        os.makedirs(backup_dir, exist_ok=True)
        for p in paths + [xml_path]:
            b = Path(backup_dir) / p.name
            if not b.exists():
                shutil.copy2(p, b)
    V, N, uv, F = mesh_to_msh_arrays(m)
    write_msh(paths[0], V, N, uv, F)
    parent = {c: p for p in root.iter() for c in p}
    removed = []
    for g in vis[1:]:
        parent[g].remove(g); removed.append(g.get("mesh"))
    if removed:
        tree.write(xml_path, encoding="unicode")
    return SwapRecord(xml=str(xml_path), generator=generator, yaw=reg.yaw, offset=reg.offset,
                      score=reg.score, worst=reg.worst, flat=reg.flat, n_parts=len(vis),
                      removed_geoms=removed, written=str(paths[0].relative_to(xml_path.parent)),
                      faces=len(F))


def swap_texture(xml_path: str | Path, texture_image: str | Path, record: SwapRecord,
                 backup_dir: str | Path | None = None) -> SwapRecord:
    """Overwrite the texture used by the written geom's material (borrowing a slot if needed)."""
    from PIL import Image

    xml_path = Path(xml_path)
    tree = ET.parse(xml_path); root = tree.getroot()
    mats = {m.get("name"): m for m in root.iter("material")}
    texs = {t.get("name"): t for t in root.iter("texture")}
    g0 = next(g for g in root.iter("geom") if g.get("type") == "mesh" and g.get("group") == "1")
    m0 = mats.get(g0.get("material"))
    tex = texs.get(m0.get("texture")) if m0 is not None else None
    if tex is None and m0 is not None:
        used = {mats[g.get("material")].get("texture") for g in root.iter("geom")
                if g.get("group") == "1" and g.get("material") in mats}
        spare = next((t for t in root.iter("texture") if t.get("file") and t.get("name") not in used), None)
        if spare is not None:
            m0.set("texture", spare.get("name")); m0.set("rgba", "1 1 1 1")
            m0.set("texrepeat", "1 1"); m0.set("texuniform", "false")
            tree.write(xml_path, encoding="unicode")
            tex = spare; record.texture_slot_borrowed = spare.get("name")
    if tex is None:
        return record          # nowhere to put a texture: recorded as not swapped
    dst = xml_path.parent / tex.get("file")
    if backup_dir and dst.exists():
        Path(backup_dir).mkdir(parents=True, exist_ok=True)
        b = Path(backup_dir) / f"{xml_path.stem}__{dst.name}"
        if not b.exists():
            shutil.copy2(dst, b)
    Image.open(texture_image).convert("RGB").save(dst)
    record.texture_file = tex.get("file"); record.texture_swapped = True
    return record


def pin_mass(xml_path: str | Path, target_kg: float, *, tol: float = 1e-4, iters: int = 4) -> float:
    """Scale collision-geom density until the scene mass equals ``target_kg``.

    CoACD fills the hollow of thin-walled objects, so at unchanged density a bowl's
    mass rose 2.3x; leaving it would change shape and mass at once.  Only density
    is scaled (not a written ``<inertial>``), keeping the hulls' own distribution.
    Iterative because MuJoCo's mesh-volume computation is the only source of truth.
    """
    from libero_asset_mass import simulated_mass_kg

    for _ in range(iters):
        cur = simulated_mass_kg(xml_path)["mass_kg"]
        if cur <= 0:
            raise ValueError(f"{xml_path}: no collision mass to scale")
        k = target_kg / cur
        if abs(k - 1.0) < tol:
            break
        tree = ET.parse(xml_path)
        for b in tree.getroot().iter("body"):
            for g in b.findall("geom"):
                if g.get("group") == "0":
                    g.set("density", f"{float(g.get('density', '100')) * k:.6f}")
        tree.write(xml_path, encoding="utf-8", xml_declaration=True)
    return float(simulated_mass_kg(xml_path)["mass_kg"])
