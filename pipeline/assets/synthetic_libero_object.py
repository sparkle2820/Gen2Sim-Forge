#!/usr/bin/env python3
"""A tiny LIBERO-shaped object on disk, for tests of the swap modules.

Built to hit the cases the Gen2Sim2Real round found by failing on them: two visual
``.msh`` parts at *different* mesh scales (0.5 and 0.505, like ``wine_bottle``), a
body material with a flat ``rgba`` and no texture (the wine bottle's body), a
second part whose texture slot is freed when the part is removed, and a collision
box with LIBERO's contact attributes.  The generated source is a textured OBJ whose
"image-up" is +y, as Hunyuan3D and Seed3D return it.

Everything is written with the real writers (``libero_msh``, trimesh's OBJ export,
PIL) -- a fixture that bypasses them would test a format nobody produces.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import trimesh

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from _modpath import setup as _modpath_setup; _modpath_setup()  # noqa: E702

from libero_msh import write_msh  # noqa: E402

XML = """<mujoco model="toy_bottle">
  <asset>
    <texture file="label.png" name="tex-label" type="2d"/>
    <material name="label_mat" reflectance="0.5" texrepeat="1 1" texture="tex-label" texuniform="false"/>
    <material name="body_mat" reflectance="0.5" texrepeat="1 1" rgba="0.004 0.036 0.002 1" specular="0.5"/>
    <mesh file="visual/body_vis.msh" name="body_vis" scale="0.5 0.5 0.5"/>
    <mesh file="visual/label_vis.msh" name="label_vis" scale="0.505 0.505 0.505"/>
  </asset>
  <worldbody>
    <body>
      <body name="object">
        <geom type="mesh" mesh="body_vis" conaffinity="0" contype="0" group="1" material="body_mat"/>
        <geom type="mesh" mesh="label_vis" conaffinity="0" contype="0" group="1" material="label_mat"/>
        <geom solimp="0.998 0.998 0.001" solref="0.001 1" density="100" friction="0.95 0.3 0.1"
              type="box" size="0.02 0.02 0.05" group="0" rgba="0.8 0.8 0.8 0.3"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def _msh(path: Path, mesh: trimesh.Trimesh) -> None:
    n = len(mesh.vertices)
    uv = np.column_stack([np.linspace(0, 1, n), np.linspace(1, 0, n)])
    write_msh(path, mesh.vertices, mesh.vertex_normals, uv, mesh.faces)


def build_object(root: str | Path, name: str = "toy_bottle") -> Path:
    """Write ``<root>/objects/<name>/<name>.xml`` with its meshes and texture; return the XML path."""
    from PIL import Image

    d = Path(root) / "objects" / name
    (d / "visual").mkdir(parents=True, exist_ok=True)
    body = trimesh.creation.cylinder(radius=0.08, height=0.2, sections=24)
    label = trimesh.creation.box(extents=(0.01, 0.1, 0.08)); label.apply_translation((0.08, 0, 0))
    _msh(d / "visual" / "body_vis.msh", body)
    _msh(d / "visual" / "label_vis.msh", label)
    Image.new("RGB", (8, 8), (250, 250, 250)).save(d / "label.png")
    xml = d / f"{name}.xml"
    xml.write_text(XML.replace("toy_bottle", name))
    return xml


def build_source(root: str | Path, name: str = "gen") -> tuple[Path, Path]:
    """A textured, +y-up, deliberately asymmetric mesh (cylinder + side tab) and its texture."""
    from PIL import Image

    d = Path(root) / "generated"; d.mkdir(parents=True, exist_ok=True)
    body = trimesh.creation.cylinder(radius=0.3, height=1.0, sections=32)
    tab = trimesh.creation.box(extents=(0.25, 0.1, 0.4)); tab.apply_translation((0.4, 0, 0.1))
    m = trimesh.util.concatenate([body, tab])
    m.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, (1, 0, 0)))  # +z -> +y
    uv = np.column_stack([(m.vertices[:, 0] - m.vertices[:, 0].min()) / np.ptp(m.vertices[:, 0]),
                          (m.vertices[:, 1] - m.vertices[:, 1].min()) / np.ptp(m.vertices[:, 1])])
    tex = Image.new("RGB", (16, 16), (200, 30, 30))
    m.visual = trimesh.visual.TextureVisuals(uv=uv, image=tex)
    obj = d / f"{name}.obj"
    m.export(obj)
    png = d / f"{name}_texture.png"; tex.save(png)
    return obj, png
