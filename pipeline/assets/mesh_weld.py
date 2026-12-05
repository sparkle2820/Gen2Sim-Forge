"""One welding rule for every mesh this pipeline loads.

`trimesh.Trimesh.merge_vertices()` by default keeps vertices that a file duplicated at
identical coordinates in order to carry separate UV or normal data.  A textured OBJ or
GLB duplicates along every UV seam, so each seam reads as a pair of boundary edges and
the mesh reports itself open when it is closed.

Measured on this repo's own baseline (`w5e-20260919T050000Z-1476bba-weld-and-seed3d`,
`data/libero47_weld.json`), over the 40 LIBERO object meshes:

    default merge_vertices()        0 of 40 watertight
    merge_tex + merge_norm         26 of 40 watertight, 15 of them closed genus-0

On `tomato_sauce` specifically: not watertight / Euler 69 / 3718 boundary edges under
the default, watertight / Euler 2 / zero boundary edges under this one.  The same
artefact inflated a TRELLIS.2 mesh from 3 boundary edges to 332718, which is what made
the voxel repair look mandatory for generated assets.

So: any code that decides something from `is_watertight`, `euler_number` or a boundary
edge count must weld this way first, or it is measuring the exporter's UV layout rather
than the geometry.  `geometry_hash` and friends are unaffected -- they read coordinates,
and welding does not move any vertex.

Not a cure-all.  A mesh genuinely open stays open: LIBERO's `black_book` keeps its 1092
boundary edges and does not lose a single vertex to this weld.
"""
from __future__ import annotations

from typing import Any, Dict


def weld(mesh):
    """Merge vertices by POSITION, in place, and return the mesh.

    Accepts anything already loaded as a `trimesh.Trimesh`.
    """
    mesh.merge_vertices(merge_tex=True, merge_norm=True)
    return mesh


def load_welded(path, *, concatenate_scene: bool = False):
    """Load one mesh from disk and weld it by position.

    `concatenate_scene` decides what happens to a multi-geometry file: the default keeps
    the largest geometry, which is what every caller here wants (a textured asset whose
    extra geometries are debris); True concatenates them instead, for a file whose
    parts are all real.
    """
    import trimesh

    loaded = trimesh.load(str(path), process=False)
    if isinstance(loaded, trimesh.Scene):
        parts = [g for g in loaded.geometry.values()
                 if isinstance(g, trimesh.Trimesh) and len(g.faces)]
        if not parts:
            raise ValueError(f"no triangle geometry in {path}")
        loaded = (trimesh.util.concatenate(tuple(parts)) if concatenate_scene
                  else max(parts, key=lambda g: len(g.faces)))
    return weld(loaded.copy())


def topology(mesh) -> Dict[str, Any]:
    """The four numbers that decide whether a mesh needs repair.

    Reports them on the mesh AS GIVEN; weld first if the caller has not.
    """
    import numpy as np

    _, counts = np.unique(mesh.edges_sorted, axis=0, return_counts=True)
    return {"vertices": int(len(mesh.vertices)),
            "faces": int(len(mesh.faces)),
            "watertight": bool(mesh.is_watertight),
            "euler": int(mesh.euler_number),
            "boundary_edges": int((counts == 1).sum()),
            "nonmanifold_edges": int((counts > 2).sum())}
