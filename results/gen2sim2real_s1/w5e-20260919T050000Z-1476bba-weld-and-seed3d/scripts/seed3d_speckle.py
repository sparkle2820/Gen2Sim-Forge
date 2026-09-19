"""What is the speckle on the Seed3D surfaces?

The acceptance renders show a fine dotted pattern on the Seed3D meshes that neither the
benchmark nor Hunyuan3D shows.  Three candidates, and each leaves a different signature:

  shading      the GLB carries per-vertex normals that disagree with the face winding,
               so the renderer stipples a geometrically smooth surface.  Signature:
               large angle between stored vertex normals and recomputed ones, while the
               dihedral angles between neighbouring faces stay small.
  real noise   the vertices themselves sit off the local surface.  Signature: large
               dihedral angles, and a nonzero distance from each vertex to the plane
               its neighbours span.
  tessellation a 1M-face mesh of a 90 mm object has ~0.1 mm triangles; at 420 px the
               render simply cannot resolve them and aliases.  Signature: geometry and
               normals both clean, edge length far below the pixel footprint.

Measured against the benchmark and a Hunyuan3D mesh so "large" has a reference.
"""
from __future__ import annotations

import json

import numpy as np
import trimesh

FILES = [
    ("benchmark", "/root/openvla-oft/LIBERO/libero/libero/assets/stable_hope_objects/"
                  "tomato_sauce/textured.obj", 0.01),
    ("hunyuan3d", "/root/hy3d_gen/tomato_sauce_seed42.glb", 0.048273348711362976),
    ("seed3d", "/root/seed3d_gen/tomato_sauce_seed42.glb", 0.08187826483649277),
]


def load(p, scale):
    sc = trimesh.load(p, process=False)
    g = list(sc.geometry.values()) if isinstance(sc, trimesh.Scene) else [sc]
    m = max((x for x in g if isinstance(x, trimesh.Trimesh)), key=lambda x: len(x.faces))
    m = m.copy()
    raw_normals = np.asarray(m.vertex_normals).copy() if m.vertices.shape[0] else None
    m.merge_vertices(merge_tex=True, merge_norm=True)
    m.apply_scale(scale)
    return m, raw_normals


def main() -> int:
    out = []
    for tag, p, scale in FILES:
        m, _ = load(p, scale)
        # edge length against the render's pixel footprint: object spans ~420 px
        ext = float(np.linalg.norm(m.bounds[1] - m.bounds[0]))
        edges = np.linalg.norm(m.vertices[m.edges_unique[:, 0]]
                               - m.vertices[m.edges_unique[:, 1]], axis=1)
        px = ext / 420.0
        # dihedral angle between neighbouring faces: real surface noise shows here
        adj = m.face_adjacency_angles
        # how far each vertex sits off the plane of its own one-ring: local roughness,
        # expressed relative to the local edge length so meshes of different density compare
        v = np.asarray(m.vertices)
        n = np.asarray(m.vertex_normals)
        nb = m.vertex_neighbors
        idx = np.random.default_rng(0).choice(len(v), size=min(20000, len(v)), replace=False)
        off = []
        for i in idx:
            j = nb[i]
            if len(j) < 3:
                continue
            d = (v[j] - v[i]) @ n[i]
            off.append(abs(float(np.mean(d))))
        off = np.asarray(off)
        rec = {"tag": tag, "faces": int(len(m.faces)),
               "bbox_diag_m": ext,
               "edge_len_mean_mm": float(edges.mean() * 1000),
               "edge_len_vs_pixel": float(edges.mean() / px),
               "dihedral_deg_mean": float(np.degrees(adj).mean()),
               "dihedral_deg_p99": float(np.degrees(np.percentile(adj, 99))),
               "one_ring_offset_mean_um": float(off.mean() * 1e6),
               "one_ring_offset_p99_um": float(np.percentile(off, 99) * 1e6),
               "offset_over_edge": float(off.mean() / edges.mean())}
        out.append(rec)
        print("%-10s faces %7d  edge %6.3f mm (%.3f px)  dihedral mean %5.2f deg p99 %6.2f  "
              "one-ring offset %7.1f um (p99 %7.1f)  offset/edge %.4f"
              % (tag, rec["faces"], rec["edge_len_mean_mm"], rec["edge_len_vs_pixel"],
                 rec["dihedral_deg_mean"], rec["dihedral_deg_p99"],
                 rec["one_ring_offset_mean_um"], rec["one_ring_offset_p99_um"],
                 rec["offset_over_edge"]), flush=True)
    json.dump(out, open("/root/seed3d_speckle.json", "w"), indent=1)
    print("\nwrote /root/seed3d_speckle.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
