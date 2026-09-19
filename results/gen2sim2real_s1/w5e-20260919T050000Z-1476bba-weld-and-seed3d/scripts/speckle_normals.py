"""The speckle is not geometry and not aliasing -- so test the remaining candidate.

Geometry: the Seed3D surface measures smoothest of the three (one-ring offset 1.1 um
against the benchmark's 25.0, dihedral p99 13.98 deg against 47.98).
Aliasing: 4x supersampling removed only 23% of the pixel-scale variation and the speckle
survived visibly.

What is left is shading.  The S2 step exports `canonical.obj` with `mesh.export()`, which
writes whatever vertex normals the mesh carries; MuJoCo then shades with them.  If the
normals that came out of the generator disagree with the surface, a geometrically smooth
mesh stipples.

Two measurements and one control render:
  * angle between the normals the file carries and the ones recomputed from the faces;
  * the same render with the normals stripped, so MuJoCo must recompute them.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import trimesh

sys.path.insert(0, "/root")
os.environ.setdefault("MUJOCO_GL", "egl")
from w5d_check_render import render  # noqa: E402

ARMS = [("sd_42", "/root/s2_cond_all/sd_42/canonical.obj"),
        ("hy_42", "/root/s2_cond_all/hy_42/canonical.obj"),
        ("benchmark", "/root/s2_cond_all/benchmark/canonical.obj")]
OUT = "/root/check_speckle"


def stored_vs_recomputed(path):
    """Angle between the OBJ's own vertex normals and ones derived from the faces."""
    m = trimesh.load(path, process=False, force="mesh")
    stored = getattr(m, "_cache", None)
    # trimesh exposes loaded normals on the mesh; recompute by clearing them
    have = "vertex_normals" in (m._data.keys() if hasattr(m, "_data") else [])
    a = np.asarray(m.vertex_normals, dtype=np.float64).copy()
    m2 = trimesh.Trimesh(vertices=np.asarray(m.vertices), faces=np.asarray(m.faces),
                         process=False)
    b = np.asarray(m2.vertex_normals, dtype=np.float64)
    n = min(len(a), len(b))
    dot = np.clip((a[:n] * b[:n]).sum(axis=1), -1.0, 1.0)
    ang = np.degrees(np.arccos(dot))
    return {"file_carried_normals": bool(have), "n": int(n),
            "angle_mean_deg": float(ang.mean()),
            "angle_p99_deg": float(np.percentile(ang, 99)),
            "angle_max_deg": float(ang.max()),
            "frac_over_5deg": float((ang > 5).mean())}


def roughness(img):
    g = img.astype(np.float64).mean(axis=2)
    h, w = g.shape
    p = g[h // 3:2 * h // 3, w // 3:2 * w // 3]
    k = 5
    pad = np.pad(p, k // 2, mode="edge")
    sm = np.stack([pad[i:i + p.shape[0], j:j + p.shape[1]]
                   for i in range(k) for j in range(k)]).mean(axis=0)
    return float((p - sm).std())


def main() -> int:
    from PIL import Image
    os.makedirs(OUT, exist_ok=True)
    rows, out = [], []
    for tag, path in ARMS:
        stats = stored_vs_recomputed(path)
        as_is = render(path, [35], 420)[0]
        # re-export with normals stripped: same vertices, same faces, no normal data
        m = trimesh.load(path, process=False, force="mesh")
        clean = trimesh.Trimesh(vertices=np.asarray(m.vertices),
                                faces=np.asarray(m.faces), process=False)
        stripped_path = os.path.join(OUT, "%s_nonormals.obj" % tag)
        clean.export(stripped_path, include_normals=False)
        stripped = render(stripped_path, [35], 420)[0]
        r1, r2 = roughness(as_is), roughness(stripped)
        rec = {"tag": tag, **stats, "roughness_as_is": r1,
               "roughness_normals_stripped": r2,
               "reduction_pct": 100 * (1 - r2 / max(r1, 1e-9))}
        out.append(rec)
        rows.append(np.concatenate([as_is, stripped], axis=1))
        print("%-10s stored-vs-recomputed normals: mean %5.2f deg p99 %6.2f max %6.2f, "
              "%.1f%% over 5 deg | roughness %6.3f -> %6.3f (%.1f%% down)"
              % (tag, stats["angle_mean_deg"], stats["angle_p99_deg"],
                 stats["angle_max_deg"], 100 * stats["frac_over_5deg"], r1, r2,
                 rec["reduction_pct"]), flush=True)
    Image.fromarray(np.concatenate(rows, axis=0)).save(
        os.path.join(OUT, "speckle_normals.png"))
    json.dump(out, open("/root/seed3d_speckle_normals.json", "w"), indent=1)
    print("wrote %s/speckle_normals.png (left as-is, right normals stripped)" % OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
