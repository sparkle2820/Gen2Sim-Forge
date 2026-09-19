"""S2 with the repair made CONDITIONAL, both generators under one rule.

Why a condition at all: the voxel remesh exists because TRELLIS.2's output carries
thousands of topological defects (Euler 4127-6238) and nothing else closes it.  Applied
to Hunyuan3D's output it is actively harmful -- those meshes arrive with ZERO boundary
edges and Euler 4 / -3 / 6, and the 1/256 remesh turns two of three into Euler -708 /
-591.  Dropping their 1-32 face debris leaves them watertight with the volume unchanged.

Two things this file learned the hard way, both encoded below:

  * "keep the largest connected component" is NOT the rule.  LIBERO's own textured.obj
    is 81 genuine components, the largest holding 14.5% of the faces; that rule reduced
    the benchmark can to a 2.40 cm^3 fragment.  The rule is "drop NEGLIGIBLE components"
    with a threshold (0.1% of faces) that separates 32-face debris from a real part.
  * `trimesh.split()` on a 950k-face TRELLIS.2 mesh with thousands of defects gets the
    process OOM-killed.  So a cheap edge count gates the expensive call: only a mesh
    that already looks closed (no boundary edges, few non-manifold edges) is a candidate
    for debris removal at all.  Everything else goes straight to the voxel repair.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import trimesh

REPO = "/root/a07_testrepo"
sys.path.insert(0, REPO + "/pipeline/assets")

OUT = Path("/root/s2_cond")
DENSITY = 100.0
VOXEL_DIV = 128                  # the pitch at which every TRELLIS.2 seed survives
STRAY_FACE_FRACTION = 0.001      # a component below this share of faces is debris
MAX_NONMANIFOLD_FOR_DEBRIS = 64  # above this it is not "a clean mesh with debris"
GT = ("/root/openvla-oft/LIBERO/libero/libero/assets/stable_hope_objects/"
      "tomato_sauce/textured.obj")

ARMS = [
    ("benchmark", GT, 0.01),
    ("t2_42", "/root/w5_gen/tomato_sauce_seed42.glb", 0.08956690707008841),
    ("t2_43", "/root/w5_gen/tomato_sauce_seed43.glb", 0.08757588429260091),
    ("t2_44", "/root/w5_gen/tomato_sauce_seed44.glb", 0.08923809080892507),
    ("hy_42", "/root/hy3d_gen/tomato_sauce_seed42.glb", 0.048273348711362976),
    ("hy_43", "/root/hy3d_gen/tomato_sauce_seed43.glb", 0.0465878094682901),
    ("hy_44", "/root/hy3d_gen/tomato_sauce_seed44.glb", 0.04772791846578998),
]


def biggest(p):
    sc = trimesh.load(p, process=False)
    g = list(sc.geometry.values()) if isinstance(sc, trimesh.Scene) else [sc]
    m = max((x for x in g if isinstance(x, trimesh.Trimesh)), key=lambda x: len(x.faces))
    m = m.copy()
    # ⚠️ The weld is load-bearing.  `merge_vertices()` alone keeps vertices a GLB
    # duplicated at identical coordinates to carry separate UV/normal data, so every UV
    # seam reads as a pair of boundary edges.  Measured on tomato_sauce seed42: 332718
    # "boundary edges" under the default weld and 3 under this one; the Seed3D asset went
    # from 55462 boundary edges and Euler 1494 to zero and Euler 2.  The shipped
    # `w5_physicalize.py` uses the default, which is why the voxel repair looked
    # mandatory for TRELLIS.2 output -- a measurement artefact, not a property of it.
    m.merge_vertices(merge_tex=True, merge_norm=True)
    return m


def edge_stats(m):
    """Boundary and non-manifold edge counts.  Cheap; no connectivity pass."""
    _, counts = np.unique(m.edges_sorted, axis=0, return_counts=True)
    return int((counts == 1).sum()), int((counts > 2).sum())


def voxel_repair(m, div):
    pitch = float(np.linalg.norm(m.bounds[1] - m.bounds[0])) / div
    surface = m.voxelized(pitch=pitch)
    vg = m.voxelized(pitch=pitch).fill(method="base")
    r = vg.marching_cubes
    r.apply_transform(vg.transform)
    bbox = float(np.prod(m.bounds[1] - m.bounds[0]))
    frac = float(abs(r.volume) / bbox) if bbox > 0 else 0.0
    shell = bool(vg.filled_count <= surface.filled_count * 1.05 or frac < 0.15)
    return r, {"pitch_m": pitch, "shell": shell, "volume_fraction_of_bbox": frac}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for tag, path, scale in ARMS:
        t0 = time.perf_counter()
        raw = biggest(path)
        raw.apply_scale(scale)
        boundary, nonmanifold = edge_stats(raw)
        rec = {"tag": tag, "source": path,
               "raw": {"faces": int(len(raw.faces)), "watertight": bool(raw.is_watertight),
                       "euler": int(raw.euler_number), "boundary_edges": boundary,
                       "nonmanifold_edges": nonmanifold}}
        print("%-10s raw %8d faces  wt=%-5s euler=%-6d boundary=%-6d nonmanifold=%-5d"
              % (tag, len(raw.faces), raw.is_watertight, raw.euler_number,
                 boundary, nonmanifold), flush=True)

        mesh = None
        debris_ok = (boundary == 0 and nonmanifold <= MAX_NONMANIFOLD_FOR_DEBRIS
                     and not raw.is_watertight)
        rec["debris_path_considered"] = debris_ok
        if raw.is_watertight:
            mesh = raw
            rec["repair"] = {"applied": False, "why": "already watertight as loaded"}
        elif debris_ok:
            comps = raw.split(only_watertight=False)
            keep = [c for c in comps if len(c.faces) >= STRAY_FACE_FRACTION * len(raw.faces)]
            dropped = len(raw.faces) - sum(len(c.faces) for c in keep)
            rec["debris"] = {"components": len(comps), "kept": len(keep),
                             "dropped_faces": int(dropped),
                             "dropped_fraction": float(dropped) / len(raw.faces)}
            cand = keep[0] if len(keep) == 1 else trimesh.util.concatenate(keep)
            if cand.is_watertight:
                mesh = cand
                rec["repair"] = {"applied": False,
                                 "why": "watertight after dropping %d debris faces" % dropped}
                print("           debris: %d components, dropped %d faces (%.4f%%) -> watertight"
                      % (len(comps), dropped, 100.0 * dropped / len(raw.faces)), flush=True)
            else:
                print("           debris removal did not close it; falling back to repair",
                      flush=True)

        if mesh is None:
            mesh, info = voxel_repair(raw, VOXEL_DIV)
            rec["repair"] = {"applied": True, "voxel_div": VOXEL_DIV, **info}
            print("           voxel repair 1/%d -> wt=%s euler=%d"
                  % (VOXEL_DIV, mesh.is_watertight, mesh.euler_number), flush=True)
            if not mesh.is_watertight or info["shell"]:
                rec["s2_failed"] = {"step": "watertight_repair"}
                rec["total_s"] = round(time.perf_counter() - t0, 1)
                rows.append(rec)
                print("%-10s S2 FAILED\n" % tag, flush=True)
                continue

        d = OUT / tag
        d.mkdir(parents=True, exist_ok=True)
        visual = d / "canonical.obj"
        mesh.export(visual)
        cmd = [sys.executable, REPO + "/pipeline/assets/coacd_asset_pipeline.py",
               "--input", str(visual), "--output-root", str(d / "coacd"),
               "--threshold", "0.02", "--real-metric", "--no-merge"]
        env = dict(os.environ, OMP_NUM_THREADS="1")  # x4: reproducible only single-threaded
        t = time.perf_counter()
        res = subprocess.run(cmd, capture_output=True, text=True, env=env)
        if res.returncode != 0:
            print(res.stdout[-1200:], res.stderr[-1200:], flush=True)
            raise SystemExit("%s: coacd failed" % tag)
        hulls = sorted(str(h) for h in (d / "coacd" / "assets").rglob("part_*.obj"))
        mass = float(abs(mesh.volume) * DENSITY)
        rec.update({
            "coacd": {"hulls": len(hulls), "seconds": round(time.perf_counter() - t, 1)},
            "final": {"faces": int(len(mesh.faces)), "watertight": bool(mesh.is_watertight),
                      "euler": int(mesh.euler_number),
                      "volume_cm3": float(abs(mesh.volume) * 1e6), "mass_kg": mass},
            "extents_mm": [float(v) * 1000 for v in (mesh.bounds[1] - mesh.bounds[0])],
            "total_s": round(time.perf_counter() - t0, 1)})
        rows.append(rec)
        print("%-10s -> %7d faces  vol %7.2f cm^3  mass %.5f kg  %d hulls  %.0fs\n"
              % (tag, len(mesh.faces), rec["final"]["volume_cm3"], mass, len(hulls),
                 rec["total_s"]), flush=True)
        (OUT / "s2_conditional.json").write_text(json.dumps(rows, indent=1))

    (OUT / "s2_conditional.json").write_text(json.dumps(rows, indent=1))
    print("%-10s %9s %11s %10s %7s %7s" %
          ("arm", "repaired", "volume_cm3", "mass_kg", "hulls", "euler"))
    for r in rows:
        if "s2_failed" in r:
            print("%-10s %9s %11s %10s %7s %7s  FAILED" % (r["tag"], "yes", "-", "-", "-", "-"))
            continue
        print("%-10s %9s %11.2f %10.5f %7d %7d" %
              (r["tag"], "yes" if r["repair"]["applied"] else "no",
               r["final"]["volume_cm3"], r["final"]["mass_kg"],
               r["coacd"]["hulls"], r["final"]["euler"]))
    for fam, pref in (("TRELLIS.2", "t2_"), ("Hunyuan3D", "hy_")):
        v = np.array([r["final"]["volume_cm3"] for r in rows
                      if r["tag"].startswith(pref) and "s2_failed" not in r])
        if len(v) >= 2:
            print("%-10s survived %d/3, volume spread %.2f cm^3 = %.1f%% of mean %.2f cm^3"
                  % (fam, len(v), v.max() - v.min(),
                     100 * (v.max() - v.min()) / v.mean(), v.mean()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
