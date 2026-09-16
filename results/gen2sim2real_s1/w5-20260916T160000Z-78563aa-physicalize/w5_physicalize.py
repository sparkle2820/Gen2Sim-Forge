"""S2 physicalisation, run identically on the generated can and the benchmark one.

The question this line exists to answer is whether a generated asset can stand in
for a benchmark one, and the only way to see that is to put both through the same
pipeline and the same gates. So the benchmark asset gets the full treatment too --
including the watertight repair it also needs (its own Euler number is 69, not 2).
Anything that differs between the two arms is then the asset, not the process.

The six steps, in order:

  1 load + merge      the GLB stores per-face vertices; without merging every
                      mesh is a triangle soup and every topology test is a lie
  2 metric scale      the generated mesh is normalised into a unit box; the
                      scale comes from the ICP registration (0.0876 m/unit),
                      the benchmark's from its MJCF (0.01)
  3 watertight        voxel remesh at 1/256 of the object's own diagonal -- the
                      only route that works here (manifold3d refuses a
                      non-manifold input, fill_holes made it worse)
  4 decimate          CoACD's cost is superlinear in faces and the hulls do not
                      get better past a point
  5 CoACD             `--threshold 0.02 --real-metric --no-merge`, the setting
                      W4d chose for A07 on the repo's own cavity gate
  6 mass + inertia    from the repaired watertight mesh at a fixed density, the
                      SAME density for both arms, so the comparison is of shape

Mass is nominal, as the plan says it will be until W5b weighs the print.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import trimesh

OUT = Path("/root/w5_phys")
GT_OBJ = Path("/root/openvla-oft/LIBERO/libero/libero/assets/stable_hope_objects/"
              "tomato_sauce/textured.obj")
GEN_GLB = Path("/root/w5_gen/tomato_sauce_seed43.glb")
GEN_SCALE = 0.0875762          # metres per unit box, from the ICP registration
GT_SCALE = 0.01                # from tomato_sauce.xml's mesh scale
DENSITY = 100.0                # LIBERO's own density for this object, kg/m^3
VOXEL_DIV = 256
DECIMATE_FACES = 60_000


def biggest(p: Path) -> trimesh.Trimesh:
    sc = trimesh.load(str(p), process=False)
    g = list(sc.geometry.values()) if isinstance(sc, trimesh.Scene) else [sc]
    m = max((x for x in g if isinstance(x, trimesh.Trimesh)), key=lambda x: len(x.faces))
    m = m.copy()
    m.merge_vertices()
    return m


def watertight(m: trimesh.Trimesh, div: int) -> tuple[trimesh.Trimesh, dict]:
    """Voxelise, fill SOLID, re-surface.

    `method="base"` matters. trimesh's default fill is `holes`, which on this
    generated mesh filled nothing at all: 178197 voxels in, 178197 out -- exactly
    the surface count, i.e. a one-voxel SHELL. It came out watertight (a shell
    has an inside and an outside), it passed every topology check, and its volume
    was 24.3 cm^3 against the benchmark's 244.8 -- a tenfold error straight into
    mass and inertia. The benchmark mesh, with far fewer defects, happened to
    survive the same call, so testing on the clean asset would not have caught it.

    Hence the volume check below: a solid object fills a good fraction of its own
    bounding box, and anything that comes back near the surface-voxel count is a
    shell no matter what `is_watertight` says.
    """
    pitch = float(np.linalg.norm(m.bounds[1] - m.bounds[0])) / div
    surface = m.voxelized(pitch=pitch)
    vg = m.voxelized(pitch=pitch).fill(method="base")
    r = vg.marching_cubes
    r.apply_transform(vg.transform)     # marching_cubes returns GRID INDICES
    bbox = float(np.prod(m.bounds[1] - m.bounds[0]))
    frac = float(abs(r.volume) / bbox) if bbox > 0 else 0.0
    info = {"pitch_m": pitch, "surface_voxels": int(surface.filled_count),
            "filled_voxels": int(vg.filled_count),
            "volume_fraction_of_bbox": frac}
    if vg.filled_count <= surface.filled_count * 1.05 or frac < 0.15:
        raise SystemExit(
            "fill produced a shell, not a solid: %d filled against %d surface "
            "voxels, %.1f%% of the bounding box" %
            (vg.filled_count, surface.filled_count, frac * 100))
    return r, info


def build(tag: str, mesh_path: Path, scale: float) -> dict:
    t0 = time.perf_counter()
    raw = biggest(mesh_path)
    rec = {"tag": tag, "source": str(mesh_path),
           "raw": {"vertices": int(len(raw.vertices)), "faces": int(len(raw.faces)),
                   "watertight": bool(raw.is_watertight),
                   "euler": int(raw.euler_number)}}
    raw.apply_scale(scale)
    rec["extents_mm"] = [float(v) * 1000 for v in (raw.bounds[1] - raw.bounds[0])]
    print("%-10s raw %7d faces wt=%-5s euler=%-6d  extents %s mm"
          % (tag, len(raw.faces), raw.is_watertight, raw.euler_number,
             [round(v, 1) for v in rec["extents_mm"]]), flush=True)

    wt, fill_info = watertight(raw, VOXEL_DIV)
    rec["repaired"] = {"vertices": int(len(wt.vertices)), "faces": int(len(wt.faces)),
                       "watertight": bool(wt.is_watertight),
                       "euler": int(wt.euler_number),
                       "volume_cm3": float(abs(wt.volume) * 1e6), **fill_info}
    print("%-10s repaired %7d faces wt=%-5s euler=%-6d volume %.2f cm^3 (%.0f%% of bbox)"
          % (tag, len(wt.faces), wt.is_watertight, wt.euler_number,
             rec["repaired"]["volume_cm3"],
             fill_info["volume_fraction_of_bbox"] * 100), flush=True)
    if not wt.is_watertight:
        raise SystemExit("%s: repair did not produce a watertight mesh" % tag)

    # Decimation is optional here: `fast_simplification` is not installed and
    # PyPI is unreachable from this box. CoACD voxelises its input anyway
    # (`preprocess_resolution`), so the face count mostly costs load time --
    # but skipping a step the plan names has to be recorded, not assumed away.
    dec, decimated = wt, False
    if len(wt.faces) > DECIMATE_FACES:
        try:
            dec = wt.simplify_quadric_decimation(face_count=DECIMATE_FACES)
            decimated = True
        except (TypeError, ImportError, ModuleNotFoundError) as exc:
            print("%-10s decimation unavailable (%s); CoACD gets the full mesh"
                  % (tag, type(exc).__name__), flush=True)
    rec["decimated"] = {"faces": int(len(dec.faces)),
                        "watertight": bool(dec.is_watertight),
                        "applied": decimated}
    d = OUT / tag
    d.mkdir(parents=True, exist_ok=True)
    visual = d / "canonical.obj"
    dec.export(visual)
    print("%-10s decimated to %d faces wt=%s -> %s"
          % (tag, len(dec.faces), dec.is_watertight, visual), flush=True)

    cmd = [sys.executable, "/root/a07_testrepo/pipeline/assets/coacd_asset_pipeline.py",
           "--input", str(visual), "--output-root", str(d / "coacd"),
           "--threshold", "0.02", "--real-metric", "--no-merge"]
    t = time.perf_counter()
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stdout[-2000:], res.stderr[-2000:], flush=True)
        raise SystemExit("%s: coacd pipeline failed" % tag)
    hulls = sorted(str(h) for h in (d / "coacd" / "assets").rglob("part_*.obj"))
    rec["coacd"] = {"seconds": round(time.perf_counter() - t, 1),
                    "hulls": len(hulls), "params": "threshold 0.02, real_metric, no_merge"}
    print("%-10s coacd %d hulls in %.1fs" % (tag, len(hulls), rec["coacd"]["seconds"]),
          flush=True)

    mass = float(abs(wt.volume) * DENSITY)
    inertia = wt.moment_inertia * (mass / abs(wt.volume) / 1.0)
    evals = np.linalg.eigvalsh(inertia)
    rec["inertial"] = {"com": [float(v) for v in wt.center_mass],
                       "mass_kg": mass,
                       "inertia_diag": [float(max(v, 1e-12)) for v in evals],
                       "density_kg_m3": DENSITY,
                       "source": "repaired watertight mesh at a fixed density"}
    rec["visual"] = str(visual)
    rec["hulls"] = hulls
    rec["total_s"] = round(time.perf_counter() - t0, 1)
    print("%-10s mass %.4f kg  total %.1fs\n" % (tag, mass, rec["total_s"]), flush=True)
    return rec


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [build("benchmark", GT_OBJ, GT_SCALE),
            build("generated", GEN_GLB, GEN_SCALE)]
    (OUT / "physicalize.json").write_text(json.dumps(rows, indent=1))
    print("wrote %s" % (OUT / "physicalize.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
