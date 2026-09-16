"""What does making a TRELLIS.2 mesh watertight actually cost?

W5 step 0 measured the damage: the generated GLB is not watertight at any
resolution and gets worse with resolution (Euler 16196 at 512, 51946 at 1024,
against 2 for a closed genus-0 surface). The plan makes `manifold3d` repair a
hard gate because W5b prints the mesh, and it left the choice of resolution open
"until the repair cost is measured". This measures it.

Three routes, because they fail differently:

  fill_holes   trimesh's own hole filling -- cheapest, and it only closes holes
               that are already bounded loops, so it cannot fix a self-
               intersection or a non-manifold edge
  manifold     a boolean union through manifold3d, which is what the repo
               already uses for its rack asset; it either produces a genuine
               2-manifold or raises
  voxel        voxelise and re-surface at a fixed pitch -- always succeeds and
               always changes the geometry, so it is the fallback of last
               resort and its deviation is the number that decides whether it
               is acceptable

For each: wall clock, whether the result is actually watertight (not whether the
call returned), Euler number, volume, and how far the repaired surface moved --
sampled both ways, because a repair that swallows a thin feature shows up only
in original->repaired, and one that adds a blob only in repaired->original.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import trimesh

SRC = Path("/root/w5_trellis")
N_SAMPLES = 50_000


def deviation(a: trimesh.Trimesh, b: trimesh.Trimesh) -> dict:
    """How far each surface is from the other, in mm of the unit-box model."""
    pa = np.asarray(trimesh.sample.sample_surface(a, N_SAMPLES, seed=0)[0])
    pb = np.asarray(trimesh.sample.sample_surface(b, N_SAMPLES, seed=0)[0])
    _, da, _ = trimesh.proximity.ProximityQuery(b).on_surface(pa)
    _, db, _ = trimesh.proximity.ProximityQuery(a).on_surface(pb)
    return {"a_to_b_mean_mm": float(da.mean() * 1000),
            "a_to_b_p99_mm": float(np.percentile(da, 99) * 1000),
            "a_to_b_max_mm": float(da.max() * 1000),
            "b_to_a_mean_mm": float(db.mean() * 1000),
            "b_to_a_p99_mm": float(np.percentile(db, 99) * 1000),
            "b_to_a_max_mm": float(db.max() * 1000)}


def summarise(m: trimesh.Trimesh) -> dict:
    wt = bool(m.is_watertight)
    return {"vertices": int(len(m.vertices)), "faces": int(len(m.faces)),
            "watertight": wt, "euler_number": int(m.euler_number),
            "volume_cm3": float(abs(m.volume) * 1e6) if wt else None}


def route_fill_holes(m):
    r = m.copy()
    r.process(validate=True)
    trimesh.repair.fill_holes(r)
    trimesh.repair.fix_normals(r)
    return r


def route_manifold(m):
    return trimesh.boolean.union([m.copy()], engine="manifold", check_volume=False)


def route_voxel(m, pitch):
    v = m.voxelized(pitch=pitch).fill()
    return v.marching_cubes


def main() -> int:
    files = sorted(SRC.glob("sample_*.glb"), key=lambda p: p.stat().st_size)
    out = []
    for p in files:
        scene = trimesh.load(str(p), process=False)
        geoms = (list(scene.geometry.values())
                 if isinstance(scene, trimesh.Scene) else [scene])
        mesh = max((g for g in geoms if isinstance(g, trimesh.Trimesh)),
                   key=lambda g: len(g.faces))
        base = summarise(mesh)
        print("%-26s before: %d faces watertight=%s euler=%d"
              % (p.name, base["faces"], base["watertight"], base["euler_number"]),
              flush=True)
        rec = {"file": p.name, "before": base, "routes": {}}
        routes = [("fill_holes", lambda m=mesh: route_fill_holes(m)),
                  ("manifold", lambda m=mesh: route_manifold(m)),
                  ("voxel_1/256", lambda m=mesh: route_voxel(m, 1.0 / 256)),
                  ("voxel_1/512", lambda m=mesh: route_voxel(m, 1.0 / 512))]
        for name, fn in routes:
            t0 = time.perf_counter()
            try:
                r = fn()
                secs = time.perf_counter() - t0
            except Exception as exc:  # noqa: BLE001
                secs = time.perf_counter() - t0
                rec["routes"][name] = {"error": "%s: %s" % (type(exc).__name__, exc),
                                       "seconds": round(secs, 1)}
                print("    %-12s FAILED %.1fs  %s: %s"
                      % (name, secs, type(exc).__name__, str(exc)[:90]), flush=True)
                continue
            s = summarise(r)
            dev = deviation(mesh, r) if len(r.faces) else {}
            rec["routes"][name] = {"seconds": round(secs, 1), **s, "deviation": dev}
            print("    %-12s %6.1fs  %8d faces  watertight=%-5s euler=%-7d "
                  "dev mean %.3f/%.3f mm  p99 %.3f/%.3f mm"
                  % (name, secs, s["faces"], s["watertight"], s["euler_number"],
                     dev.get("a_to_b_mean_mm", float("nan")),
                     dev.get("b_to_a_mean_mm", float("nan")),
                     dev.get("a_to_b_p99_mm", float("nan")),
                     dev.get("b_to_a_p99_mm", float("nan"))), flush=True)
        out.append(rec)
        Path(SRC / "repair_cost.json").write_text(json.dumps(out, indent=1))
    print("\nwrote %s" % (SRC / "repair_cost.json"))
    print("dev is original->repaired / repaired->original, in mm of the unit-box model")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
