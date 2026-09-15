"""Reproduce w1c's cavity check arithmetic exactly, then locate its error.

w1c: A07 cavity FAIL, error +12.3 mm, tolerance 3.3 mm. My geometric clearance
probe says the shipped hulls stop a 5 mm sphere 12.0 mm above the ray-cast inner
floor, and the repo's own formula subtracts the probe radius, so the two do not
actually agree -- the earlier "0.3 mm" was a comparison against an unsubtracted
number. Two candidates for the difference, both in w1c's own code:

  radius       w1c uses 0.008 m, not the 0.005 I assumed.
  inner floor  w1c takes the 5th percentile of the z of vertices within 25% of
               the max XY extent of the axis. A bowl's UNDERSIDE is near the
               axis too, so that percentile may land on the outer floor rather
               than the cavity's, biasing the error by the wall thickness.

This computes both definitions side by side and applies cavity_depth_error
verbatim, so the residual is attributed rather than guessed at.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, "/root/repo/pipeline/env")
MESH = Path("/root/stage1a_run/canonical_asset/A07/canonical.obj")


def planes(h):
    n = np.asarray(h.face_normals)
    o = np.asarray(h.vertices)[np.asarray(h.faces)[:, 0]]
    return n, np.einsum("fj,fj->f", n, o)


def clearance(pts, hulls):
    best = np.full(len(pts), np.inf)
    for h in hulls:
        n, d = planes(h)
        np.minimum(best, ((pts @ n.T) - d[None, :]).max(axis=1), out=best)
    return best


def main() -> int:
    mesh = trimesh.load(MESH, process=False, force="mesh")
    lo, hi = mesh.bounds
    lift = -float(lo[2]) + 0.002
    radius = 0.008
    tol = 0.02 * float(np.linalg.norm(hi - lo))

    # --- w1c's inner-floor definition, verbatim ---
    near_axis = mesh.vertices[np.hypot(mesh.vertices[:, 0], mesh.vertices[:, 1])
                              < 0.25 * float(max(hi[0] - lo[0], hi[1] - lo[1]))]
    w1c_floor_mesh = float(np.sort(near_axis[:, 2])[len(near_axis) // 20])

    # --- ray-cast cavity floor on the bowl axis ---
    pts = np.asarray(trimesh.sample.sample_surface(mesh, 100_000, seed=0)[0])
    top = pts[pts[:, 2] > float(hi[2]) - 0.1 * float(hi[2] - lo[2])]
    cx, cy = float(top[:, 0].mean()), float(top[:, 1].mean())
    locs, _, _ = mesh.ray.intersects_location(
        ray_origins=np.array([[cx, cy, float(hi[2]) + 0.05]]),
        ray_directions=np.array([[0.0, 0.0, -1.0]]))
    ray_floor_mesh = float(np.max(locs[:, 2]))

    print(f"tolerance          {tol*1000:6.2f} mm  (2% of bbox diagonal)")
    print(f"probe radius       {radius*1000:6.2f} mm")
    print(f"outer floor        {0.0:6.2f} mm (mesh z={float(lo[2]):+.4f})")
    print(f"w1c inner floor    {(w1c_floor_mesh-float(lo[2]))*1000:6.2f} mm above outer")
    print(f"ray  inner floor   {(ray_floor_mesh-float(lo[2]))*1000:6.2f} mm above outer")
    print(f"near-axis verts    {len(near_axis)}  (of {len(mesh.vertices)})\n")

    # --- true-mesh reach for this probe, the physical floor of the measurement ---
    zs = np.linspace(float(hi[2]), ray_floor_mesh, 300)
    axis = np.stack([np.full_like(zs, cx), np.full_like(zs, cy), zs], axis=1)
    _, dist, _ = trimesh.proximity.ProximityQuery(mesh).on_surface(axis)
    ok = np.nonzero(dist > radius)[0]
    mesh_rest = float(zs[ok[-1]]) if ok.size else float(hi[2])
    print(f"on the TRUE mesh an r={radius*1000:.0f}mm sphere rests with its centre "
          f"{(mesh_rest-ray_floor_mesh)*1000:+.2f} mm above the cavity floor")
    print(f"  -> repo formula on the true mesh: error = "
          f"{((mesh_rest-radius)-ray_floor_mesh)*1000:+.2f} mm (ray floor), "
          f"{((mesh_rest-radius)-w1c_floor_mesh)*1000:+.2f} mm (w1c floor)\n")

    rows = []
    for sweep, tags in (("/root/a07_sweep3", None),):
        for tag in sorted(p.name for p in Path(sweep).iterdir() if p.is_dir()):
            files = sorted((Path(sweep) / tag).glob("part_*.obj"))
            if not files:
                continue
            hulls = [trimesh.load(f, process=False, force="mesh") for f in files]
            cl = clearance(axis, hulls)
            ok = np.nonzero(cl > radius)[0]
            rest = float(zs[ok[-1]]) if ok.size else float(hi[2])
            e_ray = ((rest - radius) - ray_floor_mesh) * 1000
            e_w1c = ((rest - radius) - w1c_floor_mesh) * 1000
            resid = (rest - mesh_rest) * 1000
            print(f"{tag:20s} hulls={len(hulls):3d}  rest="
                  f"{(rest-ray_floor_mesh)*1000:+6.2f}mm  "
                  f"err(ray)={e_ray:+6.2f}  err(w1c floor)={e_w1c:+6.2f}  "
                  f"vs-true-mesh={resid:+6.2f}mm  "
                  f"{'PASS' if abs(e_ray) <= tol*1000 else 'FAIL'}(ray)")
            rows.append({"tag": tag, "hulls": len(hulls),
                         "rest_above_ray_floor_mm": (rest - ray_floor_mesh) * 1000,
                         "error_ray_mm": e_ray, "error_w1c_floor_mm": e_w1c,
                         "residual_vs_true_mesh_mm": resid,
                         "tolerance_mm": tol * 1000})
    Path("/root/a07_w1c_repro.json").write_text(json.dumps(
        {"probe_radius_m": radius, "tolerance_m": tol,
         "w1c_inner_floor_mm_above_outer": (w1c_floor_mesh - float(lo[2])) * 1000,
         "ray_inner_floor_mm_above_outer": (ray_floor_mesh - float(lo[2])) * 1000,
         "true_mesh_rest_above_ray_floor_mm": (mesh_rest - ray_floor_mesh) * 1000,
         "rows": rows}, indent=1))
    print("\nw1c recorded: FAIL, error +12.3 mm, tolerance 3.3 mm")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
