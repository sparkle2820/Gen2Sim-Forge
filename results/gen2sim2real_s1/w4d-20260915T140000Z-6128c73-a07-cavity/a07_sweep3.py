"""Can any CoACD setting open A07's cavity enough to pass the repo's check?

w1c's cavity check: FAIL, error +12.3 mm against a 3.3 mm tolerance -- the probe
stops 12.3 mm above the geometric inner floor. The first sweep showed that
tightening `threshold` converges: 4 hulls stop a 5 mm sphere 19.6 mm above the
outer floor, 92 hulls only get to 13.8 mm. That is nowhere near enough, so the
knob is not `threshold`.

`merge` is the obvious suspect: it is the post-pass that fuses adjacent parts
back together when fusing does not raise the concavity cost much, which is
exactly the operation that refills a bowl. `preprocess_mode` decides whether the
non-watertight mesh is voxelised at all, and a bowl's interior is precisely what
voxelisation at resolution 50 closes off. Both are tested here against the
shipped setting, measured with the two instruments the controls validated:
surface coverage and axis clearance for a finger-sized sphere.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import trimesh

MESH = Path("/root/stage1a_run/canonical_asset/A07/canonical.obj")
OUT = Path("/root/a07_sweep3")
N_SAMPLES = 100_000


def planes(h):
    n = np.asarray(h.face_normals)
    o = np.asarray(h.vertices)[np.asarray(h.faces)[:, 0]]
    return n, np.einsum("fj,fj->f", n, o)


def protrusion(pts, hulls):
    best = np.full(len(pts), np.inf)
    for h in hulls:
        n, d = planes(h)
        np.minimum(best, ((pts @ n.T) - d[None, :]).max(axis=1), out=best)
    return best


def main() -> int:
    import coacd
    OUT.mkdir(parents=True, exist_ok=True)
    mesh = trimesh.load(MESH, process=False, force="mesh")
    lo, hi = mesh.bounds
    pts = np.asarray(trimesh.sample.sample_surface(mesh, N_SAMPLES, seed=0)[0])
    top = pts[pts[:, 2] > float(hi[2]) - 0.1 * float(hi[2] - lo[2])]
    cx, cy = float(top[:, 0].mean()), float(top[:, 1].mean())
    zs = np.linspace(float(hi[2]), float(lo[2]), 400)
    axis = np.stack([np.full_like(zs, cx), np.full_like(zs, cy), zs], axis=1)

    # the mesh's own inner floor on that axis, so clearance is comparable to
    # w1c's "+12.3 mm above the geometric inner floor"
    locs, _, _ = mesh.ray.intersects_location(
        ray_origins=np.array([[cx, cy, float(hi[2]) + 0.05]]),
        ray_directions=np.array([[0.0, 0.0, -1.0]]))
    inner_floor = float(np.max(locs[:, 2])) if len(locs) else float(lo[2])
    print(f"axis ({cx:+.4f},{cy:+.4f})  inner floor {(inner_floor-float(lo[2]))*1000:.1f} mm "
          f"above outer floor; outer height {(float(hi[2])-float(lo[2]))*1000:.1f} mm\n", flush=True)

    base = dict(threshold=0.05, max_convex_hull=-1, preprocess_mode="auto",
                preprocess_resolution=50, resolution=2000, mcts_nodes=20,
                mcts_iterations=150, mcts_max_depth=3, seed=0,
                real_metric=True, merge=True, max_ch_vertex=256,
                apx_mode="ch", decimate=False, extrude=False,
                extrude_margin=0.01, pca=False)
    grid = [
        ("shipped",            dict(base)),
        ("nomerge",            {**base, "merge": False}),
        ("nomerge_t02",        {**base, "merge": False, "threshold": 0.02}),
        ("nomerge_t02_pr200",  {**base, "merge": False, "threshold": 0.02,
                                "preprocess_resolution": 200}),
        ("nomerge_t01_pr200",  {**base, "merge": False, "threshold": 0.01,
                                "preprocess_resolution": 200}),
        ("pr200",              {**base, "preprocess_resolution": 200}),
    ]
    rows = []
    for tag, params in grid:
        d = OUT / tag
        d.mkdir(parents=True, exist_ok=True)
        try:
            t0 = time.perf_counter()
            parts = coacd.run_coacd(coacd.Mesh(mesh.vertices, mesh.faces), **params)
            secs = time.perf_counter() - t0
        except Exception as exc:  # noqa: BLE001
            print(f"{tag:20s} FAILED {type(exc).__name__}: {exc}", flush=True)
            rows.append({"tag": tag, "params": params, "error": str(exc)})
            continue
        hulls = []
        for i, (v, f) in enumerate(parts):
            h = trimesh.Trimesh(vertices=np.asarray(v), faces=np.asarray(f), process=False)
            h.export(d / f"part_{i:03d}.obj")
            hulls.append(h)
        pr = protrusion(pts, hulls)
        cl = protrusion(axis, hulls)
        reach = {}
        for r in (0.0, 0.005, 0.006):
            ok = np.nonzero(cl > r)[0]
            z = float(zs[ok[-1]]) if ok.size else float(hi[2])
            reach[r] = (z - inner_floor) * 1000      # + = stops above inner floor
        print(f"{tag:20s} hulls={len(hulls):3d} {secs:6.1f}s  "
              f"outside={100*(pr>1e-4).mean():5.2f}% worst={pr.max()*1000:+6.2f}mm  "
              f"| above inner floor r=0:{reach[0.0]:+6.1f} 5mm:{reach[0.005]:+6.1f} "
              f"6mm:{reach[0.006]:+6.1f} mm", flush=True)
        rows.append({"tag": tag, "params": params, "hulls": len(hulls),
                     "seconds": round(secs, 1),
                     "coverage": {"frac_outside": float((pr > 1e-4).mean()),
                                  "worst_protrusion_mm": float(pr.max() * 1000)},
                     "above_inner_floor_mm": {f"r{int(r*1000)}mm": reach[r] for r in reach}})
    (OUT / "sweep3.json").write_text(json.dumps(
        {"inner_floor_mm_above_outer": (inner_floor - float(lo[2])) * 1000,
         "axis_xy": [cx, cy], "rows": rows}, indent=1))
    print(f"\nwrote {OUT/'sweep3.json'}")
    print("w1c cavity check: FAIL at +12.3 mm above inner floor, tolerance 3.3 mm")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
