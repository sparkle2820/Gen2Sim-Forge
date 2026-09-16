"""Does a topology-preserving decimator close the boundary the last round left open?

`fast_simplification` tore the repaired meshes open at every target -- the
surfaces are high-genus voxel remeshes (Euler -112 and 486) and collapsing their
thin tunnels produces non-manifold edges. The conclusion was that decimation
should leave the pipeline, with one stated gap: decimators that can be told to
preserve topology were never tried, because they would not install.

They install now (the Tsinghua mirror is reachable), and MeshLab ships two
filters that bear directly on this:

  quadric edge collapse            the same algorithm, but with `preservetopology`
                                   and `preserveboundary` switches
  edge collapse for marching cube  a decimator written specifically for
    meshes                         marching-cubes output, which is exactly what
                                   the watertight repair produces

Both are run at the same targets as the `fast_simplification` sweep so the two
are directly comparable, and the same three questions decide it: does the mesh
stay watertight, does the geometry survive, and is the achieved face count the
one that was asked for.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

SRC = {"benchmark": "/root/w5_phys/benchmark/canonical.obj",
       "generated": "/root/w5_phys/generated/canonical.obj"}
OUT = Path("/root/w5_pymeshlab")
TARGETS = (200_000, 60_000, 20_000, 5_000)
N = 30_000


def deviation(ref, other):
    tr, to = cKDTree(np.asarray(ref.vertices)), cKDTree(np.asarray(other.vertices))
    pr = np.asarray(trimesh.sample.sample_surface(ref, N, seed=0)[0])
    po = np.asarray(trimesh.sample.sample_surface(other, N, seed=0)[0])
    d1, _ = to.query(pr)
    d2, _ = tr.query(po)
    return (float(d1.mean() * 1000), float(d1.max() * 1000),
            float(d2.mean() * 1000), float(d2.max() * 1000))


def run_filter(ml, src: str, name: str, params: dict, out_path: Path):
    ms = ml.MeshSet()
    ms.load_new_mesh(src)
    t = time.perf_counter()
    ms.apply_filter(name, **params)
    secs = time.perf_counter() - t
    ms.save_current_mesh(str(out_path))
    return secs


def main() -> int:
    import pymeshlab as ml

    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for tag, src in SRC.items():
        ref = trimesh.load(src, process=False, force="mesh")
        ref_vol = float(abs(ref.volume) * 1e6)
        print("=== %s: %d faces, watertight=%s, euler=%d, %.2f cm^3 ==="
              % (tag, len(ref.faces), ref.is_watertight, ref.euler_number, ref_vol),
              flush=True)
        entry = {"tag": tag, "reference_faces": int(len(ref.faces)),
                 "reference_volume_cm3": ref_vol, "runs": []}

        cases = [("mc_collapse", "meshing_decimation_edge_collapse_for_marching_cube_meshes", {})]
        for tgt in TARGETS:
            if tgt >= len(ref.faces):
                continue
            cases.append(("qec_preserve_%d" % tgt,
                          "meshing_decimation_quadric_edge_collapse",
                          {"targetfacenum": tgt, "preservetopology": True,
                           "preserveboundary": True, "preservenormal": True,
                           "planarquadric": True, "autoclean": True}))
            cases.append(("qec_plain_%d" % tgt,
                          "meshing_decimation_quadric_edge_collapse",
                          {"targetfacenum": tgt, "preservetopology": False,
                           "autoclean": True}))

        for label, fname, params in cases:
            p = OUT / ("%s_%s.ply" % (tag, label))
            try:
                secs = run_filter(ml, src, fname, params, p)
            except Exception as exc:  # noqa: BLE001
                print("   %-22s FAILED %s: %s" % (label, type(exc).__name__,
                                                  str(exc)[:90]), flush=True)
                entry["runs"].append({"label": label,
                                      "error": "%s: %s" % (type(exc).__name__, exc)})
                continue
            got = trimesh.load(str(p), process=False, force="mesh")
            m1, x1, m2, x2 = deviation(ref, got)
            vol = float(abs(got.volume) * 1e6)
            want = params.get("targetfacenum")
            rec = {"label": label, "filter": fname, "params": params,
                   "seconds": round(secs, 2), "target": want,
                   "faces": int(len(got.faces)),
                   "reached_target": (want is None or len(got.faces) <= want * 1.02),
                   "watertight": bool(got.is_watertight),
                   "euler": int(got.euler_number), "volume_cm3": vol,
                   "volume_error_pct": 100.0 * (vol - ref_vol) / ref_vol,
                   "ref_to_dec_mm": {"mean": m1, "max": x1},
                   "dec_to_ref_mm": {"mean": m2, "max": x2}}
            entry["runs"].append(rec)
            print("   %-22s %5.2fs  %8d faces%s  wt=%-5s euler=%-7d vol %+6.2f%%  "
                  "dev mean %.3f/%.3f max %.3f/%.3f mm"
                  % (label, secs, rec["faces"],
                     "" if rec["reached_target"] else " (MISSED TARGET %d)" % want,
                     rec["watertight"], rec["euler"], rec["volume_error_pct"],
                     m1, m2, x1, x2), flush=True)
        rows.append(entry)
        print(flush=True)
        (OUT / "pymeshlab.json").write_text(json.dumps(rows, indent=1))
    print("wrote %s" % (OUT / "pymeshlab.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
