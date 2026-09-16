"""How far is the generated can from the benchmark one, once they are aligned?

W5 step 1 could only compare proportions: the generated meshes come out of
TRELLIS.2 normalised into a unit box with an arbitrary pose, so there was no
frame in which to measure a distance. This finds that frame.

`trimesh.registration.mesh_other` searches principal-axis alignments (it tries
the sign and axis permutations, which a bare PCA fit gets wrong half the time)
and then refines with ICP, solving for scale as well as pose. The recovered
SCALE is itself a result: it is the metric calibration the plan otherwise
proposes to take from the LIBERO bounding box, so the two can be checked against
each other.

⚠️ The can is nearly a surface of revolution, so rotation about its own axis is
unconstrained by geometry. That is harmless for a distance measurement -- every
such rotation gives the same surface -- but it means this alignment says nothing
about whether the LABEL ended up in the right place. Appearance is a separate
question from this one.

Distances are measured both ways because they catch different errors: benchmark
to generated finds detail the generator missed, generated to benchmark finds
detail it invented. Reported in mm at the benchmark's own scale.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

GT = Path("/root/openvla-oft/LIBERO/libero/libero/assets/stable_hope_objects/"
          "tomato_sauce/textured.obj")
#: `tomato_sauce.xml` loads the visual mesh with scale="0.01 0.01 0.01", so the
#: OBJ's native units are centimetres-of-a-sort, not metres.  Reading the raw
#: bounds as metres made the benchmark can 6.6 x 8.3 x 7.0 METRES.
MJCF_SCALE = 0.01
GEN = Path("/root/w5_gen")
N = 30_000


def biggest(p):
    sc = trimesh.load(str(p), process=False)
    g = list(sc.geometry.values()) if isinstance(sc, trimesh.Scene) else [sc]
    m = max((x for x in g if isinstance(x, trimesh.Trimesh)), key=lambda x: len(x.faces))
    m = m.copy()
    m.merge_vertices()
    return m


def main() -> int:
    gt = biggest(GT)
    gt_ext = (gt.bounds[1] - gt.bounds[0]) * MJCF_SCALE
    print("benchmark: %d faces, extents %s mm"
          % (len(gt.faces), [round(float(v) * 1000, 1) for v in gt_ext]), flush=True)
    tree_gt = cKDTree(np.asarray(gt.vertices))
    p_gt = np.asarray(trimesh.sample.sample_surface(gt, N, seed=0)[0])

    rows = []
    for p in sorted(GEN.glob("tomato_sauce_seed*.glb")):
        gen = biggest(p)
        t0 = time.perf_counter()
        # mesh_other aligns `gen` ONTO `gt`, solving for scale
        matrix, cost = trimesh.registration.mesh_other(
            gen, gt, samples=2000, scale=True, icp_first=10, icp_final=50)
        secs = time.perf_counter() - t0
        aligned = gen.copy()
        aligned.apply_transform(matrix)
        det = float(np.linalg.det(matrix[:3, :3]))
        # a NEGATIVE determinant means the alignment mirrored the mesh.  On a
        # near-surface-of-revolution ICP accepts a mirror happily -- the
        # geometry barely changes -- but a mirrored asset is the wrong object:
        # its label reads backwards and a chiral feature ends up on the wrong
        # side.  seed 43 came back reflected and the first version of this
        # script turned that into a silent NaN.
        reflected = det < 0
        scale = float(abs(det) ** (1.0 / 3.0))

        tree_a = cKDTree(np.asarray(aligned.vertices))
        p_a = np.asarray(trimesh.sample.sample_surface(aligned, N, seed=0)[0])
        d_gt2gen, _ = tree_a.query(p_gt)      # benchmark surface -> generated
        d_gen2gt, _ = tree_gt.query(p_a)      # generated surface -> benchmark
        d_gt2gen = d_gt2gen * MJCF_SCALE
        d_gen2gt = d_gen2gt * MJCF_SCALE
        ext = (aligned.bounds[1] - aligned.bounds[0]) * MJCF_SCALE

        rec = {"file": p.stem, "align_s": round(secs, 1), "icp_cost": float(cost),
               "recovered_scale": scale, "reflected": bool(reflected),
               "metres_per_unit_box": scale * MJCF_SCALE,
               "aligned_extents_mm": [float(v) * 1000 for v in ext],
               "benchmark_extents_mm": [float(v) * 1000 for v in gt_ext],
               "bench_to_gen_mm": {"mean": float(d_gt2gen.mean() * 1000),
                                   "p95": float(np.percentile(d_gt2gen, 95) * 1000),
                                   "p99": float(np.percentile(d_gt2gen, 99) * 1000),
                                   "max": float(d_gt2gen.max() * 1000)},
               "gen_to_bench_mm": {"mean": float(d_gen2gt.mean() * 1000),
                                   "p95": float(np.percentile(d_gen2gt, 95) * 1000),
                                   "p99": float(np.percentile(d_gen2gt, 99) * 1000),
                                   "max": float(d_gen2gt.max() * 1000)},
               "method": "trimesh.registration.mesh_other + nearest-vertex KD-tree; "
                         "distances are an upper bound on surface distance"}
        rows.append(rec)
        print("%-22s %5.1fs  scale=%.4f%s  aligned extents %s mm\n"
              "    bench->gen mean %.2f p95 %.2f p99 %.2f max %.2f mm\n"
              "    gen->bench mean %.2f p95 %.2f p99 %.2f max %.2f mm"
              % (p.stem, secs, scale, "  REFLECTED" if reflected else "",
                 [round(float(v) * 1000, 1) for v in ext],
                 rec["bench_to_gen_mm"]["mean"], rec["bench_to_gen_mm"]["p95"],
                 rec["bench_to_gen_mm"]["p99"], rec["bench_to_gen_mm"]["max"],
                 rec["gen_to_bench_mm"]["mean"], rec["gen_to_bench_mm"]["p95"],
                 rec["gen_to_bench_mm"]["p99"], rec["gen_to_bench_mm"]["max"]),
              flush=True)
        Path(GEN / "register.json").write_text(json.dumps(rows, indent=1))
    print("\nwrote %s" % (GEN / "register.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
