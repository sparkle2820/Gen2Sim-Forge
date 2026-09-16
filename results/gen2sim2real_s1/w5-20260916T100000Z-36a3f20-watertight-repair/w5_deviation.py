"""How far does the voxel repair move the surface? (KD-tree approximation)

`trimesh.proximity.ProximityQuery` on the 964k-face original ran 22 minutes
without completing a single direction -- no rtree acceleration in this build, so
it degrades to brute force. The distances here are instead nearest-VERTEX
distances via a KD-tree.

⚠️ That is an approximation, and it is biased one way: a point's nearest vertex
is never closer than the nearest point of the surface, so these numbers are an
UPPER bound on the true surface deviation. Both meshes are densely sampled
(696k vertices on the original, 15k-1.1M on the repaired), so the bias is on the
order of the edge length, but it is a bound, not a measurement.
"""
import json
import numpy as np
import trimesh
from pathlib import Path
from scipy.spatial import cKDTree

SRC = Path("/root/w5_trellis")
sc = trimesh.load(str(SRC / "sample_512.glb"), process=False)
g = list(sc.geometry.values()) if isinstance(sc, trimesh.Scene) else [sc]
orig = max((x for x in g if isinstance(x, trimesh.Trimesh)), key=lambda x: len(x.faces))
N = 20000
tree_o = cKDTree(np.asarray(orig.vertices))
po = np.asarray(trimesh.sample.sample_surface(orig, N, seed=0)[0])
print("original: %d verts %d faces" % (len(orig.vertices), len(orig.faces)), flush=True)

out = []
for d in (64, 128, 256, 384):
    p = SRC / ("repaired_512_%d.ply" % d)
    if not p.exists():
        continue
    rep = trimesh.load(str(p), process=False)
    tree_r = cKDTree(np.asarray(rep.vertices))
    pr = np.asarray(trimesh.sample.sample_surface(rep, N, seed=0)[0])
    d1, _ = tree_r.query(po)      # original surface -> repaired vertices
    d2, _ = tree_o.query(pr)      # repaired surface -> original vertices
    rec = {"pitch": "1/%d" % d, "faces": int(len(rep.faces)),
           "vertices": int(len(rep.vertices)),
           "watertight": bool(rep.is_watertight), "euler": int(rep.euler_number),
           "volume_unitbox": float(abs(rep.volume)),
           "orig_to_rep_mm": {"mean": float(d1.mean()*1000),
                              "p99": float(np.percentile(d1,99)*1000),
                              "max": float(d1.max()*1000)},
           "rep_to_orig_mm": {"mean": float(d2.mean()*1000),
                              "p99": float(np.percentile(d2,99)*1000),
                              "max": float(d2.max()*1000)},
           "method": "nearest-vertex KD-tree; upper bound on surface distance"}
    out.append(rec)
    print("1/%-4d %8d faces  vol %.5f (unit box)  orig->rep mean %.2f p99 %.2f max %.2f | "
          "rep->orig mean %.2f p99 %.2f max %.2f  (mm of the unit box)"
          % (d, rec["faces"], rec["volume_unitbox"],
             rec["orig_to_rep_mm"]["mean"], rec["orig_to_rep_mm"]["p99"], rec["orig_to_rep_mm"]["max"],
             rec["rep_to_orig_mm"]["mean"], rec["rep_to_orig_mm"]["p99"], rec["rep_to_orig_mm"]["max"]),
          flush=True)
(SRC / "voxel_deviation.json").write_text(json.dumps(out, indent=1))
print("\nwrote", SRC / "voxel_deviation.json")
print("a 150 mm tomato-sauce box scales these by 0.15")
