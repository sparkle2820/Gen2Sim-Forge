"""Is CoACD's run-to-run wobble caused by thread scheduling?

`024_bowl` has produced four distinct `collision_hash` values across seven recorded
runs that all share `params_sha256 = 19a39953...` (seed 0 included).  The Python API
exposes no thread knob, so the only lever is OpenMP's own.  This runs the identical
call twice under `OMP_NUM_THREADS=1` and twice under the default, in one session on
one machine, and compares the produced parts.

If the single-threaded pair agrees and the default pair does not, the wobble is
scheduling and pinning threads makes the decomposition reproducible.  If both pairs
disagree, it is not scheduling and the identity has to come from the stored artefact
rather than from re-running the recipe.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time

# OMP must be set before the extension loads
os.environ.setdefault("OMP_NUM_THREADS", sys.argv[1] if len(sys.argv) > 1 else "1")

import coacd  # noqa: E402
import numpy as np  # noqa: E402
import trimesh  # noqa: E402

REPO = "/root/a07_testrepo"
for sub in ("assets", "appearance", "meta", "env"):
    sys.path.insert(0, REPO + "/pipeline/" + sub)
from asset_registry import geometry_hash  # noqa: E402

#: copied verbatim from the horizontal track's own ledger for this object,
#: `.../h1a2-20260918T042816Z/thin/coacd/024_bowl/t0.05/index.json` -> parameters
#: (53 parts, 88.2 s there).  The heavier MCTS search is the point: it is where
#: thread scheduling has room to change the answer.
PARAMS = dict(threshold=0.05, preprocess_mode="auto", preprocess_resolution=50,
              resolution=2000, mcts_nodes=40, mcts_iterations=250, mcts_max_depth=5,
              pca=True, merge=True, decimate=False, max_ch_vertex=256,
              max_convex_hull=150, extrude=False, extrude_margin=0.01,
              apx_mode="ch", seed=0, real_metric=False)


def v1(part_meshes):
    return hashlib.sha256("|".join(sorted(geometry_hash(m.vertices)
                                          for m in part_meshes)).encode()).hexdigest()[:16]


def v2(part_meshes):
    parts = sorted(geometry_hash(m.vertices) for m in part_meshes)
    assembly = geometry_hash(np.concatenate([m.vertices for m in part_meshes]))
    return hashlib.sha256("|".join(["v2", *parts, assembly]).encode()).hexdigest()[:16]


#: the horizontal track's own extracted YCB input for this object
SRC = ("/root/embodied-data/derived/ycb/h1b2-20260916T160041Z/extracted/"
       "024_bowl/024_bowl/google_16k/textured.obj")


def main() -> int:
    src = sys.argv[2] if len(sys.argv) > 2 else SRC
    mesh = trimesh.load(src, force="mesh", process=False)
    print("OMP_NUM_THREADS=%s  source=%s  %d verts %d faces"
          % (os.environ["OMP_NUM_THREADS"], src, len(mesh.vertices), len(mesh.faces)),
          flush=True)
    cm = coacd.Mesh(np.asarray(mesh.vertices, dtype=np.float64),
                    np.asarray(mesh.faces, dtype=np.int32))
    out = []
    for run in (1, 2):
        t = time.perf_counter()
        parts = coacd.run_coacd(cm, **PARAMS)
        secs = time.perf_counter() - t
        ms = [trimesh.Trimesh(vertices=np.asarray(v, dtype=np.float64),
                              faces=np.asarray(f, dtype=np.int64), process=False)
              for v, f in parts]
        # raw bytes of the produced coordinates, before any descriptor quantisation
        raw = hashlib.sha256(b"".join(np.ascontiguousarray(m.vertices).tobytes()
                                      for m in ms)).hexdigest()[:16]
        rec = {"run": run, "secs": round(secs, 1), "parts": len(ms),
               "verts": int(sum(len(m.vertices) for m in ms)),
               "v1": v1(ms), "v2": v2(ms), "raw_vertex_sha": raw}
        out.append(rec)
        print("  run %d  %5.1fs  %3d parts  %6d verts  v1 %s  v2 %s  raw %s"
              % (run, rec["secs"], rec["parts"], rec["verts"], rec["v1"], rec["v2"],
                 raw), flush=True)
    same_raw = out[0]["raw_vertex_sha"] == out[1]["raw_vertex_sha"]
    print("  -> identical produced coordinates: %s | v1 same: %s | v2 same: %s"
          % (same_raw, out[0]["v1"] == out[1]["v1"], out[0]["v2"] == out[1]["v2"]),
          flush=True)
    print(json.dumps({"omp": os.environ["OMP_NUM_THREADS"], "runs": out}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
