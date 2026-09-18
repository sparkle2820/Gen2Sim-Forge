"""Is `collision_hash` stable across repeated CoACD runs, under v1 and under v2?

The horizontal track's H1r left an open question (`h1r.../report.md` 待裁决 1):
`024_bowl` produced three different `collision_hash` values over six runs with
`params_sha` identical in all six and `parts` = 42 in all six, while
`003_cracker_box` produced one value over the same six runs.  Identity hashes are
the vertical line's to own, so the question lands here.

The part that matters for us: the vertical line shipped `COLLISION_HASH_VERSION = 2`
on 2026-09-17, which adds a term over the CONCATENATED vertices of every part.  That
term is strictly more sensitive to how the parts sit relative to one another, so if
CoACD wobbles at all, v2 can only wobble at least as much -- and `003_cracker_box`,
which was stable under v1, is the case that would show a regression.

This reads the archived per-run CoACD outputs and recomputes both versions on the
same bytes.  Nothing is re-run, so CoACD's own variability is not re-rolled: the
comparison is between two hash definitions over one fixed set of run outputs.
"""
from __future__ import annotations

import glob
import hashlib
import os
import sys

import numpy as np

REPO = "/root/a07_testrepo"
for sub in ("assets", "appearance", "meta", "env"):
    sys.path.insert(0, REPO + "/pipeline/" + sub)
from asset_registry import _as_vertices, collision_hash, geometry_hash  # noqa: E402

ROOT = "/root/embodied-data/scratch/h1r-lxc-runs"


def v1(paths):
    """v1: sha256 of the sorted per-part geometry_hash values, joined by '|'."""
    parts = sorted(geometry_hash(p) for p in paths)
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]


def parts_of(run_dir):
    hits = sorted(glob.glob(run_dir + "/**/part_*.obj", recursive=True))
    if not hits:
        hits = sorted(p for p in glob.glob(run_dir + "/**/*.obj", recursive=True)
                      if "part" in os.path.basename(p))
    return hits


def main() -> int:
    for obj in sorted(os.listdir(ROOT)):
        runs = sorted(d for d in os.listdir(os.path.join(ROOT, obj))
                      if os.path.isdir(os.path.join(ROOT, obj, d)))
        print("=== %s: runs %s" % (obj, runs), flush=True)
        rows = []
        for r in runs:
            p = parts_of(os.path.join(ROOT, obj, r))
            if not p:
                print("   %-4s no part files found" % r, flush=True)
                continue
            a, b = v1(p), collision_hash(p)
            # how far apart are the runs geometrically, in the assembly's own units
            verts = np.concatenate([_as_vertices(x) for x in p])
            rows.append((r, len(p), a, b, verts.shape[0],
                         float(np.linalg.norm(verts.max(0) - verts.min(0)))))
            print("   %-4s %3d parts  v1 %s  v2 %s  (%d verts, bbox diag %.6f)"
                  % (r, len(p), a, b, verts.shape[0], rows[-1][5]), flush=True)
        if len(rows) >= 2:
            n1 = len({r[2] for r in rows})
            n2 = len({r[3] for r in rows})
            print("   -> distinct keys over %d runs: v1 %d, v2 %d   %s"
                  % (len(rows), n1, n2,
                     "v2 NO WORSE" if n2 <= n1 else "v2 IS LESS STABLE"), flush=True)
        print(flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
