#!/usr/bin/env python3
"""How much of source B's geometry do we already own from source A?

`docs/14` ranks asset sources by new geometry per unit integration cost. That
ranking needs an overlap number, and the way it has been produced up to now is
by reading papers -- "ManiSkill's scenes come from RoboCasa, therefore it is a
re-skin". That reasoning is coarse in a way that matters: a source can be 80%
duplicate and 20% genuinely new, and a whole-source verdict throws the 20% away.

This measures it per mesh instead.

## Reading the output

Verdicts come from `asset_registry.classify_match`, which is three-way on
purpose. Do not collapse them:

    SAME         already own it -- skip
    UNCERTAIN    descriptor cannot separate; a human decides
    UNDECIDABLE  mesh too coarse (<~330 verts) for the descriptor to say anything
    (absent)     new geometry -- collect

⚠️ **UNCERTAIN and UNDECIDABLE are not "probably duplicates".** Rounding them
into the duplicate bucket is how you discard new geometry; rounding them into
the new bucket is how you re-import what you have. They are a work queue.

⚠️ Collision meshes (`*_col.obj`, `*_collision.obj`) are excluded by default.
They are derived artifacts -- one visual mesh has many valid decompositions --
so counting them inflates both sides and answers a question nobody asked.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _modpath import setup as _modpath_setup; _modpath_setup()
from asset_registry import (  # noqa: E402
    _load_vertices, classify_match, geometry_descriptor,
)

COLLISION_MARKERS = ("_col.obj", "_collision.obj", "_col.stl", "-col.obj")


def load_source(pattern: str, skip_collision: bool = True) -> dict:
    """{path: (descriptor, n_vertices)} for every readable mesh."""
    out, failed = {}, []
    for p in sorted(glob.glob(pattern, recursive=True)):
        if skip_collision and p.lower().endswith(COLLISION_MARKERS):
            continue
        try:
            v = _load_vertices(p)
            out[p] = (geometry_descriptor(v), len(v))
        except Exception as exc:                                   # noqa: BLE001
            failed.append((p, f"{type(exc).__name__}: {exc}"))
    return {"meshes": out, "failed": failed}


def overlap(a: dict, b: dict) -> dict:
    """For each mesh in B, its nearest neighbour in A and the verdict."""
    rows = []
    a_items = list(a["meshes"].items())
    if not a_items:
        raise ValueError("source A has no readable meshes")
    A = np.stack([d for _, (d, _) in a_items])
    for pb, (db, nb) in b["meshes"].items():
        dist = np.abs(A - db).max(axis=1)
        i = int(dist.argmin())
        pa, (_, na) = a_items[i]
        rows.append({
            "b": os.path.basename(pb),
            "a": os.path.basename(pa),
            "distance": float(dist[i]),
            "n_b": nb, "n_a": na,
            "verdict": classify_match(float(dist[i]), na, nb),
        })
    rows.sort(key=lambda r: r["distance"])
    counts = Counter(r["verdict"] for r in rows)
    # NEW is the absence of a verdict, so name it rather than leaving a hole
    counts["NEW"] = sum(1 for r in rows if r["verdict"] == "DISTINCT")
    del counts["DISTINCT"]
    return {
        "n_a": len(a["meshes"]), "n_b": len(b["meshes"]),
        "verdicts": dict(counts),
        "rows": rows,
        "unreadable_a": len(a["failed"]), "unreadable_b": len(b["failed"]),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--own", required=True, help="glob for what we already have")
    ap.add_argument("--candidate", required=True, help="glob for the source being considered")
    ap.add_argument("--include-collision", action="store_true")
    ap.add_argument("--show", type=int, default=15, help="closest N pairs to print")
    ap.add_argument("--json", help="write the full result here")
    a = ap.parse_args()

    own = load_source(a.own, not a.include_collision)
    cand = load_source(a.candidate, not a.include_collision)
    r = overlap(own, cand)

    print(f"已有 {r['n_a']} 个网格 / 候选 {r['n_b']} 个网格"
          f"（不可读 {r['unreadable_a']} / {r['unreadable_b']}）")
    for k in ("SAME", "UNCERTAIN", "UNDECIDABLE", "NEW"):
        n = r["verdicts"].get(k, 0)
        print(f"  {k:12s} {n:4d}  ({100.0 * n / max(r['n_b'], 1):5.1f}%)")
    print(f"\n最近的 {a.show} 对：")
    for row in r["rows"][:a.show]:
        print(f"  {row['distance']:.4f}  {row['verdict']:12s} "
              f"{row['b']:34s} <- {row['a']}")
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(r, fh, indent=2)
        print(f"\n完整结果写入 {a.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
