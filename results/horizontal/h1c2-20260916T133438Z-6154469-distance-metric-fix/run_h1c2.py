#!/usr/bin/env python3
"""Run H1c-2 corrected surface distances over synthetic, YCB and LIBERO samples."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import trimesh

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mjcf_surfaces as MS

REPO = Path("<relay>/cwmj-horizontal")
sys.path.insert(0, str(REPO / "results/horizontal/h1c1-20260916T130518Z-28d5e5a-thin-wall-metrics"))
import thin_wall_metrics as TWM

H1C1 = Path("<relay>/embodied-data/scratch/h1c1-20260916T130518Z")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    W = Path(args.work); out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    ycb_base = Path("<relay>/embodied-data/derived/ycb/h1b1b-20260916T081919Z/mjcf")
    mjcfs = {
        "003_cracker_box": ycb_base / "003_cracker_box/ycb_003_cracker_box.xml",
        "024_bowl": ycb_base / "024_bowl/ycb_024_bowl.xml",
        "037_scissors": ycb_base / "037_scissors/ycb_037_scissors.xml",
        "025_mug": W / "h1a/mjcf/025_mug/ycb_025_mug.xml",
        "akita_promoted": W / "akita_promoted/akita_black_bowl.xml",
        "akita_libero_original": W / "akita_libero_original/akita_black_bowl.xml",
    }
    samples = {}
    for name, xml in mjcfs.items():
        s = MS.surfaces_from_mjcf(xml)
        samples[name] = {"visual": s["visual"], "parts": s["parts"], "source": str(xml),
                         "sha256": sha(xml), "nonmesh_collision": s["nonmesh_collision"]}
    synth_visual = trimesh.load(H1C1 / "synth/shell_1mm.obj", force="mesh", process=False)
    box_visual = trimesh.load(H1C1 / "synth/solid_box.obj", force="mesh", process=False)
    for name in ("good", "filled", "missing"):
        samples[name] = {"visual": synth_visual,
                         "parts": [trimesh.load(p, force="mesh", process=False)
                                   for p in sorted((H1C1 / "parts" / name).glob("part_*.obj"))],
                         "source": str(H1C1 / "parts" / name), "sha256": "", "nonmesh_collision": 0}
    for name in ("box_split2", "box_split8"):
        samples[name] = {"visual": box_visual,
                         "parts": [trimesh.load(p, force="mesh", process=False)
                                   for p in sorted((W / "parts" / name).glob("part_*.obj"))],
                         "source": str(W / "parts" / name), "sha256": "", "nonmesh_collision": 0}

    rows = []
    for name, s in samples.items():
        print("distance_v2", name, flush=True)
        try:
            d = MS.surface_distance_v2(s["visual"], s["parts"])
            row = {"sample": name, "source": s["source"], "sha256": s["sha256"],
                   "nonmesh_collision": s["nonmesh_collision"], **d}
        except Exception as exc:
            row = {"sample": name, "source": s["source"], "sha256": s["sha256"],
                   "error": f"{type(exc).__name__}: {exc}"}
        rows.append(row)

    old_rows = []
    for name in ("box_split2", "box_split8", "003_cracker_box"):
        try:
            d = TWM.surface_distance(samples[name]["visual"], samples[name]["parts"],
                                     n=20000, seed=0)
            old_rows.append({"sample": name, "old_c2v_p95_mm": d["collision_to_visual"]["p95_mm"]})
        except Exception as exc:
            old_rows.append({"sample": name, "error": f"{type(exc).__name__}: {exc}"})
    with (out / "distance_v2.csv").open("w", newline="") as fh:
        keys = sorted({k for r in rows for k in r})
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    with (out / "old_distance.csv").open("w", newline="") as fh:
        keys = sorted({k for r in old_rows for k in r})
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(old_rows)
    summary = {
        "parameters": {"n": 20000, "seed": 0, "tol_frac": 1e-4,
                       "union": "manifold3d batch_boolean Add",
                       "surface_method": "compiled geom_xmat/geom_xpos"},
        "mjcf": {k: {"path": v["source"], "sha256": v["sha256"]} for k, v in samples.items()},
        "distance_v2": rows, "old_distance": old_rows,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
