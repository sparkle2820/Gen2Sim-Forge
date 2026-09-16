"""The decimation step W5's physicalisation skipped, and what it costs.

`fast_simplification` was missing and PyPI is unreachable from the box, so the
step was skipped and CoACD ate 284k-410k faces directly. The Tsinghua mirror is
reachable, so the package is now installed -- but switching a step on without
measuring it just moves the unknown. Three things have to hold before decimation
belongs in the pipeline:

  watertight survives   the repair exists to close the surface; a decimator that
                        reopens it undoes the step before it
  geometry survives     W5's error budget puts generation at 0.7-2.2 mm and the
                        watertight repair at ~0.3 mm; a decimation that costs
                        more than the repair would become the new dominant term
  CoACD is not worse    the only reason to decimate here is CoACD's input cost,
                        so if the hulls change the saving is not free

Measured on both arms at four targets, against the undecimated repaired mesh as
the reference. Distances are nearest-vertex KD-tree, i.e. an upper bound.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

PHYS = Path("/root/w5_phys/physicalize.json")
OUT = Path("/root/w5_decimate")
TARGETS = (200_000, 60_000, 20_000, 5_000)
N = 30_000


def deviation(ref: trimesh.Trimesh, other: trimesh.Trimesh) -> dict:
    tr, to = cKDTree(np.asarray(ref.vertices)), cKDTree(np.asarray(other.vertices))
    pr = np.asarray(trimesh.sample.sample_surface(ref, N, seed=0)[0])
    po = np.asarray(trimesh.sample.sample_surface(other, N, seed=0)[0])
    d1, _ = to.query(pr)
    d2, _ = tr.query(po)
    return {"ref_to_dec_mm": {"mean": float(d1.mean() * 1000),
                             "p99": float(np.percentile(d1, 99) * 1000),
                             "max": float(d1.max() * 1000)},
            "dec_to_ref_mm": {"mean": float(d2.mean() * 1000),
                              "p99": float(np.percentile(d2, 99) * 1000),
                              "max": float(d2.max() * 1000)}}


def coacd(mesh_path: Path, out_root: Path) -> dict:
    cmd = [sys.executable,
           "/root/a07_testrepo/pipeline/assets/coacd_asset_pipeline.py",
           "--input", str(mesh_path), "--output-root", str(out_root),
           "--threshold", "0.02", "--real-metric", "--no-merge"]
    t = time.perf_counter()
    res = subprocess.run(cmd, capture_output=True, text=True)
    secs = time.perf_counter() - t
    if res.returncode != 0:
        return {"error": (res.stderr or res.stdout)[-300:], "seconds": round(secs, 1)}
    hulls = sorted(out_root.rglob("part_*.obj"))
    vol = 0.0
    for h in hulls:
        vol += abs(trimesh.load(h, process=False, force="mesh").volume)
    return {"seconds": round(secs, 1), "hulls": len(hulls),
            "hull_volume_cm3": float(vol * 1e6)}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for rec in json.loads(PHYS.read_text()):
        tag = rec["tag"]
        ref = trimesh.load(rec["visual"], process=False, force="mesh")
        ref_vol = float(abs(ref.volume) * 1e6)
        print("=== %s: reference %d faces, watertight=%s, %.2f cm^3 ==="
              % (tag, len(ref.faces), ref.is_watertight, ref_vol), flush=True)
        base = coacd(Path(rec["visual"]), OUT / tag / "coacd_full")
        print("    no decimation      %7d faces  coacd %s hulls in %s s"
              % (len(ref.faces), base.get("hulls"), base.get("seconds")), flush=True)
        entry = {"tag": tag, "reference_faces": int(len(ref.faces)),
                 "reference_volume_cm3": ref_vol, "reference_coacd": base,
                 "targets": []}
        for tgt in TARGETS:
            if tgt >= len(ref.faces):
                continue
            t = time.perf_counter()
            dec = ref.simplify_quadric_decimation(face_count=tgt)
            secs = time.perf_counter() - t
            p = OUT / tag / ("dec_%d.obj" % tgt)
            p.parent.mkdir(parents=True, exist_ok=True)
            dec.export(p)
            dev = deviation(ref, dec)
            ca = coacd(p, OUT / tag / ("coacd_%d" % tgt))
            row = {"target": tgt, "seconds": round(secs, 2),
                   "faces": int(len(dec.faces)),
                   "watertight": bool(dec.is_watertight),
                   "euler": int(dec.euler_number),
                   "volume_cm3": float(abs(dec.volume) * 1e6),
                   "volume_error_pct": 100.0 * (abs(dec.volume) * 1e6 - ref_vol) / ref_vol,
                   **dev, "coacd": ca}
            entry["targets"].append(row)
            print("    -> %6d  %5.2fs  %7d faces  wt=%-5s  vol %+6.2f%%  "
                  "dev mean %.3f/%.3f mm  max %.3f/%.3f mm  coacd %s hulls in %s s"
                  % (tgt, secs, row["faces"], row["watertight"],
                     row["volume_error_pct"],
                     dev["ref_to_dec_mm"]["mean"], dev["dec_to_ref_mm"]["mean"],
                     dev["ref_to_dec_mm"]["max"], dev["dec_to_ref_mm"]["max"],
                     ca.get("hulls"), ca.get("seconds")), flush=True)
        rows.append(entry)
        print(flush=True)
        (OUT / "decimate.json").write_text(json.dumps(rows, indent=1))
    print("wrote %s" % (OUT / "decimate.json"))
    print("dev is reference->decimated / decimated->reference, mm at the object's "
          "real scale")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
