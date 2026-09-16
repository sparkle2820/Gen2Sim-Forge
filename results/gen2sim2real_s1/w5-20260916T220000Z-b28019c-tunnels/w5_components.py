"""What are the repaired meshes' Euler numbers actually made of?

Two rounds recorded the tunnels as unexamined. The generated mesh's repaired
Euler number is +486, and that number cannot describe a single closed surface:
for one connected closed surface e = 2 - 2g, so a positive e above 2 is
impossible. It can only mean MANY COMPONENTS -- e sums over them -- and a couple
of hundred stray closed shells is the obvious candidate. The benchmark's -112
has the opposite ambiguity: one surface of genus 57, or several components with
tunnels between them.

The distinction decides three separate things:

  printing   a floating blob prints as loose debris; a tunnel prints as a hole
  mass       the physics uses the volume of whatever is there, blobs included
  fidelity   blobs are pure voxelisation noise, tunnels may be real features

So the meshes are split into connected components and each one is measured:
volume, whether it is closed, and its own genus. A component carrying a
thousandth of the volume is noise whatever its topology.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh

SRC = {"benchmark": "/root/w5_phys/benchmark/canonical.obj",
       "generated": "/root/w5_phys/generated/canonical.obj"}
OUT = Path("/root/w5_components")


def genus(m: trimesh.Trimesh):
    """Genus of a closed component; None when the component is not closed."""
    if not m.is_watertight:
        return None
    return int((2 - m.euler_number) // 2)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for tag, path in SRC.items():
        m = trimesh.load(path, process=False, force="mesh")
        total_vol = float(abs(m.volume))
        print("=== %s: %d faces, watertight=%s, euler=%d, %.2f cm^3 ==="
              % (tag, len(m.faces), m.is_watertight, m.euler_number,
                 total_vol * 1e6), flush=True)

        parts = m.split(only_watertight=False)
        parts = sorted(parts, key=lambda p: abs(p.volume), reverse=True)
        print("    %d connected components" % len(parts), flush=True)

        recs = []
        for i, p in enumerate(parts):
            recs.append({"index": i, "faces": int(len(p.faces)),
                         "volume_cm3": float(abs(p.volume) * 1e6),
                         "volume_fraction": float(abs(p.volume) / total_vol)
                         if total_vol else 0.0,
                         "watertight": bool(p.is_watertight),
                         "euler": int(p.euler_number), "genus": genus(p),
                         "extents_mm": [float(v) * 1000
                                        for v in (p.bounds[1] - p.bounds[0])]})
        main_part = recs[0]
        rest_vol = sum(r["volume_cm3"] for r in recs[1:])
        print("    largest: %d faces, %.2f cm^3 (%.4f of total), watertight=%s, "
              "genus=%s" % (main_part["faces"], main_part["volume_cm3"],
                            main_part["volume_fraction"], main_part["watertight"],
                            main_part["genus"]), flush=True)
        print("    the other %d components hold %.4f cm^3 in total (%.3f%%)"
              % (len(recs) - 1, rest_vol, 100 * rest_vol / (total_vol * 1e6)),
              flush=True)
        if len(recs) > 1:
            big = [r for r in recs[1:] if r["volume_fraction"] > 1e-3]
            print("    of those, %d carry more than a thousandth of the volume"
                  % len(big), flush=True)
            sizes = [max(r["extents_mm"]) for r in recs[1:]]
            print("    stray component size: median %.2f mm, max %.2f mm"
                  % (float(np.median(sizes)), float(max(sizes))), flush=True)

        # what the object looks like once only the main component is kept
        keep = parts[0]
        print("    keeping only the largest: %d faces, watertight=%s, euler=%d, "
              "%.2f cm^3 (%.2f%% of the original volume)"
              % (len(keep.faces), keep.is_watertight, keep.euler_number,
                 abs(keep.volume) * 1e6,
                 100 * abs(keep.volume) / total_vol), flush=True)
        keep.export(OUT / ("%s_main.ply" % tag))

        rows.append({"tag": tag, "total_volume_cm3": total_vol * 1e6,
                     "faces": int(len(m.faces)), "euler": int(m.euler_number),
                     "components": len(recs),
                     "main": main_part,
                     "stray_volume_cm3": rest_vol,
                     "main_only": {"faces": int(len(keep.faces)),
                                   "watertight": bool(keep.is_watertight),
                                   "euler": int(keep.euler_number),
                                   "genus": genus(keep),
                                   "volume_cm3": float(abs(keep.volume) * 1e6)},
                     "all_components": recs[:200]})
        print(flush=True)
        (OUT / "components.json").write_text(json.dumps(rows, indent=1))
    print("wrote %s" % (OUT / "components.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
