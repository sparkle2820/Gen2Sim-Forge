"""Do the Hunyuan3D meshes need the voxel repair at all?

They arrive at Euler 4 / -3 / 6 -- sphere topology with a handful of boundary edges --
and the 1/256 voxel remesh turns two of the three into Euler -708 / -591, i.e. it
DRILLS HUNDREDS OF TUNNELS into meshes that were already nearly closed.  That step was
designed for TRELLIS.2 output (Euler 4127-6238), where there is no alternative.

If a plain hole fill closes these instead, the whole pitch sensitivity goes away: no
1/64-vs-1/384 choice, and no 20% swing in the volume that the asset's mass is computed
from.  This measures that, and measures what the fill costs in volume, since a fill
that closes the mesh by inventing geometry is not free either.

Compared against the same treatment applied to the TRELLIS.2 meshes, so the claim is
"this generator does not need the repair", not "hole filling is better".
"""
from __future__ import annotations

import glob
import json

import numpy as np
import trimesh

ARMS = {
    "benchmark": ["/root/openvla-oft/LIBERO/libero/libero/assets/stable_hope_objects/"
                  "tomato_sauce/textured.obj"],
    "trellis2": sorted(glob.glob("/root/w5_gen/tomato_sauce_seed*.glb")),
    "hunyuan3d": sorted(glob.glob("/root/hy3d_gen/tomato_sauce_seed*.glb")),
}
SCALES = {  # metres per unit box, from each generator's own ICP registration
    "/root/w5_gen/tomato_sauce_seed42.glb": 0.08956690707008841,
    "/root/w5_gen/tomato_sauce_seed43.glb": 0.08757588429260091,
    "/root/w5_gen/tomato_sauce_seed44.glb": 0.08923809080892507,
    "/root/hy3d_gen/tomato_sauce_seed42.glb": 0.048273348711362976,
    "/root/hy3d_gen/tomato_sauce_seed43.glb": 0.0465878094682901,
    "/root/hy3d_gen/tomato_sauce_seed44.glb": 0.04772791846578998,
}


def biggest(p):
    sc = trimesh.load(p, process=False)
    g = list(sc.geometry.values()) if isinstance(sc, trimesh.Scene) else [sc]
    m = max((x for x in g if isinstance(x, trimesh.Trimesh)), key=lambda x: len(x.faces))
    m = m.copy()
    m.merge_vertices()
    return m


def main() -> int:
    out = []
    for family, paths in ARMS.items():
        for p in paths:
            m = biggest(p)
            m.apply_scale(SCALES.get(p, 0.01))
            before = {"watertight": bool(m.is_watertight), "euler": int(m.euler_number),
                      "faces": int(len(m.faces)),
                      "volume_cm3": float(abs(m.volume) * 1e6)}
            f = m.copy()
            trimesh.repair.fill_holes(f)
            trimesh.repair.fix_normals(f)
            after = {"watertight": bool(f.is_watertight), "euler": int(f.euler_number),
                     "faces": int(len(f.faces)),
                     "volume_cm3": float(abs(f.volume) * 1e6)}
            dv = (after["volume_cm3"] - before["volume_cm3"])
            rec = {"family": family, "path": p, "before": before, "after": after,
                   "delta_volume_cm3": dv}
            out.append(rec)
            print("%-10s %-42s  euler %7d -> %7d  wt %-5s -> %-5s  vol %7.2f -> %7.2f cm^3 (%+.2f)"
                  % (family, p.rsplit("/", 1)[1], before["euler"], after["euler"],
                     before["watertight"], after["watertight"],
                     before["volume_cm3"], after["volume_cm3"], dv), flush=True)
    json.dump(out, open("/root/hy3d_gen/fill_holes.json", "w"), indent=1)
    for fam in ARMS:
        rows = [r for r in out if r["family"] == fam and r["after"]["watertight"]]
        all_rows = [r for r in out if r["family"] == fam]
        print("\n%-10s hole-fill closes %d of %d" % (fam, len(rows), len(all_rows)))
        if len(rows) >= 2:
            v = np.array([r["after"]["volume_cm3"] for r in rows])
            print("           closed volumes %s cm^3, spread %.2f (%.1f%% of mean)"
                  % ([round(x, 2) for x in v], v.max() - v.min(),
                     100 * (v.max() - v.min()) / v.mean()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
