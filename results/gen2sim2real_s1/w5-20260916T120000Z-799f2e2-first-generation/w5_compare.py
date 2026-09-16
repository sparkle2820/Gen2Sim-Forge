"""Did the generator get the can's proportions right?

Using LIBERO's own asset as the input means there is a ground truth, but the
generated mesh comes out normalised into a unit box with no metric scale and an
arbitrary pose, so a distance comparison needs an alignment step first. The
PROPORTIONS do not: sorted extent ratios are invariant to scale and to the
90-degree pose flips that dominate the difference here.

For a cylinder those ratios are exactly what a parallel gripper cares about --
diameter against height decides whether a grasp fits and where it must sit.
Reported alongside the topology, because a mesh that is the right shape and not
closed still fails the printing gate.
"""
import json
from pathlib import Path

import numpy as np
import trimesh

GT = Path("/root/openvla-oft/LIBERO/libero/libero/assets/stable_hope_objects/"
          "tomato_sauce/textured.obj")
GEN = Path("/root/w5_gen")


def biggest(p):
    sc = trimesh.load(str(p), process=False)
    g = list(sc.geometry.values()) if isinstance(sc, trimesh.Scene) else [sc]
    return max((x for x in g if isinstance(x, trimesh.Trimesh)),
               key=lambda x: len(x.faces))


def report(name, m):
    ext = np.sort(m.bounds[1] - m.bounds[0])[::-1]
    ratios = ext / ext[0]
    return {"name": name, "vertices": int(len(m.vertices)),
            "faces": int(len(m.faces)), "watertight": bool(m.is_watertight),
            "euler": int(m.euler_number),
            "extents_sorted": [float(v) for v in ext],
            "ratios": [float(v) for v in ratios]}


def main():
    gt = biggest(GT)
    rows = [report("libero_tomato_sauce (ground truth)", gt)]
    for p in sorted(GEN.glob("tomato_sauce_seed*.glb")):
        rows.append(report(p.stem, biggest(p)))
    print("%-38s %9s %9s %-10s %8s   ratios (sorted extents, largest = 1)"
          % ("mesh", "verts", "faces", "watertight", "euler"))
    for r in rows:
        print("%-38s %9d %9d %-10s %8d   %.3f / %.3f / %.3f"
              % (r["name"], r["vertices"], r["faces"], r["watertight"],
                 r["euler"], *r["ratios"]), flush=True)
    g = rows[0]["ratios"]
    print("\nratio error against the benchmark:")
    for r in rows[1:]:
        err = [100 * (a - b) / b for a, b in zip(r["ratios"], g)]
        print("  %-30s %+6.2f%% / %+6.2f%% / %+6.2f%%" % (r["name"], *err))
    Path("/root/w5_gen/compare.json").write_text(json.dumps(rows, indent=1))
    print("\nwrote /root/w5_gen/compare.json")
    print("⚠️ proportions only: the generated meshes carry no metric scale and")
    print("   are not pose-aligned, so this says nothing about surface distance.")


if __name__ == "__main__":
    main()
