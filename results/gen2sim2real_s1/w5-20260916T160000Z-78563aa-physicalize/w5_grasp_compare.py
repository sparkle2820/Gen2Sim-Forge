"""The generated can and the benchmark can, on the same physics gates.

Both went through the identical S2 pipeline (merge, metric scale, voxel repair
at 1/256 SOLID, CoACD at threshold 0.02 / no-merge, mass from the repaired
volume at LIBERO's own density). Whatever differs in the verdicts below is the
asset, not the process -- which is the whole reason the benchmark arm was
re-physicalised instead of being taken from its shipped package.

The harness is `pipeline/env/grasp_harness.py` as repaired in W4e/W4f: the hand
actually rotates, `wide_gap` is a real control, and the centre of mass goes where
the inertial says. Numbers from it are NOT comparable to any n/18 recorded before
that.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import trimesh

sys.path.insert(0, "/root/a07_testrepo/pipeline/env")
import grasp_harness as H  # noqa: E402

PHYS = Path("/root/w5_phys/physicalize.json")


def main() -> int:
    rows = json.loads(PHYS.read_text())
    out = []
    for rec in rows:
        tag = rec["tag"]
        mesh = trimesh.load(rec["visual"], process=False, force="mesh")
        inertial = {"com": rec["inertial"]["com"],
                    "mass_kg": rec["inertial"]["mass_kg"],
                    "inertia_diag": rec["inertial"]["inertia_diag"]}
        print("=== %s: %d hulls, %.4f kg, extents %s mm ==="
              % (tag, len(rec["hulls"]), inertial["mass_kg"],
                 [round(v, 1) for v in rec["extents_mm"]]), flush=True)
        res = H.sweep(rec["visual"], rec["hulls"], mesh, inertial, condim=3)
        print("    %d/%d poses hold   verdict=%s"
              % (res["poses_passed"], res["poses_total"], res["verdict"]), flush=True)
        print(H.grid_string(res), flush=True)
        for name, r in res["negatives"].items():
            print("     %-13s %-5s grip=%d end=%d"
                  % (name, r["verdict"], r.get("contacts_at_close", -1),
                     r.get("contacts_at_end", -1)), flush=True)
        cav = H.cavity_check(rec["hulls"], mesh)
        print("     cavity: %s  %s" % (cav["verdict"], cav.get("reason", "")[:70]),
              flush=True)
        out.append({"tag": tag, "hulls": len(rec["hulls"]),
                    "mass_kg": inertial["mass_kg"],
                    "poses_passed": res["poses_passed"],
                    "poses_total": res["poses_total"],
                    "verdict": res["verdict"], "grid": H.grid_string(res),
                    "negatives": {k: v["verdict"] for k, v in res["negatives"].items()},
                    "non_discriminating": res["non_discriminating_negatives"],
                    "cavity": cav,
                    "best": ({k: v for k, v in res["best"].items()
                              if not isinstance(v, (list, dict))}
                             if res["best"] else None)})
        print(flush=True)
    Path("/root/w5_phys/grasp_compare.json").write_text(
        json.dumps(out, indent=1, default=str))
    print("wrote /root/w5_phys/grasp_compare.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
