"""w1c's cavity probe, re-run on both decompositions with the floor fixed.

Same simulation as `run_grasp_sweep.cavity_check`: an 8 mm sphere is dropped
down the axis of the hull-only object and allowed to settle, and the repo's
`cavity_depth_error` compares where it comes to rest against the cavity floor.
The only change is the floor: w1c's 5th-percentile-of-near-axis-vertices rule
lands on the bowl's UNDERSIDE, so `cavity_floor_z` (an exact ray down the axis)
replaces it. Both are reported side by side, so the shift is visible rather
than asserted.

Run over the shipped 4-hull decomposition and the 11-hull rebuild
(threshold 0.02, no merge) produced by the official pipeline.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import trimesh

sys.path.insert(0, "/root/a07_testrepo/pipeline/env")
from physics_acceptance import cavity_depth_error, cavity_floor_z  # noqa: E402

MESH = Path("/root/stage1a_run/canonical_asset/A07/canonical.obj")
CASES = {
    "shipped_4hull_t05_merge": "/root/coacd_stage1/assets/canonical-5a6ff19153",
    "rebuilt_11hull_t02_nomerge": "/root/a07_official/assets/canonical-5a6ff19153",
}
RADIUS = 0.008


def probe(hull_dir: str, lift: float, hi_z: float) -> float:
    hulls = sorted(str(p) for p in Path(hull_dir).glob("part_*.obj"))
    xml = """<mujoco><option timestep="0.002" gravity="0 0 -9.81"/>
  <asset>{assets}</asset>
  <worldbody>
    <geom type="plane" size="2 2 0.1" pos="0 0 0"/>
    <body name="obj" pos="0 0 {z}">{geoms}</body>
    <body name="probe" pos="0 0 {pz}"><freejoint/>
      <geom type="sphere" size="{r}" density="800"/></body>
  </worldbody></mujoco>""".format(
        assets="".join('<mesh name="h%d" file="%s"/>' % (i, h)
                       for i, h in enumerate(hulls)),
        geoms="".join('<geom type="mesh" mesh="h%d"/>' % i for i in range(len(hulls))),
        z=lift, pz=hi_z + lift + 0.05, r=RADIUS)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    for _ in range(2500):
        mujoco.mj_step(model, data)
    pid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "probe")
    return len(hulls), float(data.xpos[pid][2])


def main() -> int:
    mesh = trimesh.load(MESH, process=False, force="mesh")
    lo, hi = mesh.bounds
    lift = -float(lo[2]) + 0.002
    tol = 0.02 * float(np.linalg.norm(hi - lo))

    # w1c's rule
    near = mesh.vertices[np.hypot(mesh.vertices[:, 0], mesh.vertices[:, 1])
                         < 0.25 * float(max(hi[0] - lo[0], hi[1] - lo[1]))]
    old_floor = float(np.sort(near[:, 2])[len(near) // 20]) + lift
    # the fix
    got = cavity_floor_z(mesh.vertices, mesh.faces)
    assert got["verdict"] == "PASS", got
    new_floor = got["inner_floor_z"] + lift

    print(f"tolerance {tol*1000:.2f} mm, probe r={RADIUS*1000:.0f} mm")
    print(f"w1c floor {old_floor*1000:7.3f} mm   ray floor {new_floor*1000:7.3f} mm"
          f"   (rim {got['rim_z']*1000+lift*1000:.2f}, depth {got['depth']*1000:.2f} mm)\n")

    rows = []
    for tag, d in CASES.items():
        n, rest = probe(d, lift, float(hi[2]))
        old = cavity_depth_error(rest, RADIUS, old_floor, tolerance_m=tol)
        new = cavity_depth_error(rest, RADIUS, new_floor, tolerance_m=tol)
        print(f"{tag:26s} hulls={n:3d} rest_z={rest*1000:7.3f} mm  "
              f"| w1c floor: {old['verdict']:4s} {old['error_m']*1000:+6.2f} mm"
              f"  | ray floor: {new['verdict']:4s} {new['error_m']*1000:+6.2f} mm")
        rows.append({"case": tag, "hulls": n, "probe_rest_z_m": rest,
                     "with_w1c_floor": old, "with_ray_floor": new})
    Path("/root/a07_cavity_physics.json").write_text(json.dumps(
        {"tolerance_m": tol, "probe_radius_m": RADIUS,
         "w1c_floor_z_m": old_floor, "ray_floor_z_m": new_floor,
         "cases": rows}, indent=1, default=str))
    print("\nw1c recorded for the shipped package: FAIL, error +12.3 mm, tol 3.3 mm")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
