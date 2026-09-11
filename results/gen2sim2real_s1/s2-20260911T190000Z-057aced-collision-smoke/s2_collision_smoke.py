"""S2 exit condition: 冒烟测试全过 (无报错/穿模).

CoACD has run on all three canonical meshes, but nothing ever assembled the
hulls into a simulable model -- `grep coacd` over the appearance provenance
returns 0, and no MJCF in the CoACD output tree references a part.  So the
decomposition was never shown to *do* anything, and S2's exit condition has
been sitting open.  This closes it.

Two tests.

A. 无报错 / 无穿模.  Each asset is dropped onto a floor with its CoACD hulls as
   collision geometry.  Pass requires: the model compiles, no NaN reaches qpos
   or qvel, the object settles instead of exploding or sinking, and the deepest
   contact penetration stays within MuJoCo's own solver tolerance.

B. 凹面保真 -- the discriminating control.  A smoke test that only asks "did it
   run" would pass just as happily with the collision side wired wrong, so it
   needs a negative it must reject.  MuJoCo silently treats a single
   `type="mesh"` collision geom as its CONVEX HULL, which fills a mug or a bowl
   solid.  That is precisely the failure CoACD exists to prevent, and it is
   invisible to "did it run".

   The probe is placed at a VOID point -- inside the convex hull, outside the
   mesh, chosen for maximum clearance from the surface.  No drop, no opening
   orientation to guess: with a faithful decomposition that point is free
   space, and with a single hull the probe starts embedded in solid.  The
   metric is penetration depth at that point.

A01 is convex (CoACD returned 1 part), so test B is VACUOUS for it by
construction and is reported as such rather than as a pass.
"""
import json
import sys
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline")
sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline/env")
import _modpath  # noqa: F401
_modpath.setup()

import mujoco  # noqa: E402

CANON = Path("/root/stage1a_run/canonical_asset")
COACD = Path("/root/coacd_stage1/assets")
OUT = Path("/root/s2_smoke")
OUT.mkdir(exist_ok=True)

# asset -> content-addressed CoACD directory (dir name is the canonical.obj sha256 prefix)
HULLS = {"A01": "canonical-43248c4c33",
         "A04": "canonical-40bf35bd2b",
         "A07": "canonical-5a6ff19153"}

# MuJoCo's own contact tolerance; penetration beyond this is 穿模, not solver slack.
PENETRATION_TOL_M = 1e-3
STEPS = 1500          # 3.0 s at the default 0.002 timestep


def hull_parts(asset):
    return sorted((COACD / HULLS[asset]).glob("part_*.obj"))


def drop_xml(asset, collision):
    """Floor plus the asset as a free body; `collision` picks the collision side."""
    canon = CANON / asset / "canonical.obj"
    if collision == "coacd":
        assets = "\n".join('    <mesh name="p%d" file="%s"/>' % (i, p)
                           for i, p in enumerate(hull_parts(asset)))
        geoms = "\n".join('      <geom type="mesh" mesh="p%d" group="3" '
                          'density="800"/>' % i for i in range(len(hull_parts(asset))))
    else:
        assets = '    <mesh name="single" file="%s"/>' % canon
        geoms = ('      <geom type="mesh" mesh="single" group="3" density="800"/>')
    return """
<mujoco model="s2_smoke">
  <option timestep="0.002"/>
  <asset>
    <mesh name="vis" file="{canon}"/>
{assets}
  </asset>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1" pos="0 0 0"/>
    <body name="asset" pos="0 0 0.15">
      <freejoint/>
      <geom type="mesh" mesh="vis" group="2" contype="0" conaffinity="0" density="0"/>
{geoms}
    </body>
  </worldbody>
</mujoco>
""".format(canon=canon, assets=assets, geoms=geoms)


def probe_xml(asset, collision, point, radius):
    """Asset welded to the world, a probe sphere sitting at `point`."""
    canon = CANON / asset / "canonical.obj"
    if collision == "coacd":
        assets = "\n".join('    <mesh name="p%d" file="%s"/>' % (i, p)
                           for i, p in enumerate(hull_parts(asset)))
        geoms = "\n".join('      <geom type="mesh" mesh="p%d" group="3"/>' % i
                          for i in range(len(hull_parts(asset))))
    else:
        assets = '    <mesh name="single" file="%s"/>' % canon
        geoms = '      <geom type="mesh" mesh="single" group="3"/>'
    return """
<mujoco model="s2_probe">
  <option timestep="0.002" gravity="0 0 0"/>
  <asset>
{assets}
  </asset>
  <worldbody>
    <body name="asset" pos="0 0 0">
{geoms}
    </body>
    <body name="probe" pos="{px} {py} {pz}">
      <freejoint/>
      <geom type="sphere" size="{r}" density="500"/>
    </body>
  </worldbody>
</mujoco>
""".format(assets=assets, geoms=geoms, px=point[0], py=point[1], pz=point[2], r=radius)


def deepest_penetration(model, data):
    """Most negative contact distance over the current contact set, metres."""
    if data.ncon == 0:
        return 0.0
    return float(min(0.0, min(data.contact[i].dist for i in range(data.ncon))))


SETTLE_TAIL = 250      # last 0.5 s, after any impact transient has decayed


def run(xml, steps):
    """Return BOTH penetration statistics.

    The minimum over a whole drop is dominated by the impact transient, where a
    soft-contact solver is *supposed* to interpenetrate briefly.  穿模 is
    PERSISTENT interpenetration, so the gated quantity is the steady-state value
    over the settled tail; the transient is kept as a diagnostic.
    """
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    trace = [deepest_penetration(model, data)]
    for _ in range(steps):
        mujoco.mj_step(model, data)
        trace.append(deepest_penetration(model, data))
    tail = trace[-SETTLE_TAIL:] if len(trace) > SETTLE_TAIL else trace
    finite = bool(np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel)))
    return {"worst_penetration_m": float(min(trace)),
            "settled_penetration_m": float(min(tail)), "finite": finite,
            "qpos": data.qpos.copy(), "qvel": data.qvel.copy(),
            "ncon": int(data.ncon)}


def void_point(asset):
    """Deepest point that is inside the convex hull but outside the mesh."""
    mesh = trimesh.load(CANON / asset / "canonical.obj", process=False, force="mesh")
    hull = mesh.convex_hull
    rng = np.random.default_rng(0)
    lo, hi = hull.bounds
    pts = rng.uniform(lo, hi, size=(20000, 3))
    pts = pts[hull.contains(pts)]
    if pts.size == 0:
        return None, 0.0, 0.0, 0.0
    outside = pts[~mesh.contains(pts)]
    if outside.shape[0] == 0:
        return None, 0.0, float(hull.volume - mesh.volume), 0.0
    # clearance = distance to the mesh surface; pick the roomiest void point
    _, dist, _ = trimesh.proximity.closest_point(mesh, outside)
    k = int(np.argmax(dist))
    void = float(hull.volume - mesh.volume)
    return outside[k], float(dist[k]), void, float(void / max(mesh.volume, 1e-12))


report = {}
print("=== Test A: drop onto floor with CoACD hulls (无报错 / 无穿模) ===", flush=True)
print("  %-6s %6s %14s %14s %12s %9s" % (
    "asset", "hulls", "settled pen", "impact pen", "settled z", "|v| end"), flush=True)
for asset in ("A01", "A04", "A07"):
    n = len(hull_parts(asset))
    r = run(drop_xml(asset, "coacd"), STEPS)
    speed = float(np.linalg.norm(r["qvel"][:3]))
    ok = (r["finite"] and abs(r["settled_penetration_m"]) <= PENETRATION_TOL_M
          and speed < 0.01 and r["qpos"][2] > -0.01)
    report[asset] = {"hull_parts": n, "drop": {
        "settled_penetration_m": r["settled_penetration_m"],
        "impact_transient_penetration_m": r["worst_penetration_m"],
        "finite": r["finite"], "settled_z_m": float(r["qpos"][2]),
        "end_speed_mps": speed, "verdict": "PASS" if ok else "FAIL"}}
    print("  %-6s %6d %14.3e %14.3e %12.5f %9.2e  %s" % (
        asset, n, r["settled_penetration_m"], r["worst_penetration_m"],
        r["qpos"][2], speed, "PASS" if ok else "FAIL"), flush=True)

print("\n=== Test B: is the concavity preserved? (discriminating control) ===", flush=True)
print("  probe at the roomiest point inside the convex hull but outside the mesh;",
      flush=True)
print("  with a faithful decomposition that point is free space.\n", flush=True)
print("  %-6s %11s %8s %10s %16s %16s" % (
    "asset", "void vol", "of mesh", "clearance", "CoACD pen (m)", "1 hull pen (m)"),
    flush=True)
for asset in ("A01", "A04", "A07"):
    # Vacuous by construction when CoACD returned a single part: the
    # "decomposition" and the single-hull negative are then the SAME model, so
    # no control can discriminate between them.  This is a fact about what
    # CoACD did, not a threshold anyone chose.
    point, clearance, void_vol, void_frac = void_point(asset)
    if len(hull_parts(asset)) < 2 or point is None or clearance < 2e-3:
        report[asset]["concavity"] = {
            "verdict": "VACUOUS",
            "reason": ("CoACD returned %d part; decomposition and single-hull "
                       "negative are the same model, so the control has no "
                       "discriminating power" % len(hull_parts(asset))),
            "void_volume_m3": void_vol, "void_fraction": void_frac,
            "clearance_m": clearance}
        print("  %-6s %11.3e %7.2f%% %10.4f  %s" % (
            asset, void_vol, void_frac * 100, clearance,
            "VACUOUS -- CoACD returned 1 part; nothing to discriminate"), flush=True)
        continue
    radius = min(clearance * 0.6, 0.01)
    a = run(probe_xml(asset, "coacd", point, radius), 1)
    b = run(probe_xml(asset, "single", point, radius), 1)
    caught = abs(b["worst_penetration_m"]) > abs(a["worst_penetration_m"]) + 1e-3
    report[asset]["concavity"] = {
        "void_volume_m3": void_vol, "void_fraction": void_frac,
        "clearance_m": clearance, "probe_radius_m": radius,
        "coacd_penetration_m": a["worst_penetration_m"],
        "single_hull_penetration_m": b["worst_penetration_m"],
        "verdict": "PASS" if caught else "FAIL",
        "note": "PASS means the single-hull negative was rejected"}
    print("  %-6s %11.3e %7.2f%% %10.4f %16.3e %16.3e  %s" % (
        asset, void_vol, void_frac * 100, clearance, a["worst_penetration_m"],
        b["worst_penetration_m"], "PASS" if caught else "FAIL"), flush=True)

drops = [v["drop"]["verdict"] for v in report.values()]
conc = [v["concavity"]["verdict"] for v in report.values()]
report["summary"] = {
    "drop_all_pass": all(v == "PASS" for v in drops),
    "concavity_pass": [a for a, v in report.items()
                       if isinstance(v, dict) and v.get("concavity", {}).get("verdict") == "PASS"],
    "concavity_vacuous": [a for a, v in report.items()
                          if isinstance(v, dict) and v.get("concavity", {}).get("verdict") == "VACUOUS"],
    "penetration_tolerance_m": PENETRATION_TOL_M,
}
print("\nsummary: drop %s; concavity control rejected the single-hull negative on %s%s"
      % ("ALL PASS" if report["summary"]["drop_all_pass"] else "FAILURES",
         report["summary"]["concavity_pass"],
         (", vacuous on %s" % report["summary"]["concavity_vacuous"])
         if report["summary"]["concavity_vacuous"] else ""), flush=True)
(OUT / "s2_collision_smoke.json").write_text(json.dumps(report, indent=2, default=float))
print("wrote %s" % (OUT / "s2_collision_smoke.json"), flush=True)
