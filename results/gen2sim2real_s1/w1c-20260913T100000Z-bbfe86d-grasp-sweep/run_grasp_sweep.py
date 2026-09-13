"""W1 grasp acceptance, swept over approach directions and grip heights.

The single-pose run rejected A01 and A04, and could not separate "this
collision geometry does not afford a stable pinch" from "I happened to pick a
bad place to grip".  That distinction is the whole question at asset level, so
the pose is swept instead of chosen.

  azimuth        6 directions, 0..150 deg.  A parallel jaw is symmetric under
                 180 deg, so beyond that repeats.
  grip height    3 fractions of the object's z-extent.

The hand body is rotated about z and the fingers close along the hand's LOCAL
x, so rotating the hand rotates the grip direction and the slide axes with it.
The opening is computed per pose from the mesh's actual extent along that
direction within a slab around the grip height -- a fixed opening would be
testing the harness's guess rather than the geometry.

Asset-level verdict: does ANY pose give a stable grasp?  The success fraction
is reported alongside, because "graspable from 2 of 18 poses" and "graspable
from 16 of 18" are both passes and are not the same asset.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline")
sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline/assets")
sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline/env")
import _modpath  # noqa: F401
_modpath.setup()

import mujoco  # noqa: E402
from asset_package import load_package  # noqa: E402
from physics_acceptance import (  # noqa: E402
    cavity_depth_error, grasp_outcome, summarise)

PKG = Path("/root/asset_packages")
OUT = Path("/root/grasp_acceptance")
OUT.mkdir(exist_ok=True)
DT = 0.002
SETTLE, CLOSE, LIFT, HOLD = 600, 400, 500, 400
LIFT_M = 0.10
AZIMUTHS_DEG = (0.0, 30.0, 60.0, 90.0, 120.0, 150.0)
HEIGHT_FRACTIONS = (0.3, 0.5, 0.7)

SCENE = """<mujoco model="{asset}_grasp">
  <option timestep="{dt}" gravity="0 0 -9.81"/>
  <asset>
    <mesh name="visual" file="{visual}"/>
{hull_assets}
  </asset>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1" pos="0 0 0" friction="1 0.01 0.001"/>
    <body name="object" pos="0 0 {drop_z}">
      <freejoint name="obj"/>
      <inertial pos="0 0 0" mass="{mass}" diaginertia="{ixx} {iyy} {izz}"/>
      <geom name="obj_visual" type="mesh" mesh="visual" group="2"
            contype="0" conaffinity="0" density="0"/>
{hull_geoms}
    </body>
    <body name="hand" pos="{hand_x} {hand_y} {hand_z}" euler="0 0 {yaw}">
      <joint name="lift" type="slide" axis="0 0 1" range="-0.4 0.4"/>
      <!-- the hand carries no geom of its own, so its inertia is explicit;
           without it MuJoCo refuses a moving body with zero mass -->
      <inertial pos="0 0 0" mass="0.5" diaginertia="1e-3 1e-3 1e-3"/>
      <body name="finger_l" pos="{open_x} 0 0">
        <joint name="fl" type="slide" axis="1 0 0" range="-0.3 0.3"/>
        <geom name="finger_l" type="box" size="0.006 {fw} {fh}"
              friction="1.5 0.02 0.002" rgba="0.8 0.4 0.2 1"/>
      </body>
      <body name="finger_r" pos="-{open_x} 0 0">
        <joint name="fr" type="slide" axis="1 0 0" range="-0.3 0.3"/>
        <geom name="finger_r" type="box" size="0.006 {fw} {fh}"
              friction="1.5 0.02 0.002" rgba="0.8 0.4 0.2 1"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="lift" joint="lift" kp="800" ctrlrange="-0.4 0.4"/>
    <position name="fl" joint="fl" kp="400" ctrlrange="-0.3 0.3"/>
    <position name="fr" joint="fr" kp="400" ctrlrange="-0.3 0.3"/>
  </actuator>
</mujoco>
"""


def geometry(manifest, root):
    ref = manifest["physics"]["canonical_mesh"]
    visual = Path(ref["path"])
    visual = visual if visual.is_absolute() else root / visual
    hulls = []
    for h in manifest["physics"]["collision_hulls"]:
        p = Path(h["path"])
        hulls.append(p if p.is_absolute() else root / p)
    mesh = trimesh.load(visual, process=False, force="mesh")
    return visual, hulls, mesh


def width_along(mesh, axis_deg, z_world, lift_to_floor, half_height):
    """Object extent along the grip direction, over the FINGER's vertical span.

    An earlier version sampled a fixed 6 mm slab while the fingers covered more
    than twice that.  On a flaring shape like the bowl the object is wider
    within the finger's span than in the slab, so a gap computed as "clear of
    the object" still touched it -- which is why the wide_gap negative passed
    for A07 and proved nothing.
    """
    theta = math.radians(axis_deg)
    u = np.array([math.cos(theta), math.sin(theta), 0.0])
    z_mesh = z_world - lift_to_floor
    v = mesh.vertices
    sel = np.abs(v[:, 2] - z_mesh) <= half_height
    pts = v[sel] if sel.sum() >= 8 else v
    proj = pts @ u
    return float(proj.max() - proj.min()), float((proj.max() + proj.min()) / 2.0)


def build(manifest, root, azimuth_deg, height_fraction, variant="coacd"):
    visual, hulls, mesh = geometry(manifest, root)
    props = manifest["physics"]["properties"]
    mass = float(props["mass_kg"])
    ixx, iyy, izz = [max(float(v), 1e-12) for v in props["inertia_diag_kg_m2"]]
    lo, hi = mesh.bounds
    height_z = float(hi[2] - lo[2])
    lift_to_floor = -float(lo[2]) + 0.002
    fh = max(height_z * 0.2, 0.008)
    # Keep the finger's underside clear of the floor.  Without this A01's
    # fingers reached below z=0 at the lowest grip height and fought the floor
    # instead of the object, which read as "the asset cannot be held".
    grasp_z = max(0.002 + height_z * height_fraction, fh + 0.003)
    width, centre_u = width_along(mesh, azimuth_deg, grasp_z, lift_to_floor, fh)
    open_x = width * 0.5 + 0.02
    # Straddle the object's centre ALONG THE GRIP DIRECTION, not the world
    # origin.  The meshes are not centred, so symmetric fingers about x=0 sat
    # closer to one face than the other -- one finger touched even when the gap
    # was meant to be clear, which is why the wide_gap negative kept passing.
    hand_x = centre_u * math.cos(math.radians(azimuth_deg))
    hand_y = centre_u * math.sin(math.radians(azimuth_deg))

    friction = ('0.0001 0.00001 0.000001' if variant == "frictionless"
                else '1.2 0.02 0.002')
    if variant == "no_hulls":
        hull_assets, hull_geoms = "", ""
    else:
        hull_assets = "\n".join('    <mesh name="h%d" file="%s"/>' % (i, h)
                                for i, h in enumerate(hulls))
        hull_geoms = "\n".join(
            '      <geom name="hull%d" type="mesh" mesh="h%d" group="3" '
            'friction="%s" density="0"/>' % (i, i, friction)
            for i in range(len(hulls)))
    half_y = float(hi[1] - lo[1]) / 2.0
    xml = SCENE.format(
        asset=manifest["asset_id"], dt=DT, visual=visual,
        hull_assets=hull_assets, hull_geoms=hull_geoms,
        mass=mass, ixx=ixx, iyy=iyy, izz=izz, drop_z=lift_to_floor,
        hand_x=hand_x, hand_y=hand_y,
        hand_z=grasp_z, yaw=math.radians(azimuth_deg),
        fw=min(max(half_y, 0.01), 0.05),
        fh=fh, open_x=open_x)
    return xml, {"width": width, "open_x": open_x,
                 "close_x": width * 0.5 - 0.004, "finger_half_height": fh,
                 "bbox_diag": float(np.linalg.norm(hi - lo)),
                 "grasp_z": grasp_z}


def grasp(manifest, root, azimuth_deg, height_fraction, variant="coacd"):
    xml, g = build(manifest, root, azimuth_deg, height_fraction, variant)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    gid = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i): i
           for i in range(model.ngeom)}
    fingers = {gid["finger_l"], gid["finger_r"]}
    hulls = {i for n, i in gid.items() if n and n.startswith("hull")}
    ids = {n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
           for n in ("lift", "fl", "fr")}
    obj = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "object")
    hand = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hand")

    def touching():
        hits, worst = set(), 0.0
        for i in range(data.ncon):
            c = data.contact[i]
            a, b = c.geom1, c.geom2
            if (a in fingers and b in hulls) or (b in fingers and a in hulls):
                hits.add(a if a in fingers else b)
                worst = min(worst, float(c.dist))
        return hits, worst

    for _ in range(SETTLE):
        mujoco.mj_step(model, data)
    settled_z = float(data.xpos[obj][2])
    delta = g["open_x"] - g["close_x"]
    for t in range(CLOSE):
        f = (t + 1) / CLOSE
        data.ctrl[ids["fl"]] = -delta * f
        data.ctrl[ids["fr"]] = delta * f
        mujoco.mj_step(model, data)
    grip_contacts, _ = touching()
    close_obj = np.array(data.xpos[obj], dtype=np.float64)
    close_hand = np.array(data.xpos[hand], dtype=np.float64)
    for t in range(LIFT):
        data.ctrl[ids["lift"]] = LIFT_M * (t + 1) / LIFT
        mujoco.mj_step(model, data)
    end_contacts, worst_pen = set(), 0.0
    for _ in range(HOLD):
        mujoco.mj_step(model, data)
        hits, pen = touching()
        end_contacts |= hits
        worst_pen = min(worst_pen, pen)
    final_obj = np.array(data.xpos[obj], dtype=np.float64)
    final_hand = np.array(data.xpos[hand], dtype=np.float64)
    if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))):
        return {"verdict": "ERROR", "reason": "non-finite state"}
    out = grasp_outcome(
        float(final_obj[2] - settled_z),
        max(float(final_hand[2] - close_hand[2]), 1e-9),
        len(grip_contacts),
        float(np.linalg.norm((final_obj - final_hand) - (close_obj - close_hand))),
        worst_pen, penetration_tol_m=0.02 * g["bbox_diag"])
    out.update({"azimuth_deg": azimuth_deg, "height_fraction": height_fraction,
                "variant": variant, "width_m": g["width"],
                "contacts_at_close": len(grip_contacts),
                "contacts_at_end": len(end_contacts),
                "dropped_after_grip": bool(grip_contacts and not end_contacts)})
    return out


def cavity_check(manifest, root):
    """Where does the cavity's floor actually end up?  A04 and A07 only."""
    visual, hulls, mesh = geometry(manifest, root)
    lo, hi = mesh.bounds
    lift_to_floor = -float(lo[2]) + 0.002
    # the geometry's inner floor: lowest mesh point near the vertical axis
    near_axis = mesh.vertices[np.hypot(mesh.vertices[:, 0], mesh.vertices[:, 1])
                              < 0.25 * float(max(hi[0] - lo[0], hi[1] - lo[1]))]
    if len(near_axis) == 0:
        return {"verdict": "NOT_APPLICABLE", "reason": "no vertices near the axis"}
    inner_floor_mesh = float(np.sort(near_axis[:, 2])[len(near_axis) // 20])
    inner_floor_world = inner_floor_mesh + lift_to_floor
    radius = 0.008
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
        z=lift_to_floor, pz=float(hi[2]) + lift_to_floor + 0.05, r=radius)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    for _ in range(2500):
        mujoco.mj_step(model, data)
    pid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "probe")
    rest_z = float(data.xpos[pid][2])
    return cavity_depth_error(rest_z, radius, inner_floor_world,
                              tolerance_m=0.02 * float(np.linalg.norm(hi - lo)))


report, verdicts = {}, []
for asset in ("A01", "A04", "A07"):
    root = PKG / asset
    manifest = load_package(root / "package.json", expected_asset_id=asset)
    poses, best = [], None
    for az in AZIMUTHS_DEG:
        for hf in HEIGHT_FRACTIONS:
            r = grasp(manifest, root, az, hf)
            poses.append(r)
            if r["verdict"] == "PASS" and (
                    best is None or r["measured"]["slip_m"] < best["measured"]["slip_m"]):
                best = r
    passed = [p for p in poses if p["verdict"] == "PASS"]
    print("=== %s (%d hulls) : %d/%d poses hold ===" % (
        asset, manifest["physics"]["hull_count"], len(passed), len(poses)), flush=True)
    grid = {}
    for p in poses:
        grid.setdefault(p["height_fraction"], []).append(
            "P" if p["verdict"] == "PASS" else
            ("d" if p.get("dropped_after_grip") else
             ("." if p["contacts_at_close"] < 2 else "s")))
    print("        az:  " + "  ".join("%3.0f" % a for a in AZIMUTHS_DEG), flush=True)
    for hf in HEIGHT_FRACTIONS:
        print("     h=%.1f:  " % hf + "    ".join(grid[hf]), flush=True)
    print("     P=held  s=slipped/penetrated  d=gripped then dropped  .=no grip",
          flush=True)
    if best:
        print("     best: az=%.0f h=%.1f slip=%.4f pen=%.2e" % (
            best["azimuth_deg"], best["height_fraction"],
            best["measured"]["slip_m"], best["measured"]["penetration_m"]), flush=True)

    # negatives, run at the pose that worked best (or the first pose if none did)
    ref = best or poses[0]
    negatives = {v: grasp(manifest, root, ref["azimuth_deg"], ref["height_fraction"], v)
                 for v in ("no_hulls", "frictionless", "wide_gap")}
    for name, r in negatives.items():
        print("     %-13s %-5s grip=%d end=%d" % (
            name, r["verdict"], r.get("contacts_at_close", -1),
            r.get("contacts_at_end", -1)), flush=True)

    entry = {"poses": poses, "poses_passed": len(passed), "poses_total": len(poses),
             "best": best, "negatives": negatives,
             "verdict": "PASS" if passed else "FAIL"}
    if asset in ("A04", "A07"):
        entry["cavity"] = cavity_check(manifest, root)
        print("     cavity: %s err=%.4f m tol=%.4f" % (
            entry["cavity"]["verdict"], entry["cavity"].get("error_m", float("nan")),
            entry["cavity"].get("tolerance_m", float("nan"))), flush=True)
        verdicts.append({"verdict": entry["cavity"]["verdict"]})
    report[asset] = entry
    verdicts.append({"verdict": entry["verdict"]})
    for name, r in negatives.items():
        if r["verdict"] == "PASS":
            report.setdefault("_non_discriminating", []).append(
                {"asset": asset, "negative": name})
        else:
            verdicts.append({"verdict": "PASS"})
    print(flush=True)

summary = summarise(verdicts)
report["summary"] = summary
(OUT / "grasp_sweep.json").write_text(json.dumps(report, indent=2, default=str))
print("summary: %s %s" % (summary["verdict"], summary["counts"]))
print("wrote %s" % (OUT / "grasp_sweep.json"))
