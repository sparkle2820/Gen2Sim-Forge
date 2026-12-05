#!/usr/bin/env python3
"""The 18-pose grasp sweep, as a module, with four defects from w1c repaired.

The sweep lived only inside `results/gen2sim2real_s1/w1c-*/run_grasp_sweep.py`
and was the de facto acceptance gate for the physics face.  W4e took it apart
and found four defects, each of which produced confident wrong numbers:

1. **The hand never rotated.**  The scene wrote ``euler="0 0 {yaw}"`` with
   ``yaw = math.radians(az)`` and declared no ``<compiler angle=...>``; MuJoCo's
   default is DEGREES.  The six azimuths turned the hand 0.00, 0.52, 1.05, 1.57,
   2.09 and 2.62 degrees -- every pose approached from within 2.6 deg of world
   +x -- while the gripper opening WAS computed along the requested azimuth and
   so belonged to a direction the fingers never took.

2. **The `wide_gap` negative was a no-op.**  ``build`` branched on
   ``frictionless`` and ``no_hulls`` and let ``wide_gap`` fall through, so it
   compiled a scene byte-identical to the positive (verified by sha256 on all
   three assets).  It "passed" because it WAS the positive.  w1c spent three
   physical hypotheses on that result and recorded the cause as unestablished.

3. **The centre of mass sat at the mesh origin.**  ``<inertial pos="0 0 0">``,
   while the package MJCF records A04's centre of mass 56.3 mm above the origin
   and A07's 25.6 mm above it -- both meshes have their origin at the base.
   Hanging an object from a grip line far above its true centre of mass makes it
   behave like a pendulum and read as far more stable than the package says.

4. **`condim` defaulted to 3, discarding the declared torsional friction.**
   Every geom carried ``friction="1.2 0.02 0.002"`` and only the first number
   was ever used.  Measured: ``condim=4`` did NOT rescue A01 (0/18 either way)
   and only reshuffled A07, so it is offered as an explicit option rather than
   turned on -- and at ``condim=3`` the friction string now declares only what
   is modelled.

The pose grid and the acceptance predicates are unchanged, so results from this
module are comparable to each other but NOT to any n/18 recorded before it.
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import numpy as np

from physics_acceptance import (ERROR, FAIL, NOT_APPLICABLE, cavity_depth_error,
                                cavity_floor_z, grasp_outcome)

DT = 0.002
SETTLE, CLOSE, LIFT, HOLD = 600, 400, 500, 400
LIFT_M = 0.10
AZIMUTHS_DEG = (0.0, 30.0, 60.0, 90.0, 120.0, 150.0)
HEIGHT_FRACTIONS = (0.3, 0.5, 0.7)
NEGATIVES = ("no_hulls", "frictionless", "wide_gap")
#: how far each finger stops short of the surface in the `wide_gap` negative
WIDE_GAP_CLEARANCE_M = 0.01
OPEN_CLEARANCE_M = 0.02
GRIP_BITE_M = 0.004

SCENE = """<mujoco model="{asset}_grasp">
  <compiler angle="radian"/>
  <option timestep="{dt}" gravity="0 0 -9.81"/>
  <asset>
    <mesh name="visual" file="{visual}"/>
{hull_assets}
  </asset>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1" pos="0 0 0" friction="1 0.01 0.001"/>
    <body name="object" pos="0 0 {drop_z}">
      <freejoint name="obj"/>
      <inertial pos="{com_x} {com_y} {com_z}" mass="{mass}" diaginertia="{ixx} {iyy} {izz}"/>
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
        <joint name="fl" type="slide" axis="1 0 0" range="-{travel} {travel}"/>
        <geom name="finger_l" type="box" size="0.006 {fw} {fh}" condim="{condim}"
              friction="{finger_friction}" rgba="0.8 0.4 0.2 1"/>
      </body>
      <body name="finger_r" pos="-{open_x} 0 0">
        <joint name="fr" type="slide" axis="1 0 0" range="-{travel} {travel}"/>
        <geom name="finger_r" type="box" size="0.006 {fw} {fh}" condim="{condim}"
              friction="{finger_friction}" rgba="0.8 0.4 0.2 1"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="lift" joint="lift" kp="800" ctrlrange="-0.4 0.4"/>
    <position name="fl" joint="fl" kp="400" ctrlrange="-{travel} {travel}"/>
    <position name="fr" joint="fr" kp="400" ctrlrange="-{travel} {travel}"/>
  </actuator>
</mujoco>
"""


def friction_string(sliding: float, condim: int) -> str:
    """Declare only what `condim` actually models.

    MuJoCo's friction triple is (sliding, torsional, rolling) but condim=3
    integrates the first alone.  Writing all three at condim=3 is a value
    nothing reads, which is how the torsional coefficient sat in this scene
    unused from the beginning.
    """
    if condim >= 4:
        return "%g 0.02 0.002" % sliding
    return "%g" % sliding


def inertial_from_mjcf(mjcf_path) -> dict:
    """The object's mass, centre of mass and inertia, as the package records them.

    `package.json`'s `properties` carries mass and a diagonal inertia but no
    centre of mass, so the MJCF is the only place the package states where the
    mass actually is.  A04's is 56.3 mm above the mesh origin and A07's 25.6 mm;
    both meshes start at their base, so taking the origin instead moves the
    centre of mass to the bottom of the object.
    """
    try:
        root = ET.parse(str(mjcf_path)).getroot()
    except (OSError, ET.ParseError) as exc:
        return {"verdict": ERROR, "reason": "cannot read %s: %s" % (mjcf_path, exc)}
    node = root.find(".//body/inertial")
    if node is None:
        return {"verdict": ERROR, "reason": "no <inertial> in %s" % mjcf_path}
    try:
        pos = [float(v) for v in node.get("pos", "0 0 0").split()]
        mass = float(node.get("mass"))
        frame = "diaginertia"
        if node.get("diaginertia") is not None:
            diag = [float(v) for v in node.get("diaginertia").split()]
        elif node.get("fullinertia") is not None:
            # MJCF allows either spelling and the W6 batch writes the full
            # tensor, which is exact -- a body whose principal axes are not the
            # body axes cannot be stated as a diagonal without also stating a
            # quaternion.  The harness's own scene writes `diaginertia`, so what
            # it can use is the principal moments; the orientation is dropped
            # here and `inertia_frame` says so rather than leaving a reader to
            # assume the tensor survived.
            ixx, iyy, izz, ixy, ixz, iyz = (
                float(v) for v in node.get("fullinertia").split())
            m = np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]])
            diag = [float(v) for v in np.linalg.eigvalsh(m)]
            frame = "principal moments of fullinertia; orientation dropped"
        else:
            return {"verdict": ERROR,
                    "reason": "<inertial> has neither diaginertia nor fullinertia"}
    except (TypeError, ValueError) as exc:
        return {"verdict": ERROR, "reason": "malformed <inertial>: %s" % exc}
    if len(pos) != 3 or len(diag) != 3:
        return {"verdict": ERROR, "reason": "<inertial> needs 3-vectors"}
    return {"verdict": "PASS", "com": pos, "mass_kg": mass,
            "inertia_diag": diag, "inertia_frame": frame,
            "source": str(mjcf_path), "reason": ""}


def width_along(mesh, azimuth_deg: float, z_world: float, lift_to_floor: float,
                half_height: float) -> tuple[float, float]:
    """Object extent along the grip direction, over the FINGER's vertical span.

    Sampling a thin slab instead understates a flaring shape: the fingers reach
    wider than the slab, so a gap computed as "clear of the object" still
    touches it.
    """
    theta = math.radians(azimuth_deg)
    u = np.array([math.cos(theta), math.sin(theta), 0.0])
    z_mesh = z_world - lift_to_floor
    v = np.asarray(mesh.vertices)
    sel = np.abs(v[:, 2] - z_mesh) <= half_height
    pts = v[sel] if sel.sum() >= 8 else v
    proj = pts @ u
    return float(proj.max() - proj.min()), float((proj.max() + proj.min()) / 2.0)


def build_scene(visual, hulls, mesh, inertial: dict, azimuth_deg: float,
                height_fraction: float, variant: str = "coacd",
                condim: int = 3) -> tuple[str, dict]:
    """Compile-ready MJCF plus the quantities the rollout and its checks need."""
    lo, hi = mesh.bounds
    height_z = float(hi[2] - lo[2])
    lift_to_floor = -float(lo[2]) + 0.002
    fh = max(height_z * 0.2, 0.008)
    # keep the finger's underside clear of the floor, or it fights the floor
    # instead of the object and the asset reads as unholdable
    grasp_z = max(0.002 + height_z * height_fraction, fh + 0.003)
    width, centre_u = width_along(mesh, azimuth_deg, grasp_z, lift_to_floor, fh)

    open_x = width * 0.5 + OPEN_CLEARANCE_M
    if variant == "wide_gap":
        # the whole point of this negative: the fingers travel, and still stop
        # clear of the surface.  Letting it fall through to the nominal close
        # position compiles the POSITIVE scene and reports it as a passing
        # control, which is what happened for every asset before W4e.
        close_x = width * 0.5 + WIDE_GAP_CLEARANCE_M
    else:
        close_x = width * 0.5 - GRIP_BITE_M

    # straddle the object's centre ALONG THE GRIP DIRECTION; the meshes are not
    # centred, so fingers symmetric about the world origin sit closer to one face
    hand_x = centre_u * math.cos(math.radians(azimuth_deg))
    hand_y = centre_u * math.sin(math.radians(azimuth_deg))

    sliding = 0.0001 if variant == "frictionless" else 1.2
    if variant == "no_hulls":
        hull_assets, hull_geoms = "", ""
    else:
        hull_assets = "\n".join('    <mesh name="h%d" file="%s"/>' % (i, h)
                                for i, h in enumerate(hulls))
        # `frictionless` is a LOW-FRICTION negative, not a zero-friction one:
        # 0.0001 stays, but MuJoCo mixes contact friction element-wise with the
        # OTHER geom's friction (max), so a 0.0001 hull against a 1.5 finger
        # still solves at 1.5 -- the negative was the positive.  A higher geom
        # priority makes the hull's parameters win the pair outright.
        hull_geoms = "\n".join(
            '      <geom name="hull%d" type="mesh" mesh="h%d" group="3" '
            'condim="%d" friction="%s" density="0"%s/>'
            % (i, i, condim, friction_string(sliding, condim),
               ' priority="1"' if variant == "frictionless" else '')
            for i in range(len(hulls)))
    # the finger joints and their actuators are limited to exactly this travel,
    # so a negative that is meant to stop short cannot be undone by a caller
    # that sends a larger control target -- the model enforces it, not the loop
    com = inertial["com"]
    ixx, iyy, izz = [max(float(v), 1e-12) for v in inertial["inertia_diag"]]
    half_y = float(hi[1] - lo[1]) / 2.0
    xml = SCENE.format(
        asset="asset", dt=DT, visual=visual,
        hull_assets=hull_assets, hull_geoms=hull_geoms,
        com_x=com[0], com_y=com[1], com_z=com[2],
        mass=float(inertial["mass_kg"]), ixx=ixx, iyy=iyy, izz=izz,
        drop_z=lift_to_floor, hand_x=hand_x, hand_y=hand_y, hand_z=grasp_z,
        yaw=math.radians(azimuth_deg), fw=min(max(half_y, 0.01), 0.05), fh=fh,
        open_x=open_x, travel=open_x - close_x, condim=condim,
        finger_friction=friction_string(1.5, condim))
    return xml, {"width": width, "open_x": open_x, "close_x": close_x,
                 "finger_half_height": fh, "grasp_z": grasp_z,
                 "lift_to_floor": lift_to_floor,
                 "bbox_diag": float(np.linalg.norm(hi - lo))}


def grasp(visual, hulls, mesh, inertial, azimuth_deg, height_fraction,
          variant="coacd", condim=3) -> dict:
    """Settle, close, lift, hold -- and judge with `grasp_outcome`."""
    import mujoco

    xml, g = build_scene(visual, hulls, mesh, inertial, azimuth_deg,
                         height_fraction, variant, condim)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    gid = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i): i
           for i in range(model.ngeom)}
    fingers = {gid["finger_l"], gid["finger_r"]}
    hull_ids = {i for n, i in gid.items() if n and n.startswith("hull")}
    ids = {n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
           for n in ("lift", "fl", "fr")}
    obj = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "object")
    hand = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hand")

    def touching():
        hits, worst = set(), 0.0
        for i in range(data.ncon):
            c = data.contact[i]
            a, b = c.geom1, c.geom2
            if (a in fingers and b in hull_ids) or (b in fingers and a in hull_ids):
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
        return {"verdict": ERROR, "reason": "non-finite state"}
    out = grasp_outcome(
        float(final_obj[2] - settled_z),
        max(float(final_hand[2] - close_hand[2]), 1e-9),
        len(grip_contacts),
        float(np.linalg.norm((final_obj - final_hand) - (close_obj - close_hand))),
        worst_pen, penetration_tol_m=0.02 * g["bbox_diag"])
    out.update({"azimuth_deg": azimuth_deg, "height_fraction": height_fraction,
                "variant": variant, "condim": condim, "width_m": g["width"],
                "close_x_m": g["close_x"],
                "contacts_at_close": len(grip_contacts),
                "contacts_at_end": len(end_contacts),
                "dropped_after_grip": bool(grip_contacts and not end_contacts)})
    return out


def cavity_check(hulls, mesh, probe_radius_m: float = 0.008) -> dict:
    """Drop a sphere down the cavity axis and ask where its floor ended up.

    The floor comes from `cavity_floor_z`, an exact ray down the axis.  The rule
    it replaces -- a low percentile of the z of near-axis vertices -- lands on
    the object's UNDERSIDE and reported +6.81 mm of error against the exact
    visual mesh at a 3.3 mm tolerance.
    """
    import mujoco

    lo, hi = mesh.bounds
    lift = -float(lo[2]) + 0.002
    floor = cavity_floor_z(mesh.vertices, mesh.faces)
    if floor["verdict"] != "PASS":
        return {"verdict": ERROR, "reason": floor["reason"]}
    if floor["depth"] < 2.0 * probe_radius_m:
        # a recess the probe cannot enter is not a cavity, and scoring it
        # produces a confident FAIL about a feature the object does not have --
        # A01 is a solid box whose deepest dent is 0.5 mm
        return {"verdict": NOT_APPLICABLE, "cavity_depth_m": floor["depth"],
                "probe_radius_m": probe_radius_m,
                "reason": "cavity is %.1f mm deep; the %.1f mm probe cannot enter"
                          % (floor["depth"] * 1000, probe_radius_m * 2000)}
    xml = """<mujoco><compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <asset>{assets}</asset>
  <worldbody>
    <geom type="plane" size="2 2 0.1" pos="0 0 0"/>
    <body name="obj" pos="0 0 {z}">{geoms}</body>
    <body name="probe" pos="{px} {py} {pz}"><freejoint/>
      <geom type="sphere" size="{r}" density="800"/></body>
  </worldbody></mujoco>""".format(
        assets="".join('<mesh name="h%d" file="%s"/>' % (i, h)
                       for i, h in enumerate(hulls)),
        geoms="".join('<geom type="mesh" mesh="h%d"/>' % i for i in range(len(hulls))),
        z=lift, pz=float(hi[2]) + lift + 0.05, r=probe_radius_m,
        # drop the probe ON the axis the floor was measured on.  It used to
        # start at the mesh origin, which only coincides with the cavity axis
        # by luck -- A04/A07/G01 happened to be modelled that way -- and the
        # "strayed" test below then charged the object for the probe's own
        # starting offset.
        px=floor["axis_xy"][0], py=floor["axis_xy"][1])
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    for _ in range(2500):
        mujoco.mj_step(model, data)
    pid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "probe")
    rest_z = float(data.xpos[pid][2])
    rest_xy = (float(data.xpos[pid][0]), float(data.xpos[pid][1]))
    axis = floor["axis_xy"]
    strayed = math.hypot(rest_xy[0] - axis[0], rest_xy[1] - axis[1])
    span = float(max(hi[0] - lo[0], hi[1] - lo[1]))
    if strayed > 0.25 * span:
        # The probe never went in.  Scoring its resting height anyway reports a
        # large NEGATIVE error -- "the hulls sit below the surface" -- when what
        # happened is the opposite: on A04 three hulls fill the mug to its rim,
        # so the probe landed on the filling, rolled off, and came to rest on
        # the ground beside the object.
        return {"verdict": FAIL, "probe_rest_z_m": rest_z,
                "probe_rest_xy_m": rest_xy, "strayed_m": strayed,
                "cavity_depth_m": floor["depth"],
                "reason": "the probe came to rest %.1f mm from the cavity axis; "
                          "it never entered, so the cavity is blocked or filled"
                          % (strayed * 1000)}
    res = cavity_depth_error(rest_z, probe_radius_m, floor["inner_floor_z"] + lift,
                             tolerance_m=0.02 * float(np.linalg.norm(hi - lo)))
    res.update({"probe_rest_z_m": rest_z, "probe_rest_xy_m": rest_xy,
                "cavity_depth_m": floor["depth"]})
    return res


def sweep(visual, hulls, mesh, inertial, condim: int = 3) -> dict:
    """The full grid, then each negative at the pose that held best."""
    poses, best = [], None
    for az in AZIMUTHS_DEG:
        for hf in HEIGHT_FRACTIONS:
            r = grasp(visual, hulls, mesh, inertial, az, hf, "coacd", condim)
            poses.append(r)
            if r["verdict"] == "PASS" and (
                    best is None
                    or r["measured"]["slip_m"] < best["measured"]["slip_m"]):
                best = r
    ref = best or poses[0]
    negatives = {v: grasp(visual, hulls, mesh, inertial, ref["azimuth_deg"],
                          ref["height_fraction"], v, condim) for v in NEGATIVES}
    passed = [p for p in poses if p["verdict"] == "PASS"]
    non_discriminating = [v for v, r in negatives.items() if r["verdict"] == "PASS"]
    return {"poses": poses, "poses_passed": len(passed), "poses_total": len(poses),
            "best": best, "negatives": negatives, "condim": condim,
            "non_discriminating_negatives": non_discriminating,
            "verdict": "PASS" if passed and not non_discriminating else "FAIL"}


def grid_string(result: dict) -> str:
    """The P/s/d/. table, in the layout w1c's records use."""
    lines = ["        az:  " + "  ".join("%3.0f" % a for a in AZIMUTHS_DEG)]
    for hf in HEIGHT_FRACTIONS:
        marks = []
        for az in AZIMUTHS_DEG:
            p = next(r for r in result["poses"]
                     if r["azimuth_deg"] == az and r["height_fraction"] == hf)
            marks.append("P" if p["verdict"] == "PASS"
                         else ("d" if p.get("dropped_after_grip")
                               else ("." if p["contacts_at_close"] < 2 else "s")))
        lines.append("     h=%.1f:  " % hf + "    ".join(marks))
    lines.append("     P=held  s=slipped/penetrated  d=gripped then dropped  .=no grip")
    return "\n".join(lines)
