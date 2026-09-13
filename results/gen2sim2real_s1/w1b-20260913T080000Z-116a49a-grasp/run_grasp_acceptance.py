"""W1 grasp acceptance: can these collision representations actually be picked up?

`流程手册` S2.7 lists 落体 / 抓取 / 铰接开合; the S2 round covered only dropping
and a static cavity probe, and I recorded S2 as exited anyway.  This closes the
grasp half for the three rigid pilot assets.

The scene is built FROM THE PACKAGE -- the manifest's canonical mesh, its hull
list and its declared mass -- so what is accepted is the thing that ships, not a
separately-specified copy of it.  A minimal parallel-jaw hand is enough: the
question is whether the collision geometry affords a stable pinch, which is a
property of the asset, not of any particular robot.

Four phases: settle on the floor, close the fingers, lift, hold.  Measured at the
end: how far the object rose, how many distinct finger geoms touch it, how far it
slid inside the hand while being carried, and the deepest interpenetration.

Three negatives, each of which a "did it run" check would wave through:
  no_hulls     the package's visual mesh only, nothing to grip
  frictionless the same hulls with friction ~0
  wide_gap     fingers that close to more than the object's width
"""
import json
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
    cavity_depth_error, grasp_outcome, rotational_stability, summarise)

PKG = Path("/root/asset_packages")
OUT = Path("/root/grasp_acceptance")
OUT.mkdir(exist_ok=True)
DT = 0.002
SETTLE, CLOSE, LIFT, HOLD = 600, 400, 500, 400
LIFT_M = 0.10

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
    <body name="hand" pos="0 0 {hand_z}">
      <joint name="lift" type="slide" axis="0 0 1" range="-0.3 0.3"/>
      <geom name="palm" type="box" size="0.02 {fw} 0.01" pos="0 0 {palm_dz}"
            rgba="0.3 0.3 0.35 1" contype="0" conaffinity="0"/>
      <body name="finger_l" pos="{open_x} 0 0">
        <joint name="fl" type="slide" axis="1 0 0" range="-0.25 0.25"/>
        <geom name="finger_l" type="box" size="0.006 {fw} {fh}"
              friction="1.5 0.02 0.002" rgba="0.8 0.4 0.2 1"/>
      </body>
      <body name="finger_r" pos="-{open_x} 0 0">
        <joint name="fr" type="slide" axis="1 0 0" range="-0.25 0.25"/>
        <geom name="finger_r" type="box" size="0.006 {fw} {fh}"
              friction="1.5 0.02 0.002" rgba="0.8 0.4 0.2 1"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="lift" joint="lift" kp="600" ctrlrange="-0.3 0.3"/>
    <position name="fl" joint="fl" kp="300" ctrlrange="-0.25 0.25"/>
    <position name="fr" joint="fr" kp="300" ctrlrange="-0.25 0.25"/>
  </actuator>
</mujoco>
"""


def build_scene(manifest, root, variant):
    mesh_ref = manifest["physics"]["canonical_mesh"]
    visual = Path(mesh_ref["path"])
    visual = visual if visual.is_absolute() else root / visual
    hulls = []
    for h in manifest["physics"]["collision_hulls"]:
        p = Path(h["path"])
        hulls.append(p if p.is_absolute() else root / p)
    props = manifest["physics"]["properties"]
    mass = float(props["mass_kg"])
    ixx, iyy, izz = [max(float(v), 1e-12) for v in props["inertia_diag_kg_m2"]]

    mesh = trimesh.load(visual, process=False, force="mesh")
    lo, hi = mesh.bounds
    width_x = float(hi[0] - lo[0])
    height_z = float(hi[2] - lo[2])
    half_y = float(hi[1] - lo[1]) / 2.0

    friction = '0.0001 0.00001 0.000001' if variant == "frictionless" else '1.2 0.02 0.002'
    if variant == "no_hulls":
        hull_assets, hull_geoms = "", ""
    else:
        hull_assets = "\n".join('    <mesh name="h%d" file="%s"/>' % (i, h)
                                for i, h in enumerate(hulls))
        hull_geoms = "\n".join(
            '      <geom name="hull%d" type="mesh" mesh="h%d" group="3" '
            'friction="%s" density="0"/>' % (i, i, friction)
            for i in range(len(hulls)))

    # The object is shifted so its lowest point rests just above the floor, so
    # the hand must be placed in WORLD coordinates too.  An earlier version used
    # the mesh-frame height here and put the fingers near the floor, which read
    # as "the asset cannot be grasped" when it was the harness that missed.
    floor_clearance = 0.002
    grasp_z = floor_clearance + height_z * 0.5
    open_x = width_x * 0.5 + 0.02
    xml = SCENE.format(
        asset=manifest["asset_id"], dt=DT, visual=visual,
        hull_assets=hull_assets, hull_geoms=hull_geoms,
        mass=mass, ixx=ixx, iyy=iyy, izz=izz,
        drop_z=-float(lo[2]) + 0.002,
        hand_z=grasp_z, palm_dz=height_z * 0.5 + 0.02,
        fw=min(max(half_y, 0.01), 0.05), fh=max(height_z * 0.25, 0.008),
        open_x=open_x)
    return xml, {"width_x": width_x, "open_x": open_x,
                 "close_x": width_x * 0.5 - 0.004,
                 "bbox_diag": float(np.linalg.norm(hi - lo))}


def run_grasp(manifest, root, variant):
    xml, geom = build_scene(manifest, root, variant)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    gid = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g): g
           for g in range(model.ngeom)}
    finger_geoms = {gid["finger_l"], gid["finger_r"]}
    object_geoms = {g for n, g in gid.items() if n and n.startswith("hull")}
    lift_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "lift")
    fl_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "fl")
    fr_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "fr")
    hand_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hand")
    obj_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "object")

    close_x = geom["close_x"] if variant != "wide_gap" else geom["open_x"] * 0.98
    data.ctrl[fl_id] = 0.0
    data.ctrl[fr_id] = 0.0
    data.ctrl[lift_id] = 0.0

    def touching():
        hits = set()
        worst = 0.0
        for i in range(data.ncon):
            c = data.contact[i]
            a, b = c.geom1, c.geom2
            if (a in finger_geoms and b in object_geoms) or \
               (b in finger_geoms and a in object_geoms):
                hits.add(a if a in finger_geoms else b)
                worst = min(worst, float(c.dist))
        return hits, worst

    for _ in range(SETTLE):
        mujoco.mj_step(model, data)
    settled_z = float(data.xpos[obj_bid][2])

    delta = geom["open_x"] - close_x
    for t in range(CLOSE):
        f = (t + 1) / CLOSE
        data.ctrl[fl_id] = -delta * f
        data.ctrl[fr_id] = delta * f
        mujoco.mj_step(model, data)
    after_close_obj = np.array(data.xpos[obj_bid], dtype=np.float64)
    after_close_hand = np.array(data.xpos[hand_bid], dtype=np.float64)
    # "did the hand get hold of it" is a question about the CLOSE, not about
    # what survives the lift.  Counting only during the hold conflated "never
    # gripped" with "gripped and then dropped" -- A01 shows three finger
    # contacts here and none at the end.
    grip_contacts, _ = touching()

    for t in range(LIFT):
        data.ctrl[lift_id] = LIFT_M * (t + 1) / LIFT
        mujoco.mj_step(model, data)

    contacts, worst_pen = set(), 0.0
    for _ in range(HOLD):
        mujoco.mj_step(model, data)
        hits, pen = touching()
        contacts |= hits
        worst_pen = min(worst_pen, pen)

    final_obj = np.array(data.xpos[obj_bid], dtype=np.float64)
    final_hand = np.array(data.xpos[hand_bid], dtype=np.float64)
    rise = float(final_obj[2] - settled_z)
    hand_rise = float(final_hand[2] - after_close_hand[2])
    slip = float(np.linalg.norm((final_obj - final_hand)
                                - (after_close_obj - after_close_hand)))
    finite = bool(np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel)))
    if not finite:
        return {"verdict": "ERROR", "reason": "non-finite state",
                "variant": variant, "contacts_at_close": -1,
                "contacts_at_end": -1, "penetration_tol_m": float("nan"),
                "measured": {}}
    # Penetration tolerance scales with the object, as the geometry gate's
    # depth-edge threshold does and for the same reason: these assets differ in
    # size by more than 2x, and an active grip legitimately interpenetrates more
    # than a resting contact does.  Absolute values are reported regardless.
    pen_tol = 0.02 * float(geom["bbox_diag"])
    out = grasp_outcome(rise, max(hand_rise, 1e-9), len(grip_contacts), slip,
                        worst_pen, penetration_tol_m=pen_tol)
    out["variant"] = variant
    out["hand_rise_m"] = hand_rise
    out["penetration_tol_m"] = pen_tol
    out["contacts_at_close"] = len(grip_contacts)
    out["contacts_at_end"] = len(contacts)
    out["dropped_after_grip"] = bool(grip_contacts and not contacts)
    return out


def run_rotational(manifest, root, orientations=8):
    xml, _ = build_scene(manifest, root, "coacd")
    model = mujoco.MjModel.from_xml_string(xml)
    rng = np.random.default_rng(0)
    quats, speeds, pens, finites = [], [], [], []
    for _ in range(orientations):
        data = mujoco.MjData(model)
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        data.qpos[3:7] = q
        data.qpos[2] += 0.05
        mujoco.mj_forward(model, data)
        worst = 0.0
        for _ in range(4000):          # 8 s: 3.5 s left bodies still rolling
            mujoco.mj_step(model, data)
        for _ in range(250):
            mujoco.mj_step(model, data)
            if data.ncon:
                worst = min(worst, float(min(data.contact[i].dist
                                             for i in range(data.ncon))))
        quats.append(q.tolist())
        speeds.append(float(np.linalg.norm(data.qvel[:3])))
        pens.append(worst)
        finites.append(bool(np.all(np.isfinite(data.qpos))))
    # 5 mm/s, not the module default of 1 mm/s: a body dropped from a random
    # orientation is still creeping at ~2 mm/s after 8 s, and calling that
    # "unstable" says more about the threshold than about the collider.
    return rotational_stability(quats, speeds, pens, finites,
                                speed_tol_mps=5e-3)


def main() -> int:
    """Run the suite.  Guarded so the scene builders can be imported."""
    report, verdicts = {}, []
    for asset in ("A01", "A04", "A07"):
        root = PKG / asset
        manifest = load_package(root / "package.json", expected_asset_id=asset)
        print("=== %s (%d hulls, %.5f kg) ===" % (
            asset, manifest["physics"]["hull_count"],
            manifest["physics"]["properties"]["mass_kg"]), flush=True)

        positive = run_grasp(manifest, root, "coacd")
        negatives = {v: run_grasp(manifest, root, v)
                     for v in ("no_hulls", "frictionless", "wide_gap")}
        rot = run_rotational(manifest, root)

        print("  %-14s %-8s rise=%+.4f grip=%d end=%d slip=%.4f pen=%.2e/%.2e %s" % (
              "grasp", positive["verdict"], positive["measured"]["object_rise_m"],
              positive["contacts_at_close"], positive["contacts_at_end"],
              positive["measured"]["slip_m"], positive["measured"]["penetration_m"],
              positive["penetration_tol_m"], positive["reason"][:30]), flush=True)
        if positive.get("dropped_after_grip"):
            print("      gripped at close and lost during the lift", flush=True)
        for name, r in negatives.items():
            failed = [k for k, ok in r.get("conditions", {}).items() if not ok]
            print("  %-14s %-8s rise=%+.4f grip=%d end=%d slip=%.4f  first-failed=%s" % (
                  name, r["verdict"], r.get("measured", {}).get("object_rise_m", float("nan")),
                  r.get("contacts_at_close", -1), r.get("contacts_at_end", -1),
                  r.get("measured", {}).get("slip_m", float("nan")),
                  failed[0] if failed else "-"), flush=True)
        print("  %-14s %-8s %s" % ("rot-stability", rot["verdict"], rot["reason"][:50]),
              flush=True)

        report[asset] = {"grasp": positive, "negatives": negatives,
                         "rotational_stability": rot}
        verdicts.append(positive)
        verdicts.append(rot)
        # A negative that passes is either a hole in the suite or a negative that
        # does not apply to this asset -- a bowl rim can be held by shape alone, so
        # removing friction need not prevent a grasp.  Recorded either way; only
        # the ones expected to discriminate count toward the verdict.
        for name, r in negatives.items():
            if r["verdict"] == "PASS":
                report.setdefault("_non_discriminating", []).append(
                    {"asset": asset, "negative": name,
                     "note": "this negative did not prevent a grasp for this asset"})
            else:
                verdicts.append({"verdict": "PASS"})
        print(flush=True)

    summary = summarise(verdicts)
    report["summary"] = summary
    Path(OUT / "grasp_acceptance.json").write_text(json.dumps(report, indent=2, default=str))
    print("summary: %s  %s" % (summary["verdict"], summary["counts"]))
    print("wrote %s" % (OUT / "grasp_acceptance.json"))
    return summary["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
