#!/usr/bin/env python3
"""The real scene: a Panda, a table, and two dual-face assets on it.

Until now every appearance number in this project came from one asset alone on
black, one camera at a time.  A policy never sees that.  It sees an arm that
gets between the camera and the object, a second object that overlaps the
first, and a wrist camera whose view is mostly gripper.  Those are the three
situations where a rendering face that is merely *pretty* stops being *right*,
and none of them can occur in a single-asset render.

So this builds the scene where they do occur:

    the Panda's own MJCF (robosuite's, meshes and all) attached to a table,
    its gripper attached to the hand, a wrist camera riding the gripper,
    a fixed main camera, and TWO assets whose physics faces are the CoACD
    hulls from their asset packages and whose rendering faces are 3DGS.

Composition is MjSpec, not string templating: attaching the vendor's own XML
means the arm here is the arm the policy work uses, rather than a capsule
sketch of one that would make every occlusion number meaningless.

The scene is built once and returned with the names the caller needs -- there
is no second place that knows what the gripper body is called.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

ROBOSUITE = Path("/root/robosuite_assets")
PANDA_XML = ROBOSUITE / "robots/panda/robot.xml"
GRIPPER_XML = ROBOSUITE / "grippers/panda_gripper.xml"

# Panda joint 1's range, to check the angle unit rather than assume it.
PANDA_JOINT1_RANGE = 2.8973
PKG_ROOT = Path("/root/asset_packages")
RUN = Path("/root/stage1a_run")

# The table top, and with it the whole scene's vertical datum.
TABLE_TOP_Z = 0.40
TABLE_CENTRE = (0.62, 0.0)
TABLE_HALF = (0.32, 0.42)
TABLE_THICK = 0.02
ROBOT_BASE_Z = TABLE_TOP_Z

# robosuite's own Panda rest pose.
HOME_QPOS = (0.0, 0.19634, 0.0, -2.61799, 0.0, 2.94159, 0.78540)


@dataclass(frozen=True)
class SceneAsset:
    """One object in the scene, both faces."""
    asset_id: str
    body: str            # compiled body name of the physics face
    free_joint: str
    package: dict
    artifact: Path
    T_object_splat: np.ndarray
    bbox_min: np.ndarray
    bbox_max: np.ndarray
    place_xy: tuple
    yaw_deg: float


@dataclass(frozen=True)
class Scene:
    model: mujoco.MjModel
    assets: tuple
    arm_joints: tuple
    arm_qadr: np.ndarray
    arm_vadr: np.ndarray
    arm_ctrl: np.ndarray
    finger_ctrl: np.ndarray
    grip_site: str
    hand_body: str
    main_camera: str
    wrist_camera: str
    xml: str


def _radian_copy(path: Path) -> Path:
    """robosuite's fragments declare no ``<compiler>``, so MuJoCo reads their
    joint ranges as DEGREES.

    They are radians.  Loaded as-is, every Panda joint limit shrinks by 57.3x
    -- joint 1 becomes +-0.0506 rad -- and the arm cannot move: an IK solver
    then returns the home pose for every target and looks merely "unconverged"
    rather than broken.  The copy is written beside the original so the mesh
    paths inside it still resolve.
    """
    out = path.with_name(path.stem + "_radian.xml")
    text = path.read_text()
    if "<compiler" in text:
        raise RuntimeError("%s already declares a compiler; do not guess its units"
                           % path)
    head = text.index(">", text.index("<mujoco")) + 1
    out.write_text(text[:head] + '\n  <compiler angle="radian"/>' + text[head:])
    return out


def _provenance(asset_id: str) -> dict:
    return json.loads((RUN / "canonical_asset" / asset_id / "provenance.json").read_text())


def _asset_spec(asset_id: str):
    return mujoco.MjSpec.from_file(str(PKG_ROOT / asset_id / ("%s.xml" % asset_id)))


def m_range_ok(model, joint_id, tol: float = 1e-3) -> bool:
    lo, hi = model.jnt_range[joint_id]
    return (abs(lo + PANDA_JOINT1_RANGE) < tol) and (abs(hi - PANDA_JOINT1_RANGE) < tol)


def build(placements=(("A04", (0.55, -0.12), 0.0), ("A07", (0.68, 0.10), 35.0)),
          width=640, height=480) -> Scene:
    """Compose the scene and compile it.

    ``placements`` is (asset_id, (x, y), yaw_deg); each object is dropped so
    its own bounding box rests on the table top rather than at an assumed
    height, because the two pilot assets differ in size by more than 2x.
    """
    world = mujoco.MjSpec()
    world.compiler.degree = False
    world.option.timestep = 0.002
    world.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST

    wb = world.worldbody
    wb.add_light(pos=[0.4, -0.4, 2.2], dir=[-0.1, 0.15, -1.0],
                 type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
                 diffuse=[0.55, 0.55, 0.55], specular=[0.1, 0.1, 0.1])
    wb.add_light(pos=[1.2, 0.8, 1.8], dir=[-0.5, -0.4, -1.0],
                 type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
                 diffuse=[0.35, 0.35, 0.35], specular=[0.05, 0.05, 0.05])
    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE,
                size=[4.0, 4.0, 0.05], pos=[0, 0, 0],
                rgba=[0.30, 0.32, 0.35, 1.0])
    # table: a top slab plus a pedestal the arm is bolted to
    wb.add_geom(name="table_top", type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[TABLE_HALF[0], TABLE_HALF[1], TABLE_THICK],
                pos=[TABLE_CENTRE[0], TABLE_CENTRE[1], TABLE_TOP_Z - TABLE_THICK],
                rgba=[0.72, 0.66, 0.55, 1.0], friction=[1.0, 0.02, 0.001])
    for sx in (-1, 1):
        for sy in (-1, 1):
            wb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX,
                        size=[0.02, 0.02, (TABLE_TOP_Z - 2 * TABLE_THICK) / 2],
                        pos=[TABLE_CENTRE[0] + sx * (TABLE_HALF[0] - 0.04),
                             TABLE_CENTRE[1] + sy * (TABLE_HALF[1] - 0.04),
                             (TABLE_TOP_Z - 2 * TABLE_THICK) / 2],
                        rgba=[0.45, 0.40, 0.34, 1.0], contype=0, conaffinity=0)
    wb.add_geom(name="pedestal", type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[0.10, 0.10, ROBOT_BASE_Z / 2],
                pos=[0, 0, ROBOT_BASE_Z / 2], rgba=[0.25, 0.26, 0.28, 1.0])

    # the main camera: fixed, off to the side, seeing table, arm and objects
    eye = np.array([1.14, -0.78, 0.88])
    target = np.array([0.60, -0.04, 0.46])
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    # MuJoCo camera looks down -z with +x right and +y up
    wb.add_camera(name="main", pos=eye.tolist(), fovy=38.0,
                  xyaxes=[*right, *up])

    # --- the arm -----------------------------------------------------------
    panda = mujoco.MjSpec.from_file(str(_radian_copy(PANDA_XML)))
    base_frame = wb.add_frame(pos=[0, 0, ROBOT_BASE_Z])
    base_frame.attach_body(panda.body("base"), "rb_", "")

    gripper = mujoco.MjSpec.from_file(str(_radian_copy(GRIPPER_XML)))
    hand = world.body("rb_right_hand")
    hand_frame = hand.add_frame(pos=[0, 0, 0])
    hand_frame.attach_body(gripper.body("right_gripper"), "rg_", "")

    # The wrist camera is robosuite's own ``eye_in_hand`` -- already inside the
    # hand body, already calibrated to point out of the fingers.  Adding a
    # second one here would mean inventing an extrinsic and then trusting it.

    # --- the objects -------------------------------------------------------
    assets = []
    for asset_id, xy, yaw in placements:
        prov = _provenance(asset_id)
        bmin = np.array(prov["bbox_min_m"], float)
        bmax = np.array(prov["bbox_max_m"], float)
        z = TABLE_TOP_Z - float(bmin[2]) + 0.002
        half = np.radians(yaw) / 2.0
        spec = _asset_spec(asset_id)
        frame = wb.add_frame(pos=[xy[0], xy[1], z],
                             quat=[np.cos(half), 0.0, 0.0, np.sin(half)])
        frame.attach_body(spec.body(asset_id), "", "")
        pkg = json.loads((PKG_ROOT / asset_id / "package.json").read_text())
        art = Path(pkg["appearance"]["artifact"]["path"])
        art = art if art.is_absolute() else PKG_ROOT / asset_id / art
        assets.append(SceneAsset(
            asset_id=asset_id, body=asset_id, free_joint="%s_free" % asset_id,
            package=pkg, artifact=art,
            T_object_splat=np.asarray(pkg["appearance"]["T_object_splat"], float),
            bbox_min=bmin, bbox_max=bmax, place_xy=xy, yaw_deg=yaw))

    model = world.compile()
    xml = world.to_xml()

    names = lambda kind, n: [mujoco.mj_id2name(model, kind, i) for i in range(n)]  # noqa: E731
    jnames = names(mujoco.mjtObj.mjOBJ_JOINT, model.njnt)
    anames = names(mujoco.mjtObj.mjOBJ_ACTUATOR, model.nu)
    arm = tuple("rb_joint%d" % (i + 1) for i in range(7))
    for j in arm:
        if j not in jnames:
            raise RuntimeError("arm joint %s missing; joints are %s" % (j, jnames))
    qadr = np.array([model.jnt_qposadr[jnames.index(j)] for j in arm])
    vadr = np.array([model.jnt_dofadr[jnames.index(j)] for j in arm])
    j1 = jnames.index(arm[0])
    if not m_range_ok(model, j1):
        raise RuntimeError(
            "joint1 range is %s, expected +-%.4f rad: the arm XML was read in the "
            "wrong angle unit" % (model.jnt_range[j1], PANDA_JOINT1_RANGE))
    arm_ctrl, finger_ctrl = [], []
    for i, a in enumerate(anames):
        trn = model.actuator_trnid[i, 0]
        jn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, trn)
        (arm_ctrl if jn in arm else finger_ctrl).append(i)

    return Scene(model=model, assets=tuple(assets), arm_joints=arm,
                 arm_qadr=qadr, arm_vadr=vadr,
                 arm_ctrl=np.array(arm_ctrl), finger_ctrl=np.array(finger_ctrl),
                 grip_site="rg_grip_site", hand_body="rb_right_hand",
                 main_camera="main", wrist_camera="rb_eye_in_hand", xml=xml)


def render_options() -> mujoco.MjvOption:
    """Site markers off.

    The gripper carries frame-axis sites; left on, they draw coloured rods
    through the image that are not part of the scene and would be composited
    over as though they were geometry.
    """
    opt = mujoco.MjvOption()
    opt.sitegroup[:] = 0
    return opt


def settle(scene: Scene, seconds: float = 1.5) -> mujoco.MjData:
    """Put the arm at home and let the objects come to rest on the table."""
    m, d = scene.model, mujoco.MjData(scene.model)
    d.qpos[scene.arm_qadr] = HOME_QPOS
    mujoco.mj_forward(m, d)
    hold = np.array(HOME_QPOS)
    for _ in range(int(seconds / m.opt.timestep)):
        servo(scene, d, hold, grip=0.04)
        mujoco.mj_step(m, d)
    return d


def servo(scene: Scene, d: mujoco.MjData, q_des, grip: float,
          kp: float = 220.0, kv: float = 26.0) -> None:
    """Computed-torque hold: PD plus the model's own bias forces.

    The bias term is what keeps this honest -- without gravity compensation a
    PD gain high enough to hold the arm up would also make every contact with
    the objects a hammer blow.
    """
    m = scene.model
    q = d.qpos[scene.arm_qadr]
    v = d.qvel[scene.arm_vadr]
    tau = kp * (np.asarray(q_des) - q) - kv * v + d.qfrc_bias[scene.arm_vadr]
    d.ctrl[scene.arm_ctrl] = tau
    if scene.finger_ctrl.size:
        d.ctrl[scene.finger_ctrl] = grip


def ik(scene: Scene, d: mujoco.MjData, target_xyz, q0=None, iters: int = 400,
       damping: float = 0.12, step: float = 0.6, tol: float = 2e-3):
    """Damped least squares on the gripper site, in a scratch MjData.

    Returns (qpos_arm, achieved_xyz, error_m).  Nothing here touches the
    simulated state: IK is a question about kinematics, and answering it by
    stepping the real scene would silently move the objects.
    """
    m = scene.model
    scratch = mujoco.MjData(m)
    scratch.qpos[:] = d.qpos
    q = np.array(HOME_QPOS if q0 is None else q0, float)
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, scene.grip_site)
    if sid < 0:
        raise RuntimeError("grip site %s not found" % scene.grip_site)
    jacp = np.zeros((3, m.nv))
    jacr = np.zeros((3, m.nv))
    target = np.asarray(target_xyz, float)
    ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)
           for j in scene.arm_joints]
    if not all(m.jnt_limited[i] for i in ids):
        raise RuntimeError("an arm joint is unlimited; clipping to its range would "
                           "silently pin the solver at zero")
    lo = m.jnt_range[ids]
    for _ in range(iters):
        scratch.qpos[scene.arm_qadr] = q
        mujoco.mj_kinematics(m, scratch)
        mujoco.mj_comPos(m, scratch)
        err = target - scratch.site_xpos[sid]
        if np.linalg.norm(err) < tol:
            break
        mujoco.mj_jacSite(m, scratch, jacp, jacr, sid)
        J = jacp[:, scene.arm_vadr]
        dq = J.T @ np.linalg.solve(J @ J.T + damping ** 2 * np.eye(3), err)
        q = np.clip(q + step * dq, lo[:, 0], lo[:, 1])
    scratch.qpos[scene.arm_qadr] = q
    mujoco.mj_kinematics(m, scratch)
    return q, scratch.site_xpos[sid].copy(), float(np.linalg.norm(
        target - scratch.site_xpos[sid]))


def main() -> None:
    scene = build()
    m = scene.model
    print("compiled: nq=%d nv=%d nu=%d nbody=%d ngeom=%d ncam=%d" % (
        m.nq, m.nv, m.nu, m.nbody, m.ngeom, m.ncam))
    print("arm ctrl indices", scene.arm_ctrl, "finger", scene.finger_ctrl)
    print("cameras", [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_CAMERA, i)
                      for i in range(m.ncam)])
    print("actuator types", [int(m.actuator_gaintype[i]) for i in range(m.nu)])
    d = settle(scene)
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, scene.grip_site)
    print("grip site at home:", np.round(d.site_xpos[sid], 4))
    for a in scene.assets:
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, a.body)
        print("%s rest pos %s  (placed %s, bbox z %.4f..%.4f)" % (
            a.asset_id, np.round(d.xpos[bid], 4), a.place_xy,
            a.bbox_min[2], a.bbox_max[2]))
    for name in (scene.main_camera, scene.wrist_camera):
        r = mujoco.Renderer(m, 480, 640)
        r.update_scene(d, camera=name, scene_option=render_options())
        img = r.render()
        r.close()
        from PIL import Image
        tag = "main" if name == scene.main_camera else "wrist"
        Image.fromarray(img).save("/root/w2_scene/probe_%s.png" % tag)
        print("wrote probe_%s.png (%s)  mean=%.1f" % (tag, name, img.mean()))
    Path("/root/w2_scene/scene.xml").write_text(scene.xml)
    print("wrote scene.xml (%d bytes)" % len(scene.xml))


if __name__ == "__main__":
    main()
