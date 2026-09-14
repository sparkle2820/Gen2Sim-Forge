#!/usr/bin/env python3
"""W2 closing: one episode of the real scene, both cameras, both faces.

Everything before this rendered one asset, alone, on black.  This runs the
scene a policy would actually be handed -- a Panda, a table, two objects --
and asks the question those single-asset renders cannot:

    when the arm gets between the camera and the object, does the rendering
    face go BEHIND it, or does it float in front of the gripper holding it?

and its second form, which no robot can cause:

    when one object stands in front of another, does the nearer rendering
    face hide the farther one?

Both are answered per frame and per object, by comparing the 3DGS depth
against the scene's own depth, and the answer is written out three ways: as
numbers, as a composited video, and as the diagnostic panel that shows which
pixels were hidden by what.  A picture alone would not distinguish "correctly
occluded" from "failed to render".

The occluders are separated on purpose.  "Hidden by the robot" and "hidden by
the other object" are different code paths -- one compares against a
rasterised depth buffer, the other against a second gaussian field -- and a
single occluded-fraction number would let one of them be broken silently.

Placement is derived from the camera, not typed in: the second object is put
on the ray from the main camera through the first, so the overlap exists by
construction rather than by a lucky guess at coordinates.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, "/root")
sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline")
sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline/appearance")
import _modpath  # noqa: F401
_modpath.setup()
import w2_scene  # noqa: E402
from appearance_gsplat_artifact import COLOR_DIRECT_RGB, file_sha256  # noqa: E402
from appearance_manifest import AppearanceAssetManifest  # noqa: E402
from appearance_recorder import (  # noqa: E402
    PairedCameraRecord, PairedFrameRecord, PairedRolloutRecorder,
    iter_paired_frames, load_recorder_manifest)
from appearance_renderer import (  # noqa: E402
    AppearanceInstancePose, CameraSpec, FrameStamp, PhysicsSnapshot)
from asset_package import load_package  # noqa: E402
from gsplat_renderer import GsplatAppearanceRenderer, ensure_backend  # noqa: E402
from scene_composition import composite, occlusion_report  # noqa: E402

OUT = Path("/root/w2_episode")
OUT.mkdir(exist_ok=True)
PKG_ROOT = Path("/root/asset_packages")
W, H = 640, 480
FPS = 25
CAPTURE_EVERY = 20          # physics steps between captures (0.04 s at 2 ms)
GRASP_TARGET = "A07"        # the asset W1c found graspable (10/18 poses)
FRONT_ASSET = "A04"         # the one placed between camera and target
ALPHA_FLOOR = 0.5


# ---------------------------------------------------------------- geometry --
def body_transform(m, d, body_name: str) -> np.ndarray:
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if bid < 0:
        raise RuntimeError("body %s not found" % body_name)
    T = np.eye(4)
    T[:3, :3] = np.asarray(d.xmat[bid]).reshape(3, 3)
    T[:3, 3] = d.xpos[bid]
    return T


def camera_spec(m, d, name: str, role: str, frame: FrameStamp) -> CameraSpec:
    """The MuJoCo camera as the appearance contract wants it.

    MuJoCo's camera frame already looks down -z with +y up, which is what
    ``mujoco_opengl_c2w`` means, so the rotation is used as-is; inventing a
    flip here is the classic way to get a picture that is upside down in a
    way nobody notices until the policy fails.
    """
    cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, name)
    if cid < 0:
        raise RuntimeError("camera %s not found" % name)
    T = np.eye(4)
    T[:3, :3] = np.asarray(d.cam_xmat[cid]).reshape(3, 3)
    T[:3, 3] = d.cam_xpos[cid]
    return CameraSpec(
        frame=frame, camera_role=role, camera_name=name, width=W, height=H,
        vertical_fov_degrees=float(m.cam_fovy[cid]),
        near_m=float(m.stat.extent * m.vis.map.znear),
        far_m=float(m.stat.extent * m.vis.map.zfar),
        T_world_camera=tuple(tuple(float(v) for v in row) for row in T),
        camera_convention="mujoco_opengl_c2w",
        raster_convention="top_left_hwc_uint8")


def project(cam: CameraSpec, point_world) -> np.ndarray:
    """World point to pixel, in the camera the appearance contract describes.

    MuJoCo's camera looks down its own -z, so the depth of a point in front of
    the lens is -z_camera; using +z here would put every object behind the
    camera and the check below would compare two kinds of nothing.
    """
    T = np.asarray(cam.T_world_camera, float)
    rel = np.asarray(point_world, float) - T[:3, 3]
    p = T[:3, :3].T @ rel
    depth = -p[2]
    f = 0.5 * cam.height / np.tan(np.radians(cam.vertical_fov_degrees) * 0.5)
    return np.array([cam.width * 0.5 + f * p[0] / depth,
                     cam.height * 0.5 - f * p[1] / depth])


def alpha_centroid(alpha: np.ndarray, floor: float) -> np.ndarray:
    valid = alpha >= floor
    if not valid.any():
        return np.array([np.nan, np.nan])
    ys, xs = np.nonzero(valid)
    return np.array([xs.mean(), ys.mean()])


class NativeRenderer:
    """MuJoCo RGB and depth, with the objects' own visual meshes switched off.

    That switch is the whole point: the rendering face REPLACES the canonical
    mesh, so leaving the mesh in the native pass would composite a 3DGS object
    on top of a picture of itself and every occlusion number would be measured
    against the wrong surface.
    """

    def __init__(self, model):
        self.model = model
        self.renderer = mujoco.Renderer(model, H, W)
        self.far = float(model.stat.extent * model.vis.map.zfar)
        self.with_objects = w2_scene.render_options()
        self.without_objects = w2_scene.render_options()
        self.without_objects.geomgroup[2] = 0    # object visual meshes
        self.without_objects.geomgroup[3] = 0    # object collision hulls

    def render(self, data, camera: str, objects: bool):
        opt = self.with_objects if objects else self.without_objects
        self.renderer.disable_depth_rendering()
        self.renderer.update_scene(data, camera=camera, scene_option=opt)
        rgb = self.renderer.render().copy()
        self.renderer.enable_depth_rendering()
        self.renderer.update_scene(data, camera=camera, scene_option=opt)
        depth = self.renderer.render().copy()
        self.renderer.disable_depth_rendering()
        # MuJoCo writes the far plane where nothing was hit; the compositing
        # contract says 0 there, and 0 is what "infinitely far" is spelled as
        depth = np.where(depth >= self.far * 0.999, 0.0, depth).astype(np.float32)
        return rgb, depth

    def close(self):
        self.renderer.close()


def manifest_for(asset_id: str, package: dict, artifact: Path):
    with np.load(artifact) as a:
        n = int(a["means_splat_m"].shape[0])
    return AppearanceAssetManifest(
        schema_version=1, base_key=asset_id, kind="gaussian_splat",
        artifact_uri="artifact://%s" % artifact.name,
        artifact_sha256=file_sha256(artifact),
        producer="stage1a_gs_r0", producer_version="dense300",
        config_sha256="0" * 64, source="pilot", license="internal",
        redistribution="none", point_count=n, sh_degree=0,
        storage_format="gsplat_npz_v2", length_unit="m",
        T_object_splat=tuple(tuple(float(v) for v in row)
                             for row in package["appearance"]["T_object_splat"]),
        camera_convention="mujoco_opengl_c2w",
        training_view_manifest_sha256="0" * 64, qa_status="PASS",
        qa_reasons=(), qa_report_sha256="0" * 64)


# ------------------------------------------------------------------ drawing --
def label(img: np.ndarray, text: str) -> np.ndarray:
    out = Image.fromarray(img.copy())
    draw = ImageDraw.Draw(out)
    draw.rectangle([0, 0, 8 + 7 * len(text), 18], fill=(0, 0, 0))
    draw.text((4, 4), text, fill=(255, 255, 120))
    return np.asarray(out)


def panel(tiles) -> np.ndarray:
    top = np.concatenate([tiles[0], tiles[1]], axis=1)
    bottom = np.concatenate([tiles[2], tiles[3]], axis=1)
    return np.concatenate([top, bottom], axis=0)


def annotate(img: np.ndarray, per_asset: dict) -> np.ndarray:
    """Put the frame's own occlusion counts on the frame.

    A composited video is exactly the artefact where a viewer cannot tell a
    correct occlusion from a failed render, so the numbers travel with it.
    """
    out = Image.fromarray(img.copy())
    draw = ImageDraw.Draw(out)
    lines = ["%s  visible %d/%d   hidden: robot %d  other asset %d" % (
        k, v["visible_pixels"], v["asset_pixels"], v["hidden_by_scene_px"],
        v["hidden_by_other_asset_px"]) for k, v in sorted(per_asset.items())]
    draw.rectangle([0, img.shape[0] - 8 - 14 * len(lines), 430, img.shape[0]],
                   fill=(0, 0, 0))
    for i, line in enumerate(lines):
        draw.text((4, img.shape[0] - 4 - 14 * (len(lines) - i)), line,
                  fill=(255, 255, 120))
    return np.asarray(out)


def occlusion_image(native_rgb, layers) -> np.ndarray:
    """Green where the rendering face is visible, red where the scene hides it,
    blue where another rendering face hides it."""
    out = (native_rgb.astype(np.float32) * 0.35).astype(np.uint8)
    for lay in layers:
        out[lay["visible"]] = (60, 230, 90)
        out[lay["hidden_by_scene"]] = (235, 70, 60)
        out[lay["hidden_by_other_asset"]] = (80, 140, 255)
    return out


# --------------------------------------------------------------------- main --
def main() -> None:
    ensure_backend()
    t_start = time.time()

    # --- placement derived from the main camera, not typed in ---------------
    probe = w2_scene.build()
    cid = mujoco.mj_name2id(probe.model, mujoco.mjtObj.mjOBJ_CAMERA, probe.main_camera)
    eye = np.array(probe.model.cam_pos[cid], float)
    # Both objects start clearly apart and clearly visible.  The GS-on-GS
    # occlusion is then CARRIED into place by the arm, which is the stronger
    # test: a static overlap could be produced by any fixed transform, while a
    # carried one only lines up if the rendering face is tracking the physics
    # pose every frame.
    # A07 is the shallow bowl: wide, low, and the thing that gets pushed,
    # because the first attempt tipped the tall mug 0.07 m and a toppled
    # object makes an honest physics outcome look like a broken renderer.
    target_xy = np.array([0.575, -0.265])
    front_xy = np.array([0.600, 0.030])
    placements = ((GRASP_TARGET, tuple(target_xy), 0.0),
                  (FRONT_ASSET, tuple(front_xy), 20.0))
    print("main camera at %s" % np.round(eye, 3))
    print("%s (grasp target) at %s; %s (occlusion subject) at %s"
          % (GRASP_TARGET, np.round(target_xy, 3), FRONT_ASSET,
             np.round(front_xy, 3)), flush=True)

    scene = w2_scene.build(placements=placements)
    m = scene.model
    print("ctrlrange of finger actuators:",
          [tuple(np.round(m.actuator_ctrlrange[i], 4)) for i in scene.finger_ctrl])

    by_id = {a.asset_id: a for a in scene.assets}
    renderers, manifests = {}, {}
    for a in scene.assets:
        pkg = load_package(PKG_ROOT / a.asset_id / "package.json",
                           expected_asset_id=a.asset_id)
        manifests[a.asset_id] = manifest_for(a.asset_id, pkg, a.artifact)
        renderers[a.asset_id] = GsplatAppearanceRenderer(
            lambda uri, p=a.artifact: p, assume_color_encoding=COLOR_DIRECT_RGB)

    data = w2_scene.settle(scene)
    native = NativeRenderer(m)

    # --- waypoints ----------------------------------------------------------
    tgt = by_id[GRASP_TARGET]
    front = by_id[FRONT_ASSET]
    tid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, tgt.body)
    fid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, front.body)
    tgt_pos = data.xpos[tid].copy()
    front_pos = data.xpos[fid].copy()
    grasp_z = float(tgt_pos[2] + 0.55 * (tgt.bbox_max[2] - tgt.bbox_min[2]))
    # the point between the main camera and the FRONT object: standing here the
    # gripper must hide part of that object's rendering face
    def toward_camera(point, distance):
        """A point `distance` metres from `point` along the ray to the camera."""
        ray = eye - point
        return point + distance * ray / np.linalg.norm(ray)

    front_h = float(front.bbox_max[2] - front.bbox_min[2])
    tgt_h = float(tgt.bbox_max[2] - tgt.bbox_min[2])
    front_mid = front_pos + np.array([0, 0, 0.5 * front_h])
    tgt_mid = tgt_pos + np.array([0, 0, 0.5 * tgt_h])

    # Where the bowl has to end up for its rendering face to cover the mug's:
    # on the main camera's ray through the mug, 0.11 m nearer the lens -- far
    # enough apart that the two never touch (their radii sum to ~0.105 m).
    # The bowl is short, so it covers the mug's lower half and leaves the rim
    # visible: a partial occlusion has a boundary, and a boundary is what
    # shows the ordering is being computed rather than guessed.
    # Clearance from the two footprints, not from a guess.  The guess was
    # 0.11 m; the bowl's own radius is most of that, so the push ended as a
    # collision that shoved the bowl 0.30 m and knocked the mug over.
    radius = lambda a: 0.5 * float(max(a.bbox_max[0] - a.bbox_min[0],  # noqa: E731
                                       a.bbox_max[1] - a.bbox_min[1]))
    clearance = radius(tgt) + radius(front) + 0.035
    print("footprint radii: %s %.3f m, %s %.3f m -> clearance %.3f m" % (
        tgt.asset_id, radius(tgt), front.asset_id, radius(front), clearance),
        flush=True)
    push_to_xy = toward_camera(front_pos, clearance)[:2]
    push_vec = push_to_xy - tgt_pos[:2]
    push_dir = push_vec / np.linalg.norm(push_vec)
    stand_off = 0.085                      # bowl radius plus a finger
    push_z = w2_scene.TABLE_TOP_Z + 0.5 * tgt_h
    push_start = np.array([tgt_pos[0] - stand_off * push_dir[0],
                           tgt_pos[1] - stand_off * push_dir[1], push_z])
    # Stop SHORT and push SLOWLY.  Measured: a 1.4 s push over a 0.2 m span
    # left the bowl coasting another ~0.07 m on a slab whose sliding friction
    # is 0.02, and the coast ended as a collision with the mug.  The gripper
    # therefore stops 0.06 m before the intended resting place and takes 2.4 s
    # to get there; the bowl covers the rest on its own.
    coast = 0.06
    push_end = np.array([push_to_xy[0] - coast * push_dir[0],
                         push_to_xy[1] - coast * push_dir[1], push_z])
    # The sweep passes close to the LENS, not close to the object: a hand
    # 0.13 m in front of a mug covered a third of it, because what decides the
    # occluded area is the hand's angular size, and that grows as it nears the
    # camera.  0.24 m puts the gripper about twice as wide in the image.
    sweep_a = toward_camera(front_mid + np.array([0, 0, 0.01]), 0.24)
    sweep_b = toward_camera(np.array([tgt_pos[0], tgt_pos[1],
                                      w2_scene.TABLE_TOP_Z + 0.05]), 0.24)
    for p in (sweep_a, sweep_b):
        p[2] = max(p[2], w2_scene.TABLE_TOP_Z + 0.055)
    print("push %s -> %s (%.3f m), gripper %s -> %s" % (
        np.round(tgt_pos[:2], 3), np.round(push_to_xy, 3),
        float(np.linalg.norm(push_vec)), np.round(push_start, 3),
        np.round(push_end, 3)), flush=True)

    legs = [
        # 1. the grasp W1c measured: it succeeds in 10 of 18 poses, so the
        #    honest thing is to attempt it and report what physics did
        ("approach", np.array([tgt_pos[0], tgt_pos[1], grasp_z + 0.18]), 0.04, 1.0),
        ("descend", np.array([tgt_pos[0], tgt_pos[1], grasp_z]), 0.04, 0.9),
        ("close", np.array([tgt_pos[0], tgt_pos[1], grasp_z]), 0.0, 0.6),
        ("lift", np.array([tgt_pos[0], tgt_pos[1], grasp_z + 0.14]), 0.0, 0.8),
        ("release", np.array([tgt_pos[0], tgt_pos[1], grasp_z + 0.14]), 0.04, 0.4),
        ("retract", np.array([tgt_pos[0], tgt_pos[1], grasp_z + 0.22]), 0.0, 0.7),
        # 2. the push, which does not depend on a grasp holding: contact moves
        #    the mug, and the rendering face has to move with it
        ("to_push_start", push_start + np.array([0, 0, 0.14]), 0.0, 1.1),
        ("push_descend", push_start, 0.0, 0.7),
        ("push", push_end, 0.0, 2.4),
        ("push_retract", push_end + np.array([0, 0, 0.16]), 0.0, 0.7),
        # 3. a sweep between the camera and both objects
        ("sweep_to_mug", sweep_a, 0.0, 1.2),
        ("sweep_to_bowl", sweep_b, 0.0, 1.4),
        ("home", np.array([tgt_pos[0], tgt_pos[1], grasp_z + 0.22]), 0.04, 1.0),
    ]
    q_prev = np.array(w2_scene.HOME_QPOS)
    plan = []
    for name, xyz, grip, seconds in legs:
        q, reached, err = w2_scene.ik(scene, data, xyz, q0=q_prev)
        plan.append({"leg": name, "target": xyz.tolist(), "reached": reached.tolist(),
                     "ik_error_m": err, "grip": grip, "seconds": seconds,
                     "q": q.tolist()})
        print("  IK %-15s target %s -> %s  err %.4f m" % (
            name, np.round(xyz, 3), np.round(reached, 3), err), flush=True)
        q_prev = q

    # --- roll out and capture ----------------------------------------------
    frames = {"main": [], "wrist": [], "panel": []}
    metrics, records = [], []
    q_from = np.array(w2_scene.HOME_QPOS)
    grip_from = 0.04
    step_i, capture_i = 0, 0
    finger_open = [float(m.actuator_ctrlrange[i][np.argmax(np.abs(
        m.actuator_ctrlrange[i]))]) for i in scene.finger_ctrl]

    recorder = PairedRolloutRecorder(
        OUT / "bundle", run_id="w2-real-scene", worker_index=0,
        expected_world_indices=[0], physics_substeps_per_control=1,
        expected_renderer_backend="gsplat_cuda")
    digest = "1" * 64

    for leg in plan:
        q_to = np.array(leg["q"])
        grip_to = leg["grip"]
        n_steps = int(leg["seconds"] / m.opt.timestep)
        for k in range(n_steps):
            s = (k + 1) / n_steps
            smooth = s * s * (3.0 - 2.0 * s)
            q_des = q_from + smooth * (q_to - q_from)
            grip = grip_from + smooth * (grip_to - grip_from)
            w2_scene.servo(scene, data, q_des, grip=grip)
            if scene.finger_ctrl.size:
                for j, ai in enumerate(scene.finger_ctrl):
                    data.ctrl[ai] = finger_open[j] * (grip / 0.04)
            mujoco.mj_step(m, data)
            step_i += 1
            if step_i % CAPTURE_EVERY:
                continue

            frame = FrameStamp(
                world_index=0, task_slot=0, state_id="w2_real_scene",
                episode_index=0, control_step=capture_i, physics_substep=0,
                sim_time_s=float(data.time), sample_phase="post_physics_substep")
            poses = tuple(AppearanceInstancePose(
                instance_key=a.asset_id + "_1", base_key=a.asset_id,
                T_world_base=tuple(tuple(float(v) for v in row)
                                   for row in body_transform(m, data, a.body)))
                for a in scene.assets)
            snapshot = PhysicsSnapshot(
                frame=frame, qpos=tuple(float(v) for v in data.qpos),
                qvel=tuple(float(v) for v in data.qvel), instance_poses=poses,
                contacts=(), reward=0.0, predicate_vector=(True,))

            per_camera, row = {}, {"control_step": capture_i,
                                   "sim_time_s": float(data.time), "leg": leg["leg"],
                                   "object_z_m": {a.asset_id: float(
                                       data.xpos[mujoco.mj_name2id(
                                           m, mujoco.mjtObj.mjOBJ_BODY, a.body)][2])
                                       for a in scene.assets}}
            for role, cam_name in (("main", scene.main_camera),
                                   ("wrist", scene.wrist_camera)):
                cam = camera_spec(m, data, cam_name, role, frame)
                nat_rgb, nat_depth = native.render(data, cam_name, objects=False)
                ref_rgb, _ = native.render(data, cam_name, objects=True)

                gs = {}
                for a in scene.assets:
                    out = renderers[a.asset_id].render(snapshot, cam,
                                                       manifests[a.asset_id])
                    gs[a.asset_id] = {
                        "rgb": np.asarray(out.rgb),
                        "depth": np.asarray(out.depth_m),
                        "alpha": np.asarray(out.alpha),
                        "rendered": out,
                    }

                # far to near, so partial coverage blends in painter order
                order = sorted(gs, key=lambda k: -np.median(
                    gs[k]["depth"][gs[k]["alpha"] >= ALPHA_FLOOR])
                    if (gs[k]["alpha"] >= ALPHA_FLOOR).any() else -np.inf)
                comp_rgb, comp_depth = nat_rgb, nat_depth
                gs_only = np.zeros_like(nat_rgb)
                gs_only_depth = np.zeros_like(nat_depth)
                for key in order:
                    g = gs[key]
                    c = composite(g["rgb"], g["depth"], g["alpha"], comp_rgb,
                                  comp_depth, alpha_floor=ALPHA_FLOOR)
                    comp_rgb, comp_depth = c["rgb"], c["depth_m"]
                    c2 = composite(g["rgb"], g["depth"], g["alpha"], gs_only,
                                   gs_only_depth, alpha_floor=ALPHA_FLOOR)
                    gs_only, gs_only_depth = c2["rgb"], c2["depth_m"]

                layers, per_asset = [], {}
                for key in gs:
                    g = gs[key]
                    valid = g["alpha"] >= ALPHA_FLOOR
                    scene_d = np.where(nat_depth > 0, nat_depth, np.inf)
                    hidden_scene = valid & (g["depth"] > scene_d)
                    hidden_other = np.zeros_like(valid)
                    for other in gs:
                        if other == key:
                            continue
                        o = gs[other]
                        ov = o["alpha"] >= ALPHA_FLOOR
                        hidden_other |= valid & ov & (o["depth"] < g["depth"])
                    hidden_other &= ~hidden_scene
                    visible = valid & ~hidden_scene & ~hidden_other
                    layers.append({"visible": visible, "hidden_by_scene": hidden_scene,
                                   "hidden_by_other_asset": hidden_other})
                    rep = occlusion_report(g["alpha"], g["depth"], nat_depth,
                                           alpha_floor=ALPHA_FLOOR)
                    per_asset[key] = {
                        "asset_pixels": int(valid.sum()),
                        "visible_pixels": int(visible.sum()),
                        "hidden_by_scene_px": int(hidden_scene.sum()),
                        "hidden_by_other_asset_px": int(hidden_other.sum()),
                        "occluded_fraction": (
                            float((hidden_scene | hidden_other).sum() / valid.sum())
                            if valid.any() else None),
                        "report_verdict": rep["verdict"],
                    }
                # Does the rendering face MOVE with the physics pose?  Compare
                # how far the silhouette's centroid has travelled since frame 0
                # against how far the body's own origin has travelled, both in
                # pixels.  Absolute positions differ by a fixed offset (the
                # centroid of a silhouette is not the body origin); their
                # displacements do not, and a face that lagged or ignored the
                # pose would show it here.
                for key in gs:
                    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY,
                                            by_id[key].body)
                    c = alpha_centroid(gs[key]["alpha"], ALPHA_FLOOR)
                    p = project(cam, data.xpos[bid])
                    per_asset[key]["alpha_centroid_px"] = [float(v) for v in c]
                    per_asset[key]["projected_body_px"] = [float(v) for v in p]
                row[role] = per_asset
                per_camera[role] = {"cam": cam, "native": nat_rgb,
                                    "composite": comp_rgb,
                                    "appearance": gs[GRASP_TARGET]["rendered"]}

                if role == "main":
                    frames["main"].append(comp_rgb)
                    frames["panel"].append(panel([
                        label(ref_rgb, "native MuJoCo (canonical mesh)"),
                        label(gs_only, "3DGS faces only"),
                        label(comp_rgb, "composited by depth"),
                        annotate(label(occlusion_image(nat_rgb, layers),
                                       "green visible / red robot / blue other asset"),
                                 per_asset)]))
                else:
                    frames["wrist"].append(comp_rgb)

            metrics.append(row)
            records.append(PairedFrameRecord(
                snapshot=snapshot,
                cameras=tuple(PairedCameraRecord(
                    camera=per_camera[r]["cam"],
                    native_rgb=per_camera[r]["native"],
                    appearance=per_camera[r]["appearance"]) for r in ("main", "wrist")),
                physics_release_digest=digest, policy_digest=digest))
            recorder.record_batch(capture_index=capture_i, records=[records[-1]])
            capture_i += 1
        q_from, grip_from = q_to, grip_to

    native.close()
    manifest_path = recorder.finalize()
    print("recorder bundle published at %s" % manifest_path, flush=True)

    # --- videos -------------------------------------------------------------
    for name, seq in (("w2_scene_main", frames["main"]),
                      ("w2_scene_wrist", frames["wrist"]),
                      ("w2_scene_panel", frames["panel"])):
        path = OUT / (name + ".mp4")
        with imageio.get_writer(path, fps=FPS, quality=8,
                                macro_block_size=1) as writer:
            for img in seq:
                writer.append_data(img)
        print("wrote %s (%d frames, %.1f MB)" % (
            path.name, len(seq), path.stat().st_size / 1e6), flush=True)

    # --- key stills ---------------------------------------------------------
    def best(metric):
        vals = [metric(r) for r in metrics]
        return int(np.argmax(vals)), float(np.max(vals))

    def fraction(kind):
        def f(r):
            return max(v[kind] / v["asset_pixels"] if v["asset_pixels"] else 0.0
                       for v in r["main"].values())
        return f

    i_robot, v_robot = best(fraction("hidden_by_scene_px"))
    i_other, v_other = best(fraction("hidden_by_other_asset_px"))
    Image.fromarray(frames["panel"][i_robot]).save(OUT / "w2_gripper_occlusion.png")
    Image.fromarray(frames["panel"][i_other]).save(OUT / "w2_two_object_occlusion.png")
    Image.fromarray(frames["main"][0]).save(OUT / "w2_scene_overview.png")
    side = np.concatenate([label(frames["main"][i_robot], "main camera"),
                           label(frames["wrist"][i_robot], "wrist camera")], axis=1)
    Image.fromarray(side).save(OUT / "w2_main_vs_wrist.png")
    before_after = np.concatenate([
        label(frames["main"][0], "before the push: both faces clear"),
        label(frames["main"][-1], "after the push: the bowl is in front")], axis=1)
    Image.fromarray(before_after).save(OUT / "w2_push_before_after.png")
    Image.fromarray(frames["main"][i_other]).save(OUT / "w2_composite_clean.png")

    # Only the MAIN camera.  The identity being used -- that the silhouette
    # centroid and the body origin are separated by a constant offset, so
    # their DISPLACEMENTS agree -- holds only while the camera stays put.  The
    # wrist camera moves, the perspective changes, and the offset changes with
    # it; computing the same number there produced a 45 px "gap" that measures
    # nothing but the camera's own motion.
    tracking = {"note": ("fixed camera only: the centroid-minus-origin offset is "
                         "constant only for a camera that does not move")}
    for role in ("main",):
        tracking[role] = {}
        for a in scene.assets:
            c0 = np.array(metrics[0][role][a.asset_id]["alpha_centroid_px"])
            p0 = np.array(metrics[0][role][a.asset_id]["projected_body_px"])
            gaps = []
            for r in metrics:
                c = np.array(r[role][a.asset_id]["alpha_centroid_px"])
                p = np.array(r[role][a.asset_id]["projected_body_px"])
                if np.isnan(c).any():
                    continue
                gaps.append(float(np.linalg.norm((c - c0) - (p - p0))))
            travel = max(float(np.linalg.norm(
                np.array(r[role][a.asset_id]["projected_body_px"]) - p0))
                for r in metrics)
            tracking[role][a.asset_id] = {
                "frames": len(gaps),
                "body_travel_px": round(travel, 1),
                "max_gap_px": round(max(gaps), 2) if gaps else None,
                "median_gap_px": round(float(np.median(gaps)), 2) if gaps else None}
    print("rendering face vs physics pose, displacement gap in px:")
    for role in ("main",):
        for k, v in tracking[role].items():
            print("  %-5s %s travels %6.1f px | gap median %5.2f max %5.2f" % (
                role, k, v["body_travel_px"], v["median_gap_px"], v["max_gap_px"]),
                flush=True)

    z_series = {a.asset_id: [r["object_z_m"][a.asset_id] for r in metrics]
                for a in scene.assets}
    moved = {}
    for a in scene.assets:
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, a.body)
        moved[a.asset_id] = {
            "rise_m": round(max(z_series[a.asset_id]) - min(z_series[a.asset_id]), 4),
            "xy_displacement_m": round(float(np.linalg.norm(
                data.xpos[bid][:2] - np.array(a.place_xy))), 4)}
    print("object motion: %s" % json.dumps(moved), flush=True)

    summary = {
        "frames": len(metrics), "fps": FPS, "object_motion": moved,
        "pose_tracking_px": tracking,
        "placements": {a.asset_id: {"xy": list(a.place_xy), "yaw_deg": a.yaw_deg}
                       for a in scene.assets},
        "plan": plan,
        "max_robot_occlusion": {"control_step": i_robot, "pixels": v_robot,
                                "frame": metrics[i_robot]["main"]},
        "max_two_object_occlusion": {"control_step": i_other, "pixels": v_other,
                                     "frame": metrics[i_other]["main"]},
        "per_frame": metrics,
        "seconds": round(time.time() - t_start, 1),
    }
    (OUT / "w2_episode.json").write_text(json.dumps(summary, indent=1))

    # --- read the bundle back ----------------------------------------------
    man = load_recorder_manifest(OUT / "bundle")
    n = sum(1 for _ in iter_paired_frames(OUT / "bundle"))
    print("bundle: status=%s captures=%d frames=%d backend=%s; re-read %d frames"
          % (man.capture_status, man.capture_count, man.frame_count,
             man.renderer_backend, n), flush=True)

    print("\nmax robot occlusion at step %d: %s" % (i_robot,
          json.dumps(metrics[i_robot]["main"])), flush=True)
    print("max two-object occlusion at step %d: %s" % (i_other,
          json.dumps(metrics[i_other]["main"])), flush=True)
    print("total %.0f s" % (time.time() - t_start))


if __name__ == "__main__":
    main()
