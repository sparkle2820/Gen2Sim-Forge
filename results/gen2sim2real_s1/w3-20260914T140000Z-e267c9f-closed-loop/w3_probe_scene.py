"""W3 probe A: what the GS path needs from the real LIBERO task, measured.

Runs in ``openvla-oft`` (LIBERO + MJWarp, no gsplat).  It answers the four
facts the GS image path cannot be written without, and dumps the inputs a
gsplat render would need so the second probe can check the alignment in the
env that actually has gsplat:

  1. which body and which geoms are ``cream_cheese_1`` in libero_10/t1, and
     what render group they sit in -- the GS face REPLACES that mesh, so the
     native pass has to be able to drop it;
  2. whether MJWarp's renderer honours ``enabled_geom_groups`` well enough to
     drop exactly that object and nothing else;
  3. what MJWarp's depth buffer means -- camera-z or ray distance, and what
     ``depth_scale`` does to it.  W2c had to establish this for MuJoCo's
     rasteriser and the answer does not transfer to a different renderer;
  4. where the two policy cameras are in the world, with their intrinsics.

Nothing here is assumed from the CPU pipeline: this is a different renderer.
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("LIBERO_ROOT", "/root/openvla-oft/LIBERO")
os.environ.setdefault("MUJOCO_GL", "osmesa")
sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline")
import _modpath  # noqa: E402
_modpath.setup_remote()

import mujoco  # noqa: E402
import mujoco_warp as mjw  # noqa: E402
import numpy as np  # noqa: E402
import warp as wp  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from PIL import Image  # noqa: E402

import mjwarp_libero_env as mjwarp_env  # noqa: E402

OUT = Path("/root/w3_probe")
OUT.mkdir(exist_ok=True)
SUITE, TASK_ID, RES = "libero_10", 1, 256
TARGET = "cream_cheese_1"

cfg = OmegaConf.create({
    "task_specs": [{"suite": SUITE, "task_id": TASK_ID, "training_task_slot": 0}],
    "total_num_envs": 1, "max_episode_steps": 528,
    "max_steps_per_rollout_epoch": 528, "auto_reset": False,
    "ignore_terminations": False, "seed": 20260824, "group_size": 1,
    "is_eval": True, "physics_solver": "newton",
    "newton_pivot_floor": True, "freeze_worlds_on_success": True,
    "mjwarp_compatibility": "zero_box_mesh_margins",
    "use_fixed_reset_state_ids": True, "use_ordered_reset_state_ids": True,
    "use_rel_reward": True, "reward_mode": "predicate_progress",
    "reset_gripper_open": True, "nonfinite_guard": True,
    "nonfinite_detect_only": False, "nonfinite_summary_every": 100000,
    "init_params": {"camera_heights": RES, "camera_widths": RES},
})
env = mjwarp_env.MJWarpLiberoEnv(cfg, num_envs=1, seed_offset=0)
sub = env.subs[0]
mjm = sub.mjm
obs = env.reset(randomize=False)
report = {"suite": SUITE, "task_id": TASK_ID, "resolution": RES}

# ---------------------------------------------------------------- 1. object --
print("=== 1. the target object in the compiled scene ===")
bodies = [mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(mjm.nbody)]
cands = [b for b in bodies if b and "cream_cheese" in b]
print("  bodies matching cream_cheese:", cands)
body_name = TARGET if TARGET in bodies else (cands[0] if cands else None)
if body_name is None:
    raise SystemExit("no cream_cheese body in this scene")
bid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, body_name)
# every geom of that body and its descendants
def subtree(root):
    out = [root]
    changed = True
    while changed:
        changed = False
        for i in range(mjm.nbody):
            if int(mjm.body_parentid[i]) in out and i not in out:
                out.append(i)
                changed = True
    return out

ids = subtree(bid)
geoms = []
for g in range(mjm.ngeom):
    if int(mjm.geom_bodyid[g]) in ids:
        geoms.append({
            "geom_id": g,
            "name": mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_GEOM, g),
            "body": mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_BODY, int(mjm.geom_bodyid[g])),
            "group": int(mjm.geom_group[g]),
            "type": int(mjm.geom_type[g]),
            "contype": int(mjm.geom_contype[g]),
            "conaffinity": int(mjm.geom_conaffinity[g]),
        })
for g in geoms:
    print("  geom %-4d %-28s body=%-18s group=%d type=%d con=%d/%d" % (
        g["geom_id"], str(g["name"]), str(g["body"]), g["group"], g["type"],
        g["contype"], g["conaffinity"]))
report["target"] = {"body_name": body_name, "body_id": bid, "geoms": geoms}

groups = sorted({int(mjm.geom_group[g]) for g in range(mjm.ngeom)})
per_group = {gr: int((mjm.geom_group == gr).sum()) for gr in groups}
print("  geom groups in the whole scene:", per_group)
report["scene_geom_groups"] = per_group

# --------------------------------------------------------------- 2. cameras --
print()
print("=== 2. the policy cameras ===")
d = sub.env._d
warp_fields = [f for f in dir(d) if "cam" in f.lower() or "xpos" in f.lower()]
print("  warp Data fields with cam/xpos:", warp_fields)
cam_info = {}
for cam in ("agentview", "robot0_eye_in_hand"):
    cid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_CAMERA, cam)
    entry = {"camera_id": cid, "fovy_deg": float(mjm.cam_fovy[cid]),
             "body": mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_BODY,
                                       int(mjm.cam_bodyid[cid])),
             "mode": int(mjm.cam_mode[cid])}
    cam_info[cam] = entry
    print("  %-20s id=%d fovy=%.2f parent_body=%s mode=%d" % (
        cam, cid, entry["fovy_deg"], entry["body"], entry["mode"]))
report["cameras"] = cam_info
report["vis_map"] = {"znear": float(mjm.vis.map.znear), "zfar": float(mjm.vis.map.zfar),
                     "extent": float(mjm.stat.extent)}
print("  znear=%.4g zfar=%.4g extent=%.4g" % (
    mjm.vis.map.znear, mjm.vis.map.zfar, mjm.stat.extent))

# world poses: take them from a CPU forward on the same qpos
st = sub.env.observe(to_host=True)
qpos = np.asarray(st["qpos"][0], dtype=np.float64)
dc = mujoco.MjData(mjm)
dc.qpos[:] = qpos
mujoco.mj_forward(mjm, dc)
poses = {}
for cam, entry in cam_info.items():
    cid = entry["camera_id"]
    T = np.eye(4)
    T[:3, :3] = np.asarray(dc.cam_xmat[cid]).reshape(3, 3)
    T[:3, 3] = dc.cam_xpos[cid]
    poses[cam] = T.tolist()
    print("  %-20s eye=%s" % (cam, np.round(dc.cam_xpos[cid], 4)))
report["camera_T_world_camera"] = poses
T_obj = np.eye(4)
T_obj[:3, :3] = np.asarray(dc.xmat[bid]).reshape(3, 3)
T_obj[:3, 3] = dc.xpos[bid]
report["object_T_world_base"] = T_obj.tolist()
print("  %s at %s" % (body_name, np.round(dc.xpos[bid], 4)))

# ------------------------------------------------- 3. render with/without it --
print()
print("=== 3. dropping the object from the render, and the depth convention ===")
target_geoms = [g["geom_id"] for g in geoms if g["group"] == 1]
spare_group = max(groups) + 1
print("  moving %d group-1 geoms of %s to group %d (a visual attribute only)"
      % (len(target_geoms), body_name, spare_group))
orig_groups = mjm.geom_group.copy()
for g in target_geoms:
    mjm.geom_group[g] = spare_group

cam_active = [False] * mjm.ncam
for entry in cam_info.values():
    cam_active[entry["camera_id"]] = True
order = sorted(entry["camera_id"] for entry in cam_info.values())
report["render_camera_order"] = order


def render(groups_enabled, depth_scale=1.0):
    rc = mjw.create_render_context(
        mjm, nworld=1, cam_res=(RES, RES), render_rgb=True, render_depth=True,
        cam_active=cam_active, use_shadows=False,
        enabled_geom_groups=list(groups_enabled))
    mjw.refit_bvh(sub.env._m, sub.env._d, rc)
    mjw.render(sub.env._m, sub.env._d, rc)
    out = {}
    for slot, cid in enumerate(order):
        rgb = wp.zeros((1, RES, RES), dtype=wp.vec3, device=d.qpos.device)
        dep = wp.zeros((1, RES, RES), dtype=wp.float32, device=d.qpos.device)
        mjw.get_rgb(rc, slot, rgb)
        mjw.get_depth(rc, slot, depth_scale, dep)
        out[cid] = (wp.to_torch(rgb)[0].cpu().numpy(),
                    wp.to_torch(dep)[0].cpu().numpy())
    return out


with_obj = render([1, spare_group])
without_obj = render([1])
mjm.geom_group[:] = orig_groups  # restore before anything else uses the model

name_by_id = {entry["camera_id"]: cam for cam, entry in cam_info.items()}
report["drop_check"] = {}
for cid in order:
    cam = name_by_id[cid]
    rgb_a, dep_a = with_obj[cid]
    rgb_b, dep_b = without_obj[cid]
    changed = np.abs(dep_a - dep_b) > 1e-4
    row = {
        "changed_px": int(changed.sum()),
        "changed_fraction": float(changed.mean()),
        "depth_with_obj_mean_on_changed": float(dep_a[changed].mean()) if changed.any() else None,
        "depth_without_obj_mean_on_changed": float(dep_b[changed].mean()) if changed.any() else None,
        "depth_min": float(dep_a.min()), "depth_max": float(dep_a.max()),
        "rgb_changed_px": int((np.abs(rgb_a - rgb_b) > 1e-3).any(axis=-1).sum()),
    }
    report["drop_check"][cam] = row
    print("  %-20s depth changed %5d px (%.2f%%); on those: with %.4f -> without %.4f"
          % (cam, row["changed_px"], 100 * row["changed_fraction"],
             row["depth_with_obj_mean_on_changed"] or -1,
             row["depth_without_obj_mean_on_changed"] or -1))
    print("       depth range over the frame: %.4f .. %.4f" % (row["depth_min"], row["depth_max"]))
    Image.fromarray((np.clip(rgb_a, 0, 1) * 255).astype(np.uint8)).save(
        OUT / ("native_with_%s.png" % cam))
    Image.fromarray((np.clip(rgb_b, 0, 1) * 255).astype(np.uint8)).save(
        OUT / ("native_without_%s.png" % cam))
    Image.fromarray((changed * 255).astype(np.uint8)).save(
        OUT / ("dropped_mask_%s.png" % cam))
    np.save(OUT / ("depth_with_%s.npy" % cam), dep_a)
    np.save(OUT / ("depth_without_%s.npy" % cam), dep_b)
    np.save(OUT / ("rgb_without_%s.npy" % cam), rgb_b)

# depth_scale: what does it do?
scaled = render([1, spare_group], depth_scale=0.5)
mjm.geom_group[:] = orig_groups
cid0 = order[0]
ratio = scaled[cid0][1] / np.maximum(with_obj[cid0][1], 1e-9)
report["depth_scale_0.5_ratio"] = {"median": float(np.median(ratio)),
                                   "min": float(ratio.min()), "max": float(ratio.max())}
print("  depth_scale=0.5 multiplies the buffer by median %.4f" % np.median(ratio))

(OUT / "w3_probe_scene.json").write_text(json.dumps(report, indent=1))
print()
print("wrote", OUT / "w3_probe_scene.json")
env.close()
