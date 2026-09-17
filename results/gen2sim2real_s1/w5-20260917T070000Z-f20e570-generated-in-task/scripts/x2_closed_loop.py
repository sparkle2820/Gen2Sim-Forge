#!/usr/bin/env python3
"""W3: a real closed loop whose policy images can be native OR real 3DGS.

The one thing this project had never done is let a trained policy act on
pixels a gsplat backend produced.  Every appearance number so far was measured
on a still frame with nothing depending on it; every policy number was measured
on the simulator's own rasteriser.  This joins them: same task, same
checkpoint, same physics, same judge, and one switch -- ``--images`` -- that
decides whether the cream cheese box the policy sees is LIBERO's mesh or A01's
rendering face.

Where the switch sits matters.  It is NOT in front of the policy's
preprocessing: the composited frame goes through the same
``predict_action_batch`` -> ``resize_image_for_policy`` -> action
de-normalisation path the native arm uses, because a bridge that special-cases
the image is a bridge that can pass while the real one fails.  It is inside the
observation builder, which is the one place the env asks for pixels, so both
arms execute exactly one MJWarp render per observation and differ only in what
is handed onward.

Three things are measured rather than asserted:

  the object's visual mesh is REMOVED from the native pass on the GS arm
  (moved to a spare render group), because compositing a rendering face over
  a picture of the same object measures nothing;

  MJWarp's depth buffer is converted to metres with the relation probe A2
  measured -- ``z = buffer * depth_scale + znear``, saturating at 1.0 -- and
  never assumed to be metric;

  the artifact digest comes back from the render service on EVERY frame and
  is compared against the digest computed here from this process's own copy
  of the package.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import struct
import sys
import time
from pathlib import Path

os.environ.setdefault("LIBERO_ROOT", "/root/openvla-oft/LIBERO")
os.environ.setdefault("MUJOCO_GL", "osmesa")
_p = os.path.abspath(__file__)
sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline")
sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline/appearance")
import _modpath  # noqa: E402
_modpath.setup_remote()

import mujoco  # noqa: E402
import mujoco_warp as mjw  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import warp as wp  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

import mjwarp_libero_env as mjwarp_env  # noqa: E402
from scene_composition import composite, occlusion_report  # noqa: E402

PROTOCOL = "w3_gs_service_v1"
SPARE_GROUP = 7          # nothing in the LIBERO scenes uses it (probe A: {0, 1})
DEPTH_SCALE = 4.0        # metres of range before the buffer saturates


# ------------------------------------------------------------------ service --
class GsClient:
    """The gsplat backend, one process away."""

    def __init__(self, path: str, expect_sha256: str):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.connect(path)
        self.hello = self._call({"op": "hello"})[0]
        if self.hello.get("protocol") != PROTOCOL:
            raise RuntimeError("service speaks %r, not %r"
                               % (self.hello.get("protocol"), PROTOCOL))
        if self.hello["artifact_sha256"] != expect_sha256:
            raise RuntimeError(
                "the render service is serving artifact %s but this process's "
                "package says %s -- that is two different objects"
                % (self.hello["artifact_sha256"], expect_sha256))
        self.expect_sha256 = expect_sha256
        self.renders = 0
        self.render_ms = 0.0
        self.wire_ms = 0.0

    def _call(self, header: dict):
        blob = json.dumps(header).encode("utf-8")
        self.sock.sendall(struct.pack("<I", len(blob)) + blob)
        raw = self._recv_exact(4)
        (n,) = struct.unpack("<I", raw)
        reply = json.loads(self._recv_exact(n).decode("utf-8"))
        if not reply.get("ok", False):
            raise RuntimeError("service error: %s" % reply.get("error"))
        return reply, None

    def _recv_exact(self, n: int) -> bytes:
        chunks, got = [], 0
        while got < n:
            part = self.sock.recv(min(1 << 20, n - got))
            if not part:
                raise ConnectionError("render service closed the connection")
            chunks.append(part)
            got += len(part)
        return b"".join(chunks)

    def render(self, frame: dict, instance: dict, cameras: list) -> list:
        t0 = time.perf_counter()
        req = {"op": "render", "frame": frame, "instance": instance,
               "cameras": cameras}
        blob = json.dumps(req).encode("utf-8")
        self.sock.sendall(struct.pack("<I", len(blob)) + blob)
        (n,) = struct.unpack("<I", self._recv_exact(4))
        head = json.loads(self._recv_exact(n).decode("utf-8"))
        if not head.get("ok", False):
            raise RuntimeError("service error: %s" % head.get("error"))
        if head["artifact_sha256"] != self.expect_sha256:
            raise RuntimeError("service changed artifact mid-episode: %s"
                               % head["artifact_sha256"])
        out = []
        for meta in head["cameras"]:
            h, w = meta["height"], meta["width"]
            rgb = np.frombuffer(self._recv_exact(h * w * 3), np.uint8).reshape(h, w, 3)
            depth = np.frombuffer(self._recv_exact(h * w * 4), np.float32).reshape(h, w)
            alpha = np.frombuffer(self._recv_exact(h * w * 4), np.float32).reshape(h, w)
            if meta["manifest_sha256"] != self.expect_sha256:
                raise RuntimeError("per-camera manifest digest disagrees")
            out.append({"meta": meta, "rgb": rgb, "depth_m": depth, "alpha": alpha})
        self.renders += len(out)
        self.render_ms += float(head["render_ms"])
        self.wire_ms += 1e3 * (time.perf_counter() - t0)
        return out

    def close(self):
        try:
            self.sock.close()
        except OSError:
            pass


# ---------------------------------------------------------- the observation --
class SwitchableObservation:
    """The env's one source of pixels, with the object's face swappable.

    Delegates everything it does not own, so the env cannot tell the
    difference: `mjwarp_libero_env` reads `torch_device`, `main_camera`,
    `wrist_camera`, `proprio()` and `close()` off this object as well.
    """

    def __init__(self, inner, sub, *, arm: str, target_geoms, target_body_id,
                 gs_client=None, base_key="A01", alpha_floor=0.5):
        self.inner = inner
        self.sub = sub
        self.arm = arm
        self.mjm = sub.mjm
        self.res = inner.resolution
        self.target_geoms = list(target_geoms)
        self.target_body_id = int(target_body_id)
        self.gs = gs_client
        self.base_key = base_key
        self.alpha_floor = float(alpha_floor)
        self._rc = None
        self._cam_ids = None
        self.control_step = 0
        # Poses come from a double-precision CPU kinematics pass on MJWarp's
        # own state, not from `d.cam_xmat`.  Measured on this task: the warp
        # float32 rotation for `robot0_eye_in_hand` has an orthonormality
        # residual of 2.4e-7, which the rigid-transform contract rejects at
        # 1e-7 -- correctly, since it cannot tell float32 noise from a sheared
        # matrix.  Re-orthonormalising by SVD would invent a rotation; running
        # the same forward kinematics in float64 recovers the true one, and
        # `mj_kinematics` + `mj_camlight` is the cheap part of a forward.
        self._cpu = mujoco.MjData(self.mjm)
        self.pose_residuals = []
        self.timing = {"render_ms": 0.0, "gs_ms": 0.0, "composite_ms": 0.0,
                       "transfer_ms": 0.0, "frames": 0}
        self.occlusion = []
        self.identity = []
        # the visual mesh of the target leaves the default render group, so the
        # GS arm can drop exactly it and the native arm can put it back by
        # enabling the spare group
        self._orig_groups = self.mjm.geom_group.copy()
        for g in self.target_geoms:
            self.mjm.geom_group[g] = SPARE_GROUP

    def __getattr__(self, name):
        return getattr(self.inner, name)

    # -- render context -----------------------------------------------------
    def _groups(self):
        return [1, SPARE_GROUP] if self.arm == "native" else [1]

    def _ensure(self):
        if self._rc is not None:
            return
        cam_ids = []
        for cam in (self.inner.main_camera, self.inner.wrist_camera):
            cid = mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_CAMERA, cam)
            if cid < 0:
                raise KeyError("camera %r not found" % cam)
            cam_ids.append(cid)
        active = [False] * self.mjm.ncam
        for cid in cam_ids:
            active[cid] = True
        # create_render_context walks the cameras in index order, so the slot a
        # camera occupies is its rank among the active ones, not the order they
        # were named in
        self._cam_ids = cam_ids
        self._slot = {cid: rank for rank, cid in enumerate(sorted(cam_ids))}
        self._rc = mjw.create_render_context(
            self.mjm, nworld=self.sub.env.N, cam_res=(self.res, self.res),
            render_rgb=True, render_depth=True, cam_active=active,
            use_shadows=False, enabled_geom_groups=self._groups())
        dev = self.sub.env._d.qpos.device
        self._rgb = [wp.zeros((self.sub.env.N, self.res, self.res), dtype=wp.vec3,
                              device=dev) for _ in cam_ids]
        self._dep = [wp.zeros((self.sub.env.N, self.res, self.res), dtype=wp.float32,
                              device=dev) for _ in cam_ids]

    def _to_metres(self, buf: np.ndarray) -> np.ndarray:
        z = buf * DEPTH_SCALE + float(self.mjm.vis.map.znear)
        return np.where(buf >= 1.0 - 1e-6, 0.0, z).astype(np.float32)

    # -- the pixels ---------------------------------------------------------
    def images(self):
        self._ensure()
        d = self.sub.env._d
        t0 = time.perf_counter()
        mjw.refit_bvh(self.sub.env._m, d, self._rc)
        if getattr(self.inner, "gl_clamp_order", True):
            import mjwarp_gl_clamp
            mjwarp_gl_clamp.render(self.sub.env._m, d, self._rc)
        else:
            mjw.render(self.sub.env._m, d, self._rc)
        for i, cid in enumerate(self._cam_ids):
            mjw.get_rgb(self._rc, self._slot[cid], self._rgb[i])
            mjw.get_depth(self._rc, self._slot[cid], DEPTH_SCALE, self._dep[i])
        torch.cuda.synchronize()
        self.timing["render_ms"] += 1e3 * (time.perf_counter() - t0)

        t1 = time.perf_counter()
        rgb = [wp.to_torch(a) for a in self._rgb]
        self.timing["transfer_ms"] += 1e3 * (time.perf_counter() - t1)

        if self.arm == "gsplat":
            rgb = self._composite(rgb)

        main = rgb[0].permute(0, 3, 1, 2).contiguous()
        wrist = rgb[1].permute(0, 3, 1, 2).contiguous()
        self.timing["frames"] += 1
        self.control_step += 1
        return main, wrist

    def _sync_poses(self):
        """MJWarp state -> float64 kinematics, and record how far apart they are."""
        st = self.sub.env.observe(to_host=True)
        self._cpu.qpos[:] = np.asarray(st["qpos"][0], np.float64)
        mujoco.mj_kinematics(self.mjm, self._cpu)
        mujoco.mj_camlight(self.mjm, self._cpu)
        if len(self.pose_residuals) < 8:      # a sample, not every frame
            d = self.sub.env._d
            xm = wp.to_torch(d.cam_xmat)[0].detach().cpu().numpy()
            xp = wp.to_torch(d.cam_xpos)[0].detach().cpu().numpy()
            worst_r = worst_p = 0.0
            for cid in self._cam_ids:
                R = np.asarray(xm[cid], np.float64).reshape(3, 3)
                worst_r = max(worst_r, float(np.abs(
                    R - np.asarray(self._cpu.cam_xmat[cid], np.float64).reshape(3, 3)
                ).max()))
                worst_p = max(worst_p, float(np.abs(
                    np.asarray(xp[cid], np.float64)
                    - np.asarray(self._cpu.cam_xpos[cid], np.float64)).max()))
            self.pose_residuals.append({"control_step": self.control_step,
                                        "max_abs_rotation_diff": worst_r,
                                        "max_abs_position_diff_m": worst_p})
        return self._cpu

    def _camera_payload(self, cid, name, role):
        T = np.eye(4)
        T[:3, :3] = np.asarray(self._cpu.cam_xmat[cid], np.float64).reshape(3, 3)
        T[:3, 3] = np.asarray(self._cpu.cam_xpos[cid], np.float64)
        return {"name": name, "role": role, "width": self.res, "height": self.res,
                "fovy_deg": float(self.mjm.cam_fovy[cid]),
                "near_m": float(self.mjm.vis.map.znear),
                "far_m": float(self.mjm.vis.map.zfar),
                "T_world_camera": [[float(v) for v in row] for row in T]}

    def _composite(self, rgb_tensors):
        t0 = time.perf_counter()
        self._sync_poses()
        T_obj = np.eye(4)
        T_obj[:3, :3] = np.asarray(
            self._cpu.xmat[self.target_body_id], np.float64).reshape(3, 3)
        T_obj[:3, 3] = np.asarray(self._cpu.xpos[self.target_body_id], np.float64)
        cams = [self._camera_payload(self._cam_ids[0], self.inner.main_camera, "main"),
                self._camera_payload(self._cam_ids[1], self.inner.wrist_camera, "wrist")]
        frame = {"world_index": 0, "task_slot": 0, "state_id": "w3_libero_10_t1",
                 "episode_index": 0, "control_step": self.control_step,
                 "physics_substep": 0,
                 "sim_time_s": float(self.control_step) * 0.05,
                 "sample_phase": "post_physics_substep"}
        instance = {"instance_key": self.base_key + "_1", "base_key": self.base_key,
                    "T_world_base": [[float(v) for v in row] for row in T_obj]}
        layers = self.gs.render(frame, instance, cams)
        self.timing["gs_ms"] += 1e3 * (time.perf_counter() - t0)

        t1 = time.perf_counter()
        out, row = [], {"control_step": self.control_step}
        for i, layer in enumerate(layers):
            native = (np.clip(rgb_tensors[i][0].detach().cpu().numpy(), 0, 1) * 255
                      ).astype(np.uint8)
            native_depth = self._to_metres(
                wp.to_torch(self._dep[i])[0].detach().cpu().numpy())
            comp = composite(layer["rgb"], layer["depth_m"], layer["alpha"],
                             native, native_depth, alpha_floor=self.alpha_floor)
            rep = occlusion_report(layer["alpha"], layer["depth_m"], native_depth,
                                   alpha_floor=self.alpha_floor)
            role = layer["meta"]["role"]
            row[role] = {"verdict": rep["verdict"],
                         "asset_pixels": rep.get("asset_pixels"),
                         "visible_pixels": rep.get("visible_pixels"),
                         "occluded_fraction": rep.get("occluded_fraction"),
                         "gs_in_front_fraction": comp["gs_in_front_fraction"]}
            tensor = torch.from_numpy(
                comp["rgb"].astype(np.float32) / 255.0).to(rgb_tensors[i].device)
            out.append(tensor.unsqueeze(0))
        self.occlusion.append(row)
        self.identity.append({"control_step": self.control_step,
                              "artifact_sha256": layers[0]["meta"]["manifest_sha256"],
                              "renderer_backend": layers[0]["meta"]["renderer_backend"]})
        self.timing["composite_ms"] += 1e3 * (time.perf_counter() - t1)
        return out

    def close(self):
        self.mjm.geom_group[:] = self._orig_groups
        self._rc = None
        self.inner.close()


# ------------------------------------------------------------------- runner --
def build_cpu_judge(suite: str, task_id: int, resolution: int):
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    task = benchmark.get_benchmark_dict()[suite]().get_task(task_id)
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder,
                        task.bddl_file)
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=resolution,
                             camera_widths=resolution)
    env.reset()
    return env, task


def judge(cpu_env, qpos, qvel) -> bool:
    flat = np.concatenate(([0.0], np.asarray(qpos, np.float64).reshape(-1),
                           np.asarray(qvel, np.float64).reshape(-1)))
    cpu_env.set_init_state(flat)
    cpu_env.env.sim.forward()
    return bool(cpu_env.env._check_success())


def find_target(mjm, needle: str):
    bodies = [mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_BODY, i)
              for i in range(mjm.nbody)]
    match = [b for b in bodies if b and needle in b]
    if not match:
        raise RuntimeError("no body matching %r; have %s" % (needle, match))
    body = match[0]
    bid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, body)
    ids = {bid}
    changed = True
    while changed:
        changed = False
        for i in range(mjm.nbody):
            if int(mjm.body_parentid[i]) in ids and i not in ids:
                ids.add(i)
                changed = True
    geoms = [g for g in range(mjm.ngeom)
             if int(mjm.geom_bodyid[g]) in ids and int(mjm.geom_group[g]) == 1]
    if not geoms:
        raise RuntimeError("%s has no group-1 (visual) geom to replace" % body)
    return body, bid, geoms


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--images", required=True, choices=("native", "gsplat"))
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--suite", default="libero_10")
    ap.add_argument("--task-id", type=int, default=1)
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--steps", type=int, default=528)
    ap.add_argument("--resolution", type=int, default=256)
    ap.add_argument("--target", default="cream_cheese")
    ap.add_argument("--asset", default="A01")
    ap.add_argument("--packages", default="/root/asset_packages")
    ap.add_argument("--gs-socket", default="/tmp/w3_gs.sock")
    ap.add_argument("--output", required=True)
    ap.add_argument("--swap-object", default="",
                    help="W5 step 6: obj=xml[,obj=xml]; replaces the LIBERO hope object XML process-wide")
    ap.add_argument("--save-frames", type=int, default=0,
                    help="save every Nth composited frame as PNG (0 = none)")
    args = ap.parse_args()
    sys.path.insert(0, "/root/x2")
    import x2_swap
    swap_map = x2_swap.parse(args.swap_object)
    if swap_map:
        x2_swap.install(swap_map)
        print("[x2] swapped objects: %s" % swap_map, flush=True)

    os.environ["MJWARP_GL_CLAMP_ORDER"] = "1"
    torch.cuda.set_device(0)
    torch.cuda.init()

    outp = Path(args.output)
    outp.parent.mkdir(parents=True, exist_ok=True)
    frames_dir = outp.parent / (outp.stem + "_frames")
    if args.save_frames:
        frames_dir.mkdir(exist_ok=True)

    # this process's own view of the asset's identity, computed independently
    expect_sha = None
    if args.images == "gsplat":
        from appearance_gsplat_artifact import file_sha256
        from asset_package import load_package
        root = Path(args.packages) / args.asset
        pkg = load_package(root / "package.json", expected_asset_id=args.asset)
        art = Path(pkg["appearance"]["artifact"]["path"])
        art = art if art.is_absolute() else root / art
        expect_sha = file_sha256(art)
        print("[w3] this process computes artifact sha %s" % expect_sha[:12], flush=True)

    import openvla_oft_policy as ovp
    policy = ovp.build_from_cfg(args.checkpoint, image_transform="mjwarp_hflip")

    cfg = OmegaConf.create({
        "task_specs": [{"suite": args.suite, "task_id": args.task_id,
                        "training_task_slot": 0}],
        "total_num_envs": 1, "max_episode_steps": args.steps,
        "max_steps_per_rollout_epoch": args.steps, "auto_reset": False,
        "ignore_terminations": False, "seed": 20260824, "group_size": 1,
        "is_eval": True, "physics_solver": "newton",
        "newton_pivot_floor": True, "freeze_worlds_on_success": True,
        "mjwarp_compatibility": "zero_box_mesh_margins",
        "use_fixed_reset_state_ids": True, "use_ordered_reset_state_ids": True,
        "use_rel_reward": True, "reward_mode": "predicate_progress",
        "reset_gripper_open": True, "nonfinite_guard": True,
        "nonfinite_detect_only": False, "nonfinite_summary_every": 100000,
        "init_params": {"camera_heights": args.resolution,
                        "camera_widths": args.resolution},
    })
    env = mjwarp_env.MJWarpLiberoEnv(cfg, num_envs=1, seed_offset=0)
    sub = env.subs[0]
    body, bid, geoms = find_target(sub.mjm, args.target)
    print("[w3] target %s (body %d), visual geoms %s" % (body, bid, geoms), flush=True)

    gs = GsClient(args.gs_socket, expect_sha) if args.images == "gsplat" else None
    if gs is not None:
        print("[w3] service: asset=%s sha=%s points=%d backend=%s" % (
            gs.hello["asset"], gs.hello["artifact_sha256"][:12],
            gs.hello["point_count"], gs.hello["backend"]), flush=True)
    builder = SwitchableObservation(sub.obs_builder, sub, arm=args.images,
                                    target_geoms=geoms, target_body_id=bid,
                                    gs_client=gs, base_key=args.asset)
    sub.obs_builder = builder

    cpu_env, task = build_cpu_judge(args.suite, args.task_id, args.resolution)
    _jm = cpu_env.sim.model._model
    _jb = [b for b in range(_jm.nbody) if (mujoco.mj_id2name(_jm, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith(args.target) and mujoco.mj_id2name(_jm, mujoco.mjtObj.mjOBJ_BODY, b).endswith("_main")]
    for _b in _jb:
        print("[x2] judge env %s: mass %.5f kg, %d geoms" % (mujoco.mj_id2name(_jm, mujoco.mjtObj.mjOBJ_BODY, _b), _jm.body_mass[_b], int((_jm.geom_bodyid == _b).sum())), flush=True)
    print("[w3] task: %s" % task.language, flush=True)

    rows = []
    t_start = time.time()
    policy_ms = 0.0
    sim_ms = 0.0
    for ep in range(args.episodes):
        obs = env.reset(randomize=False)
        obs = obs[0] if isinstance(obs, tuple) else obs
        # The initial state this episode actually got, recorded so "the two arms
        # are paired" is a property of the artifact instead of a side probe.
        # w3_probe_reset.py measured the two layers separately: the bank draw is
        # byte-identical across processes and across GPUs, while the qpos AFTER
        # settle() is not (up to 0.053 L2 between two runs of the same arm).
        # Only the settled vector is reachable from here, so it is what gets
        # recorded, and the cross-arm comparison has to read it as "same bank
        # entry, plus a settle perturbation" rather than as an identity.
        st_r = sub.env.observe(to_host=True)
        q_settled = np.asarray(st_r["qpos"][0], np.float64).reshape(-1)
        reset_fp = {
            "settled_qpos_sha256": hashlib.sha256(
                np.ascontiguousarray(q_settled).tobytes()).hexdigest(),
            "settled_qpos": q_settled.tolist(),
            "settled_qvel_l2": float(np.linalg.norm(
                np.asarray(st_r["qvel"][0], np.float64))),
        }
        cpu_ok = warp_ok = False
        done = 0
        traj = []
        while done < args.steps:
            t0 = time.perf_counter()
            with torch.no_grad():
                action, _ = policy.predict_action_batch(
                    env_obs=obs, do_sample=False, calculate_logprobs=False,
                    calculate_values=False)
            policy_ms += 1e3 * (time.perf_counter() - t0)
            act = action.detach().cpu().float()
            if act.ndim == 2:
                act = act.unsqueeze(1)
            if args.save_frames and (done % args.save_frames == 0):
                from PIL import Image
                img = (np.clip(obs["main_images"][0].detach().cpu().numpy(), 0, 1)
                       * 255).astype(np.uint8).transpose(1, 2, 0)
                Image.fromarray(img).save(frames_dir / ("main_%04d.png" % done))
                img = (np.clip(obs["wrist_images"][0].detach().cpu().numpy(), 0, 1)
                       * 255).astype(np.uint8).transpose(1, 2, 0)
                Image.fromarray(img).save(frames_dir / ("wrist_%04d.png" % done))
            t0 = time.perf_counter()
            obs_list, _, _, _, _ = env.chunk_step(act)
            sim_ms += 1e3 * (time.perf_counter() - t0)
            obs = obs_list[-1] if isinstance(obs_list, list) else obs_list
            done += act.shape[1]
            st = sub.env.observe(to_host=True)
            step_cpu = judge(cpu_env, st["qpos"][0], st["qvel"][0])
            cpu_ok = cpu_ok or step_cpu
            warp_ok = warp_ok or bool(
                np.asarray(env._success_once.cpu()).reshape(-1)[0])
            traj.append({"step": done, "chunk": int(act.shape[1]),
                         "action_l2": float(np.linalg.norm(act.numpy())),
                         "gripper": float(act.numpy()[0, -1, -1]),
                         "cpu_judge": step_cpu})
        rows.append({"episode": ep, "cpu_judge": cpu_ok, "warp_judge": warp_ok,
                     "steps": done, "reset": reset_fp, "trajectory": traj})
        print("[w3] %s/%s t%d ep%d cpu=%s warp=%s steps=%d" % (
            args.images, args.suite, args.task_id, ep, cpu_ok, warp_ok, done),
            flush=True)

    wall = time.time() - t_start
    result = {
        "config": "warp/%s/cpu" % args.images,
        "images": args.images, "suite": args.suite, "task_id": args.task_id,
        "language": task.language, "checkpoint": args.checkpoint,
        "resolution": args.resolution, "episodes": args.episodes,
        "steps": args.steps, "target_body": body, "target_geoms": geoms,
        "swap_object": swap_map,
        "depth_scale_m": DEPTH_SCALE,
        "cpu_judge_successes": sum(r["cpu_judge"] for r in rows),
        "warp_judge_successes": sum(r["warp_judge"] for r in rows),
        "timing_s": {"wall": round(wall, 1),
                     "policy": round(policy_ms / 1e3, 1),
                     "sim_chunk_step": round(sim_ms / 1e3, 1),
                     "mjwarp_render": round(builder.timing["render_ms"] / 1e3, 2),
                     "gs_service": round(builder.timing["gs_ms"] / 1e3, 2),
                     "composite": round(builder.timing["composite_ms"] / 1e3, 2),
                     "observation_frames": builder.timing["frames"]},
        "rows": rows,
    }
    if gs is not None:
        result["gs_service"] = {
            "hello": gs.hello, "renders": gs.renders,
            "render_ms_total": round(gs.render_ms, 1),
            "wire_ms_total": round(gs.wire_ms, 1),
            "identity_checks": len(builder.identity),
            "warp_vs_cpu_pose_residual": builder.pose_residuals,
            "distinct_artifact_sha256": sorted({e["artifact_sha256"]
                                                for e in builder.identity}),
            "distinct_backends": sorted({e["renderer_backend"]
                                         for e in builder.identity}),
        }
        result["occlusion_per_step"] = builder.occlusion
    outp.write_text(json.dumps(result, indent=1) + "\n")
    print("[w3] wrote %s" % outp, flush=True)
    print("[w3] timing %s" % json.dumps(result["timing_s"]), flush=True)
    if gs is not None:
        print("[w3] gs %s" % json.dumps(
            {k: v for k, v in result["gs_service"].items() if k != "hello"}),
            flush=True)
        gs.close()
    env.close()
    cpu_env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
