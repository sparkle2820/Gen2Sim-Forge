#!/usr/bin/env python
"""x1 exploration: one S3 training view of G01 -> MotionPro pose-driven orbit
-> 16 frames + the archived target poses, registered as an S3 split so the
same controlled gsplat fit (w5_s3_fit.fit) can train on them.

Run from inside the MotionPro repo (relative 'vtdm/', 'tools/' paths).
Several orbits per process (--degs 90,30 --tags g90,g30): the 6.35 GB
checkpoint + CLIP take ~7 min to load, generation itself ~1 min.

Two depth sources drive the flow the model is conditioned on:
  --depth zoe : ZoeDepth + the tool's own K (focal 582.69) -- what a user with
                only a photo gets.  Translation is rescaled to metric with
                d_true/d_zoe so the archived poses are angle-exact.
  --depth gt  : the conditioning depth (camera-z, metres) + the true K
                (focal 618.04) -- isolates the video model's own consistency.

Pose convention: tools/camera.rotate returns w2c matrices relative to the
input camera (frame 0 = identity), OpenCV axes (x right, y down, z forward).
The S3 json is mujoco_opengl_c2w; the two differ by diag(1,-1,-1) on the
camera side.  Self-checks assert the orbit centre projects to the principal
point in every frame and every camera sits at distance d from it.
"""
import argparse
import json
import math
import os
import sys
import time
import types
from pathlib import Path

import numpy as np
from PIL import Image

RUN = Path("/root/w5_appearance/run")
ASSET = "G01"
FLIP = np.diag([1.0, -1.0, -1.0, 1.0])
H, W = 320, 512
NFRAMES = 16


def load_cam(idx):
    p = json.loads((RUN / f"camera_train_{ASSET}.json").read_text())
    return [c for c in p["cameras"] if c["camera_index"] == idx][0]


def center_crop(a):
    h, w = a.shape[:2]
    y0, x0 = (h - H) // 2, (w - W) // 2
    return a[y0:y0 + H, x0:x0 + W]


def dense_flow_from_poses(depth, K, poses):
    """Port of Warper.get_traj_from_camera_pose stage 1+2 (numpy).  depth [H,W]
    positive camera-z; poses [F,3,4] w2c relative to frame 0.  Returns
    flow [F,H,W,2] and the first-frame visibility mask [H,W]."""
    x, y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32), indexing="xy")
    R0, T0 = poses[0, :3, :3], poses[0, :3, 3:4]
    pts_cam = np.linalg.inv(K) @ np.stack((x * depth, y * depth, depth), axis=0).reshape(3, -1)
    pts_world = (np.linalg.inv(R0) @ pts_cam - np.linalg.inv(R0) @ T0).astype(np.float32)
    flow = np.zeros((len(poses), H, W, 2), np.float32)
    p2d_old = np.stack((x, y), axis=0).transpose(1, 2, 0).reshape(-1, 2)
    vis = np.ones((H, W), np.float32)
    for i in range(1, len(poses)):
        R, T = poses[i, :3, :3], poses[i, :3, 3:4]
        pc = K @ (R @ pts_world + T)
        ok = np.where(np.logical_and.reduce((pc[2] > 0, pc[0] / pc[2] >= 0, pc[0] / pc[2] <= W - 1,
                                             pc[1] / pc[2] >= 0, pc[1] / pc[2] <= H - 1)))[0]
        px = pc[:2, ok] / pc[2:, ok]
        cur = np.zeros((H * W, 2), np.float32)
        cur[ok] = (px.T - p2d_old[ok])
        flow[i] = cur.reshape(H, W, 2)
        old = p2d_old[ok].T.astype(np.int32)
        m = np.zeros((H, W), np.float32)
        m[old[1], old[0]] = 1
        vis = np.logical_and(vis, m).astype(np.float32)
    return flow, vis


def detect_mask(rgb):
    """Foreground = differs from the corner-median background; drop specks."""
    import cv2
    corners = np.stack([rgb[0, 0], rgb[0, -1], rgb[-1, 0], rgb[-1, -1]]).astype(np.int32)
    bg = np.median(corners, axis=0)
    m = (np.abs(rgb.astype(np.int32) - bg[None, None]).max(axis=2) > 30).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros_like(m)
    for k in range(1, n):
        if stats[k, cv2.CC_STAT_AREA] >= 200:
            keep[lab == k] = 1
    return keep.astype(bool), bg


def poses_angle(P):
    """Rotation angle of a relative pose (axis-agnostic): acos((tr R - 1)/2)."""
    return float(math.degrees(math.acos(np.clip((np.trace(P[:3, :3]) - 1) / 2, -1, 1))))


def build_orbit(args, deg, rotate, T_w_c0_cv, d_used, d_true):
    if args.orbit == "tool":
        poses, _ = rotate(deg, NFRAMES, args.mode, d_used)   # [F,3,4] w2c rel. to frame 0
        return np.asarray(poses, np.float64)
    # azimuth sweep about the world-z axis through the object origin, the
    # plan's "orbit"; expressed like the tool's poses: w2c relative to cam0.
    sign = 1.0 if args.mode == "anticlockwise" else -1.0
    poses = np.zeros((NFRAMES, 3, 4))
    for i, th in enumerate(np.linspace(0, sign * deg, NFRAMES)):
        t = math.radians(th)
        Rz = np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1.0]])
        A = np.eye(4); A[:3, :3] = Rz
        T_w_ci = A @ T_w_c0_cv
        poses[i] = (np.linalg.inv(T_w_ci) @ T_w_c0_cv)[:3]
    if args.depth == "zoe":
        # the flow must be computed in ZoeDepth's scale: rescale translations
        poses[:, :3, 3] *= d_used / d_true
    return poses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", type=int, default=27)
    ap.add_argument("--degs", default="90", help="comma list; one generation per entry, model loaded once")
    ap.add_argument("--tags", required=True, help="comma list, same length as --degs")
    ap.add_argument("--mode", default="anticlockwise")
    ap.add_argument("--orbit", choices=["worldz", "tool"], default="worldz",
                    help="worldz: azimuth sweep about the vertical axis through the centre; tool: MotionPro's rotate() (about the camera's own y)")
    ap.add_argument("--depth", choices=["zoe", "gt"], default="gt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt", default="/root/x1_video/ckpt/MotionPro-gs_16k.pt")
    ap.add_argument("--dry", action="store_true", help="poses + flow only, no model")
    args = ap.parse_args()
    degs = [int(v) for v in args.degs.split(",")]
    tags = args.tags.split(",")
    assert len(degs) == len(tags), (degs, tags)

    sys.path.insert(0, os.getcwd())
    from tools.camera import rotate, CameraParams, Warper  # noqa: E402

    cam = load_cam(args.cam)
    name = f"cam{args.cam:03d}"
    rgb_full = np.asarray(Image.open(RUN / "conditioning" / ASSET / "orig" / "rgb" / f"{name}.png").convert("RGB"))
    mask_full = np.asarray(Image.open(RUN / "conditioning" / ASSET / "orig" / "mask" / f"{name}.png")) > 127
    depth_full = np.load(RUN / "conditioning" / ASSET / "orig" / "depth" / f"{name}.npy").astype(np.float32)
    assert rgb_full.shape[:2] == (512, 512), rgb_full.shape
    rgb, mask_gt, depth_gt = center_crop(rgb_full), center_crop(mask_full), center_crop(depth_full)
    f_true = float(cam["focal_px"])
    K_true = np.array([[f_true, 0, W / 2], [0, f_true, H / 2], [0, 0, 1]], np.float64)
    win = (slice(H // 2 - 10, H // 2 + 10), slice(W // 2 - 10, W // 2 + 10))
    assert mask_gt[win].all(), "orbit centre window must lie on the object"
    d_surface_true = float(np.mean(depth_gt[win]))

    # ---- depth that drives the flow (shared by all orbits of this run) ------
    if args.depth == "gt":
        depth = depth_gt.copy()
        # background: push far away instead of the renderer's fill value so the
        # unprojection stays finite; a black skybox has nothing to warp anyway.
        depth[~mask_gt] = 5.0 * d_surface_true
        K = K_true
        d_surface_used = d_surface_true
        extra = {}
    else:
        warper = Warper(H, W)
        depth = np.asarray(warper.d(Image.fromarray(rgb)), np.float32)
        K = CameraParams(H, W).K.astype(np.float64)
        d_surface_used = float(np.mean(depth[win]))
        r = depth[mask_gt] / depth_gt[mask_gt]
        extra = {"zoe_centre_depth_m": d_surface_used, "zoe_over_true_on_object_median": float(np.median(r)),
                 "zoe_over_true_on_object_p10_p90": [float(np.percentile(r, 10)), float(np.percentile(r, 90))],
                 "zoe_bg_median_m": float(np.median(depth[~mask_gt]))}
        print("ZoeDepth centre %.4f m vs true %.4f m; object ratio median %.3f p10/p90 %.3f/%.3f" % (
            d_surface_used, d_surface_true, extra["zoe_over_true_on_object_median"], *extra["zoe_over_true_on_object_p10_p90"]), flush=True)

    # the S3 cameras look at the object-frame origin: its depth along cam0's
    # optical axis is the orbit radius the plan means ("orbit the object"),
    # while the surface depths above are what the tool measures with ZoeDepth.
    # scale carries the ZoeDepth scale error onto the orbit radius; for
    # --depth gt it is exactly 1.
    T_w_c0_gl = np.asarray(cam["T_world_camera"], np.float64)
    T_w_c0_cv = T_w_c0_gl @ FLIP
    origin_cam0 = (np.linalg.inv(T_w_c0_cv) @ np.array([0, 0, 0, 1.0]))[:3]
    px0 = K_true @ origin_cam0 / origin_cam0[2]
    assert abs(px0[0] - W / 2) < 0.5 and abs(px0[1] - H / 2) < 0.5, ("origin not on cam0's optical axis", px0)
    d_true = float(np.linalg.norm(origin_cam0))   # exact radius about the origin
    d_used = d_true * (d_surface_used / d_surface_true)
    scale = d_true / d_used
    centre_w = np.zeros(3) if args.orbit == "worldz" else (T_w_c0_cv @ np.array([0, 0, d_true, 1.0]))[:3]
    px_tol = 0.5 if args.orbit == "worldz" else 1e-6
    fovy = math.degrees(2 * math.atan((H / 2) / f_true))

    drag = None
    t_load = None
    for deg, tag in zip(degs, tags):
        out = Path("/root/x1_video/gen") / tag
        (out / "frames").mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgb).save(out / "input_crop.png")
        np.save(out / "depth_used.npy", depth)
        poses = build_orbit(args, deg, rotate, T_w_c0_cv, d_used, d_true)
        flow, vis = dense_flow_from_poses(depth, K, poses)
        print("[%s] flow: mean |v| on object per frame (px): %s" % (
            tag, np.round([np.linalg.norm(flow[i], axis=-1)[mask_gt].mean() for i in range(NFRAMES)], 1).tolist()), flush=True)

        # ---- archive target poses in the object frame ---------------------
        cams_out, rec = [], []
        for i in range(NFRAMES):
            P = np.eye(4); P[:3, :3] = poses[i, :3, :3]; P[:3, 3] = poses[i, :3, 3] * scale
            T_w_ci_cv = T_w_c0_cv @ np.linalg.inv(P)
            q = (np.linalg.inv(T_w_ci_cv) @ np.append(centre_w, 1.0))[:3]
            px = K_true @ q / q[2]
            assert abs(np.linalg.norm(T_w_ci_cv[:3, 3] - centre_w) - d_true) < 1e-9 * max(1, d_true), i
            assert abs(px[0] - W / 2) < px_tol and abs(px[1] - H / 2) < px_tol, (i, px)
            T_w_ci_gl = T_w_ci_cv @ FLIP
            cams_out.append({
                "camera_index": 1000 + i, "split": f"x1{tag}", "tag": f"x1_{tag}_f{i:02d}_th{poses_angle(poses[i]):.1f}",
                "width": W, "height": H, "vertical_fov_degrees": fovy, "near_m": cam["near_m"], "far_m": cam["far_m"],
                "camera_convention": "mujoco_opengl_c2w", "raster_convention": "top_left_hwc_uint8",
                "T_world_camera": T_w_ci_gl.tolist(), "orbit_radius_m": float(np.linalg.norm(T_w_ci_gl[:3, 3])),
                "focal_px": f_true})
            rec.append({"frame": i, "w2c_rel_cam0_opencv": poses[i].tolist(), "theta_deg": poses_angle(poses[i])})
        plan = {"schema": "stage1a_camera_plan_v1", "asset_id": ASSET, "split": f"x1{tag}",
                "plan_content_sha256": "x1-exploration-not-frozen", "count": NFRAMES, "convention": "mujoco_opengl_c2w",
                "cameras": cams_out}
        (RUN / f"camera_x1{tag}_{ASSET}.json").write_text(json.dumps(plan, indent=1))
        meta = {"tag": tag, "source_camera": name, "source_tag": cam["tag"], "deg": deg, "mode": args.mode, "orbit": args.orbit,
                "depth_source": args.depth, "seed": args.seed, "K_used_for_flow": K.tolist(), "K_true": K_true.tolist(),
                "d_true_m": d_true, "d_used": d_used, "translation_scale_to_metric": scale,
                "d_surface_true_m": d_surface_true, "d_surface_used": d_surface_used,
                "orbit_centre_world": centre_w.tolist(), "T_world_cam0_opengl": T_w_c0_gl.tolist(),
                "frames": rec, "flow_mean_px_on_object": [float(np.linalg.norm(flow[i], axis=-1)[mask_gt].mean()) for i in range(NFRAMES)],
                "first_frame_visible_fraction": float(vis.mean()), **extra}
        (out / "poses.json").write_text(json.dumps(meta, indent=1))
        print("[%s] poses archived -> %s | split camera_x1%s_%s.json" % (tag, out / "poses.json", tag, ASSET), flush=True)
        if args.dry:
            continue

        # ---- generate -----------------------------------------------------
        import torch
        np.random.seed(args.seed); torch.manual_seed(args.seed)
        import x1_core  # first 190 lines of demo_sparse_flex_wh_pure_camera.py (Drag class)
        from torchvision import transforms
        dense_t = torch.from_numpy(flow)
        sparse, mb = Warper.process_into_sparse(types.SimpleNamespace(), dense_t, vis)
        ones = torch.ones(NFRAMES, H, W, 1, dtype=sparse.dtype)
        input_drag = torch.cat([sparse, ones], dim=-1)[None].to("cuda:0")
        first = transforms.Normalize([0.5] * 3, [0.5] * 3)(transforms.ToTensor()(Image.fromarray(rgb)))[None].to("cuda:0")
        if drag is None:
            t0 = time.time()
            drag = x1_core.Drag("cuda:0", args.ckpt, "vtdm/motionpro_net.py", NFRAMES)
            t_load = time.time() - t0
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        outp = drag.forward_sample(input_drag, first, float(mb), output_dir=str(out / "tool_out"), id="x1")
        t_gen = time.time() - t0
        peak = torch.cuda.max_memory_allocated() / 2**30
        vid = ((outp["logits_imgs"][0].clamp(-1, 1) + 1) / 2 * 255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
        assert vid.shape == (NFRAMES, H, W, 3), vid.shape

        # ---- register as an S3 condition + masks ---------------------------
        cond = RUN / "conditioning" / ASSET / f"x1{tag}"
        (cond / "rgb").mkdir(parents=True, exist_ok=True); (cond / "mask").mkdir(parents=True, exist_ok=True)
        fracs = []
        for i in range(NFRAMES):
            fr = vid[i]
            m, bg = detect_mask(fr)
            fracs.append(float(m.mean()))
            Image.fromarray(fr).save(out / "frames" / f"f{i:02d}.png")
            Image.fromarray(fr).save(cond / "rgb" / f"cam{1000 + i:03d}.png")
            Image.fromarray((m * 255).astype(np.uint8)).save(cond / "mask" / f"cam{1000 + i:03d}.png")
        import imageio
        imageio.mimwrite(out / "orbit.mp4", list(vid), fps=8, quality=8)
        meta.update({"load_s": round(t_load, 1), "gen_s": round(t_gen, 1), "peak_vram_gib": round(peak, 2),
                     "motion_bucket_id": float(mb), "mask_fraction_per_frame": fracs,
                     "input_mask_fraction": float(mask_gt.mean())})
        (out / "poses.json").write_text(json.dumps(meta, indent=1))
        print("[%s] generated %d frames in %.1f s (load %.1f s), peak VRAM %.2f GiB; mask frac input %.3f -> frames %s" % (
            tag, NFRAMES, t_gen, t_load, peak, mask_gt.mean(), np.round(fracs, 3).tolist()), flush=True)
        print("DONE", out, flush=True)


if __name__ == "__main__":
    main()
