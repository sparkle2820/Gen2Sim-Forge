#!/usr/bin/env python3
"""Stage1 A_GS: fixed-camera Gaussian-splat R0 smoke on original renders.

Trains a small 3DGS on the ``orig`` conditioning renders with the FROZEN
camera list (train split only), then evaluates on dev and the locked test
split, exports the project-owned ``gsplat_npz_v1`` artifact, re-reads it and
re-renders to prove the export/import round trip.

This is a tool-chain positive control: it answers "do data / training /
export / readback behave correctly", NOT "a generator improved realism"
(execution-plan section 5, R0).  Cameras enter through the S0-validated
``appearance_gsplat_adapter`` conversion -- no convention is re-derived here.

Runs on the GPU box in the independent ``appearance`` conda env.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

# Walk up to `pipeline/` by name, not by a fixed dirname() count: the
# 2026-09-04 split moved modules a level deeper and broke every hardcoded-depth
# bootstrap silently.  Pinned by `meta/test_modpath_bootstrap.py` -- which only
# catches the *unparseable* form, so this file passed that test while still
# hardcoding the depth.
_p = os.path.abspath(__file__)
while os.path.basename(_p) != "pipeline" and _p != "/":
    _p = os.path.dirname(_p)
sys.path.insert(0, _p)
from _modpath import setup as _modpath_setup  # noqa: E402
_modpath_setup()

import torch  # noqa: E402
from PIL import Image  # noqa: E402

from appearance_gsplat_adapter import (  # noqa: E402
    PROJECTION_MUJOCO_FOVY,
    camera_spec_to_gsplat,
)
from appearance_gsplat_artifact import (  # noqa: E402
    COLOR_DIRECT_RGB,
    load_gsplat_npz,
    write_gsplat_npz_v2,
)
from appearance_gsplat_ply import write_splat_ply  # noqa: E402
from appearance_renderer import CameraSpec, FrameStamp  # noqa: E402

SCHEMA = "stage1a_gs_r0_v1"
DEVICE = "cuda"

# The S0 PASS run (results/gen2sim2real_s0/README.md) recorded its compiled
# gsplat extension as sha256 485ca037...; the cache on the GPU box now holds a
# DIFFERENT build (it reloads fine, but provenance differs).  The preload path
# records whichever build actually served this run -- never claim S0's build.
S0_RECORDED_EXTENSION_SHA256 = (
    "485ca0377ed41e86304d12eca42b2c3ef5701ef769166ab3e0d3ae68a1fdd864"
)
CACHED_EXTENSION = Path(
    "/root/.cache/torch_extensions/py310_cu121/gsplat_cuda/gsplat_cuda.so"
)


def ensure_gsplat_cuda() -> dict:
    """Make gsplat's CUDA rasterizer available; record which binary served.

    Normal JIT load first.  The GPU box has no nvcc, so if gsplat decides to
    rebuild (and _C stays None), load the cached extension directly and verify
    it exports the API gsplat expects.
    """
    import hashlib
    import importlib.util

    import gsplat.cuda._backend as backend

    if getattr(backend, "_C", None) is not None:
        return {"mode": "jit_loaded", "sha256": "n/a"}
    if not CACHED_EXTENSION.exists():
        raise RuntimeError(
            "gsplat _C unavailable and no cached extension at "
            f"{CACHED_EXTENSION}; install nvcc or a gsplat wheel"
        )
    # the extension exports PyInit_gsplat_cuda: the loader name must match it
    import sys as _sysmod
    _sysmod.modules.pop("gsplat_cuda", None)
    spec = importlib.util.spec_from_file_location("gsplat_cuda", CACHED_EXTENSION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _sysmod.modules["gsplat_cuda"] = module
    for required in ("CameraModelType", "rasterize_to_rgb"):  # API smoke
        if not hasattr(module, required) and not any(
            "rasterize" in name for name in dir(module)
        ):
            raise RuntimeError(f"cached gsplat extension lacks {required}")
    # gsplat's _make_lazy_cuda_obj resolves _C from gsplat.cuda._backend at
    # call time; bind there (the JIT import failed: no CUDA toolkit on this box)
    backend._C = module
    digest = hashlib.sha256(CACHED_EXTENSION.read_bytes()).hexdigest()
    return {
        "mode": "preloaded_cached_extension",
        "sha256": digest,
        "matches_s0_recorded_build": digest == S0_RECORDED_EXTENSION_SHA256,
        "note": (
            "extension differs from the S0 PASS record; treat A_GS numbers as "
            "smoke-level until the appearance env rebuilds gsplat from source"
        ),
    }


def frame_stamp() -> FrameStamp:
    return FrameStamp(
        world_index=0,
        task_slot=0,
        state_id="canonical_rest",
        episode_index=0,
        control_step=0,
        physics_substep=0,
        sim_time_s=0.0,
        sample_phase="post_reset",
    )


def load_camera_inputs(run_dir: Path, asset_id: str, split: str):
    payload = json.loads(
        (run_dir / f"camera_{split}_{asset_id}.json").read_text(encoding="utf-8")
    )
    stamp = frame_stamp()
    specs, inputs = [], []
    for cam in payload["cameras"]:
        spec = CameraSpec(
            frame=stamp,
            camera_role="main",
            camera_name=f"cam{cam['camera_index']:03d}",
            width=cam["width"],
            height=cam["height"],
            vertical_fov_degrees=cam["vertical_fov_degrees"],
            near_m=cam["near_m"],
            far_m=cam["far_m"],
            T_world_camera=cam["T_world_camera"],
            camera_convention=cam["camera_convention"],
            raster_convention=cam["raster_convention"],
        )
        specs.append(spec)
        inputs.append(camera_spec_to_gsplat(spec, projection_source=PROJECTION_MUJOCO_FOVY))
    return specs, inputs


def load_images(run_dir: Path, asset_id: str, split: str, condition: str = "orig"):
    payload = json.loads(
        (run_dir / f"camera_{split}_{asset_id}.json").read_text(encoding="utf-8")
    )
    rgb_dir = run_dir / "conditioning" / asset_id / condition / "rgb"
    mask_dir = run_dir / "conditioning" / asset_id / condition / "mask"
    images, masks = [], []
    for cam in payload["cameras"]:
        name = f"cam{cam['camera_index']:03d}"
        img = np.asarray(Image.open(rgb_dir / f"{name}.png"), dtype=np.float32) / 255.0
        mask = np.asarray(Image.open(mask_dir / f"{name}.png")) > 127
        img = img * mask[..., None]  # composite on black; background is known
        images.append(img)
        masks.append(mask)
    return images, masks


def init_points_from_depth(run_dir: Path, asset_id: str, max_points: int = 150000):
    """Unproject masked camera-z depth into world-space initial points."""
    payload = json.loads(
        (run_dir / f"camera_train_{asset_id}.json").read_text(encoding="utf-8")
    )
    depth_dir = run_dir / "conditioning" / asset_id / "orig" / "depth"
    mask_dir = run_dir / "conditioning" / asset_id / "orig" / "mask"
    rgb_dir = run_dir / "conditioning" / asset_id / "orig" / "rgb"
    pts, colors = [], []
    per_view = max_points // len(payload["cameras"])
    for cam in payload["cameras"]:
        name = f"cam{cam['camera_index']:03d}"
        depth = np.load(depth_dir / f"{name}.npy")
        mask = np.asarray(Image.open(mask_dir / f"{name}.png")) > 127
        c2w = np.array(cam["T_world_camera"])
        f = cam["focal_px"]
        h, w = depth.shape
        ys, xs = np.nonzero(mask & (depth > 0))
        if len(xs) == 0:
            continue
        sel = np.random.RandomState(0).choice(len(xs), min(per_view, len(xs)), replace=False)
        xs, ys = xs[sel], ys[sel]
        z = depth[ys, xs]
        x_cam = (xs - w / 2.0) * z / f
        y_cam = -(ys - h / 2.0) * z / f
        p_cam = np.stack([x_cam, y_cam, -z], axis=1)  # MuJoCo camera frame
        p_world = p_cam @ c2w[:3, :3].T + c2w[:3, 3]
        pts.append(p_world)
        img = np.asarray(Image.open(rgb_dir / f"{name}.png"), dtype=np.float32) / 255.0
        colors.append(img[ys, xs])
    return (
        torch.tensor(np.concatenate(pts), dtype=torch.float32, device=DEVICE),
        torch.tensor(np.concatenate(colors), dtype=torch.float32, device=DEVICE),
    )


def render_gsplat(params, cam_inputs: list, bg=None):
    from gsplat import rasterization

    viewmats = torch.stack(
        [torch.tensor(np.asarray(ci.viewmat_world_to_camera), dtype=torch.float32) for ci in cam_inputs]
    ).to(DEVICE)
    Ks = torch.stack([torch.tensor(np.asarray(ci.K), dtype=torch.float32) for ci in cam_inputs]).to(DEVICE)
    means, quats, log_scales, op_logits, rgbs = params
    # backgrounds=None composites over transparent black, which is exactly the
    # masked-image convention of the conditioning data
    renders, alphas, _ = rasterization(
        means, quats, torch.exp(log_scales), torch.sigmoid(op_logits), rgbs,
        viewmats, Ks, cam_inputs[0].width, cam_inputs[0].height,
        near_plane=0.01, far_plane=10.0,
        render_mode="RGB",
    )
    return renders.clamp(0.0, 1.0)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a - b) ** 2))
    return float("inf") if mse == 0 else 10.0 * np.log10(1.0 / mse)


def evaluate(renders, gts, masks=None) -> dict:
    """Per-split image metrics, with the object and the background separated.

    The previous version averaged the absolute error over the WHOLE image and
    published it as ``masked_rgb_mae_mean``.  The name said masked; the
    computation was not.  Conditioning images are composited on black and the
    object covers a small part of the frame, so that average is diluted by the
    background in proportion to how small the object is: an external audit
    showed a 2x2 object rendered completely wrong inside a 16x16 frame
    reporting 3.984 instead of 255.

    So the whole-image number keeps its real name, and the object number is
    computed over the mask.  ``outside_silhouette_mae`` is the complement --
    energy the render put where the object is not, which is what floaters and
    background bleed look like.  ``mask_area_fraction`` is reported because it
    is exactly the dilution factor between the first two.

    ``masks`` may be None for callers that only have images, in which case the
    ROI numbers are omitted rather than silently faked.
    """
    psnrs, full_maes = [], []
    roi_maes, roi_psnrs, outside_maes, areas = [], [], [], []
    for i, (r, g) in enumerate(zip(renders, gts)):
        r = r.cpu().numpy() if hasattr(r, "cpu") else np.asarray(r)
        psnrs.append(psnr(r, g))
        full_maes.append(float(np.abs(r - g).mean()) * 255.0)
        if masks is None:
            continue
        m = np.asarray(masks[i], dtype=bool)
        areas.append(float(m.mean()))
        if m.any():
            diff = np.abs(r - g)[m]
            roi_maes.append(float(diff.mean()) * 255.0)
            mse = float((diff ** 2).mean())
            roi_psnrs.append(float("inf") if mse == 0 else 10.0 * np.log10(1.0 / mse))
        if (~m).any():
            outside_maes.append(float(np.abs(r - g)[~m].mean()) * 255.0)

    out = {
        "psnr_db_mean": round(float(np.mean(psnrs)), 3),
        "psnr_db_min": round(float(np.min(psnrs)), 3),
        # renamed: this was never a masked quantity
        "full_image_rgb_mae_mean": round(float(np.mean(full_maes)), 3),
        "full_image_rgb_mae_max": round(float(np.max(full_maes)), 3),
    }
    if roi_maes:
        out.update({
            "roi_rgb_mae_mean": round(float(np.mean(roi_maes)), 3),
            "roi_rgb_mae_max": round(float(np.max(roi_maes)), 3),
            "roi_psnr_db_mean": round(float(np.mean(roi_psnrs)), 3),
            "roi_psnr_db_min": round(float(np.min(roi_psnrs)), 3),
            "mask_area_fraction_mean": round(float(np.mean(areas)), 6),
        })
    if outside_maes:
        out["outside_silhouette_mae_mean"] = round(float(np.mean(outside_maes)), 3)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--asset", required=True)
    parser.add_argument("--iters", type=int, default=2000)
    parser.add_argument("--condition", default="orig")
    parser.add_argument("--max-points", type=int, default=150000)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    out_dir = run_dir / "compile_outputs" / args.asset
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    gsplat_load = ensure_gsplat_cuda()
    print("gsplat cuda:", gsplat_load, flush=True)

    t0 = time.time()
    train_specs, train_cams = load_camera_inputs(run_dir, args.asset, "train")
    _, dev_cams = load_camera_inputs(run_dir, args.asset, "dev")
    _, test_cams = load_camera_inputs(run_dir, args.asset, "test")
    train_imgs, train_masks = load_images(run_dir, args.asset, "train", args.condition)
    dev_imgs, dev_masks = load_images(run_dir, args.asset, "dev", args.condition)
    test_imgs, test_masks = load_images(run_dir, args.asset, "test", args.condition)
    gt_train = [torch.tensor(img, device=DEVICE) for img in train_imgs]

    pts, colors = init_points_from_depth(run_dir, args.asset, args.max_points)
    n_init = pts.shape[0]
    diag = 0.2
    params = [
        pts.clone().requires_grad_(True),
        # unit quaternions, wxyz
        torch.tensor([1.0, 0.0, 0.0, 0.0], device=DEVICE).repeat(n_init, 1).requires_grad_(True),
        torch.log(torch.full((n_init, 3), diag / (n_init ** 0.5) * 2.0, device=DEVICE)).requires_grad_(True),
        torch.logit(torch.full((n_init,), 0.7, device=DEVICE)).requires_grad_(True),
        colors.clone().requires_grad_(True),
    ]
    opt = torch.optim.Adam([
        {"params": params[0], "lr": 1.6e-4 * diag},
        {"params": params[1], "lr": 1e-3},
        {"params": params[2], "lr": 5e-3},
        {"params": params[3], "lr": 5e-2},
        {"params": params[4], "lr": 2.5e-3},
    ])

    viewmats_train = train_cams  # list; render_gsplat stacks per call
    for it in range(args.iters):
        idx = torch.tensor([it % len(train_imgs)], device=DEVICE)
        one_cam = [train_cams[it % len(train_cams)]]
        rend = render_gsplat(params, one_cam)[0]
        loss = torch.nn.functional.l1_loss(rend, gt_train[it % len(gt_train)])
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        if it % 200 == 0:
            print(f"iter {it:5d} loss {loss.item():.5f}", flush=True)

    train_time = time.time() - t0

    # ---- export & re-read --------------------------------------------------
    means = params[0].detach().cpu().numpy().astype(np.float32)
    quats = torch.nn.functional.normalize(params[1].detach(), dim=-1).cpu().numpy().astype(np.float32)
    scales = torch.exp(params[2].detach()).cpu().numpy().astype(np.float32)
    opacities = torch.sigmoid(params[3].detach()).cpu().numpy().astype(np.float32)
    sh = params[4].detach().cpu().numpy().astype(np.float32)[:, None, :]  # degree 0
    npz_path = out_dir / "gs_r0.npz"
    # This producer stores the LITERAL linear RGB it trained: render_gsplat
    # hands gsplat an [N,3] colors tensor, which gsplat takes as direct colour
    # and never runs through an SH basis.  s0_gsplat_alignment fills the same
    # field with real SH DC coefficients, so the encoding has to be recorded or
    # a shared consumer silently renders one of them wrong.
    artifact_sha = write_gsplat_npz_v2(
        npz_path,
        color_encoding=COLOR_DIRECT_RGB,
        means_splat_m=means, quats_wxyz=quats, scales_m=scales,
        opacities=opacities, sh_coefficients=sh,
    )
    reread = load_gsplat_npz(npz_path, expected_sha256=artifact_sha, expected_point_count=n_init, expected_sh_degree=0)
    assert reread.color_encoding == COLOR_DIRECT_RGB and reread.color_encoding_declared
    assert np.allclose(reread.means_splat_m, means, atol=0), "artifact readback mismatch"

    # Interchange copy for third-party 3DGS viewers (流程手册 4.1 ".splat 导出").
    # The npz stays the artifact of record -- it is what the renderer consumes
    # and what the registry hashes.  COLOR_DIRECT_RGB is not a preference: the
    # `rasterization` call above is handed a [N,3] colors tensor, which gsplat
    # treats as literal RGB rather than an SH band, so the PLY has to re-encode
    # those values into f_dc for a viewer to show the same colours.
    ply_report = write_splat_ply(
        out_dir / "gs_r0.splat.ply",
        means_splat_m=means, quats_wxyz=quats, scales_m=scales,
        opacities=opacities, sh_coefficients=sh,
        color_convention=COLOR_DIRECT_RGB,
    )

    # re-render from the RE-READ artifact to prove the round trip
    params_rt = [
        torch.tensor(reread.means_splat_m, device=DEVICE),
        torch.tensor(reread.quats_wxyz, device=DEVICE),
        torch.log(torch.tensor(reread.scales_m, device=DEVICE)),
        torch.logit(torch.tensor(reread.opacities, device=DEVICE)),
        torch.tensor(reread.sh_coefficients[:, 0, :], device=DEVICE),
    ]

    def eval_split(cams, gts, masks):
        rends = render_gsplat(params_rt, cams)
        return evaluate(rends, gts, masks), [r.cpu().numpy() for r in rends]

    m_train, r_train = eval_split(train_cams, train_imgs, train_masks)
    m_dev, r_dev = eval_split(dev_cams, dev_imgs, dev_masks)
    m_test, r_test = eval_split(test_cams, test_imgs, test_masks)

    # contact sheet: GT vs render on a few test views
    sheet = Image.new("RGB", (512 * 4, 512 * 2), (20, 20, 20))
    for k in range(4):
        sheet.paste(Image.fromarray((test_imgs[k] * 255).astype(np.uint8)), (k * 512, 0))
        sheet.paste(Image.fromarray((r_test[k] * 255).astype(np.uint8)), (k * 512, 512))
    sheet.save(out_dir / "contact_sheet_gs_vs_gt.png")

    peak_vram_mib = torch.cuda.max_memory_allocated() / 1024 / 1024
    report = {
        "schema": SCHEMA,
        "asset_id": args.asset,
        "condition": args.condition,
        "iters": args.iters,
        "gsplat_cuda_load": gsplat_load,
        "init_points": int(n_init),
        "train_time_s": round(train_time, 1),
        "peak_vram_mib": round(peak_vram_mib, 1),
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "artifact_npz": str(npz_path),
        "artifact_sha256": artifact_sha,
        "interchange_ply": ply_report,
        "metrics_train": m_train,
        "metrics_dev": m_dev,
        "metrics_test": m_test,
        "role": "R0_TOOLCHAIN_SMOKE_NOT_A_GENERATOR_CLAIM",
    }
    (out_dir / "gs_r0_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
