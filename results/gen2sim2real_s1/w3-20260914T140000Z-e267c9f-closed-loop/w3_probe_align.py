"""W3 probe B: does A01's rendering face land where LIBERO's cream cheese is?

Runs in ``appearance`` (gsplat), on the dump probe A wrote from the real task.

A01 was imported from LIBERO's own ``cream_cheese.xml``, so the two are the
same object -- but "same object" is not "same frame".  The canonical mesh was
reconstructed into the base body's local frame of the STANDALONE asset, whose
base body is called ``object``; in the task the body is
``cream_cheese_1_main``, wrapped by LIBERO's scene composer.  Any offset or
rotation introduced by that wrapping puts the rendering face somewhere the
physics face is not, and every downstream number would then be measured on a
misplaced object.

So this is the go/no-go, and it is measured the way the geometry gate measures
it: the silhouette the 3DGS produces against the silhouette the native
renderer produced for the same object, from the same camera, at the same
state.  The native silhouette is known exactly -- probe A rendered the scene
twice, once with the object's visual geom in the render group and once
without, and the pixels whose DEPTH changed are the object's, with no colour
thresholding involved.

MJWarp's depth buffer is not metres.  Probe A2 measured it:

    camera_z_m = buffer * depth_scale + znear,   saturating at buffer = 1

so the buffer is converted here before anything is compared against a metric
3DGS depth.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline")
sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline/appearance")
import _modpath  # noqa: F401
_modpath.setup()
from appearance_gsplat_artifact import COLOR_DIRECT_RGB, file_sha256  # noqa: E402
from appearance_manifest import AppearanceAssetManifest  # noqa: E402
from appearance_renderer import (  # noqa: E402
    AppearanceInstancePose, CameraSpec, FrameStamp, PhysicsSnapshot)
from asset_package import load_package  # noqa: E402
from gsplat_renderer import GsplatAppearanceRenderer, ensure_backend  # noqa: E402

PROBE = Path("/root/w3_probe")
PKG = Path("/root/asset_packages/A01")
ASSET = "A01"
ALPHA_FLOOR = 0.5
report = json.loads((PROBE / "w3_probe_scene.json").read_text())
RES = report["resolution"]
ZNEAR = report["vis_map"]["znear"]
DEPTH_SCALE = 1.0          # what probe A used


def stamp():
    return FrameStamp(world_index=0, task_slot=0, state_id="libero_10_t1_reset",
                      episode_index=0, control_step=0, physics_substep=0,
                      sim_time_s=0.0, sample_phase="post_reset")


def buffer_to_metres(buf: np.ndarray) -> np.ndarray:
    """MJWarp's depth buffer to the project's metric convention (0 = nothing)."""
    z = buf * DEPTH_SCALE + ZNEAR
    return np.where(buf >= 1.0 - 1e-6, 0.0, z).astype(np.float32)


ensure_backend()
pkg = load_package(PKG / "package.json", expected_asset_id=ASSET)
artifact = Path(pkg["appearance"]["artifact"]["path"])
artifact = artifact if artifact.is_absolute() else PKG / artifact
with np.load(artifact) as a:
    n_points = int(a["means_splat_m"].shape[0])
manifest = AppearanceAssetManifest(
    schema_version=1, base_key=ASSET, kind="gaussian_splat",
    artifact_uri="artifact://%s" % artifact.name,
    artifact_sha256=file_sha256(artifact),
    producer="stage1a_gs_r0", producer_version="dense300",
    config_sha256="0" * 64, source="pilot", license="internal",
    redistribution="none", point_count=n_points, sh_degree=0,
    storage_format="gsplat_npz_v2", length_unit="m",
    T_object_splat=tuple(tuple(float(v) for v in row)
                         for row in pkg["appearance"]["T_object_splat"]),
    camera_convention="mujoco_opengl_c2w",
    training_view_manifest_sha256="0" * 64, qa_status="PASS",
    qa_reasons=(), qa_report_sha256="0" * 64)
renderer = GsplatAppearanceRenderer(lambda uri, p=artifact: p,
                                    assume_color_encoding=COLOR_DIRECT_RGB)
print("A01 artifact %s  sha %s  %d gaussians" % (
    artifact.name, manifest.artifact_sha256[:12], n_points))
print("object body: %s at %s" % (
    report["target"]["body_name"],
    np.round(np.array(report["object_T_world_base"])[:3, 3], 4)))
print()

T_world_base = tuple(tuple(float(v) for v in row)
                     for row in report["object_T_world_base"])
snapshot = PhysicsSnapshot(
    frame=stamp(), qpos=(0.0,), qvel=(0.0,),
    instance_poses=(AppearanceInstancePose(
        instance_key=ASSET + "_1", base_key=ASSET, T_world_base=T_world_base),),
    contacts=(), reward=0.0, predicate_vector=(True,))

out = {"asset": ASSET, "artifact_sha256": manifest.artifact_sha256,
       "point_count": n_points, "cameras": {}}
for cam_name, entry in report["cameras"].items():
    T = report["camera_T_world_camera"][cam_name]
    cam = CameraSpec(
        frame=stamp(), camera_role="main" if "agent" in cam_name else "wrist",
        camera_name=cam_name, width=RES, height=RES,
        vertical_fov_degrees=entry["fovy_deg"],
        near_m=ZNEAR, far_m=float(report["vis_map"]["zfar"]),
        T_world_camera=tuple(tuple(float(v) for v in row) for row in T),
        camera_convention="mujoco_opengl_c2w",
        raster_convention="top_left_hwc_uint8")
    rendered = renderer.render(snapshot, cam, manifest)
    gs_rgb = np.asarray(rendered.rgb)
    gs_depth = np.asarray(rendered.depth_m)
    gs_alpha = np.asarray(rendered.alpha)
    gs_mask = gs_alpha >= ALPHA_FLOOR

    buf_with = np.load(PROBE / ("depth_with_%s.npy" % cam_name))
    buf_without = np.load(PROBE / ("depth_without_%s.npy" % cam_name))
    native_mask = np.abs(buf_with - buf_without) > 1e-4
    z_with = buffer_to_metres(buf_with)

    inter = int((gs_mask & native_mask).sum())
    union = int((gs_mask | native_mask).sum())
    iou = inter / union if union else float("nan")
    both = gs_mask & native_mask
    depth_bias = (float(np.median(gs_depth[both] - z_with[both]))
                  if both.any() and np.isfinite(z_with[both]).all() else None)

    def centroid(mask):
        if not mask.any():
            return [float("nan")] * 2
        ys, xs = np.nonzero(mask)
        return [float(xs.mean()), float(ys.mean())]

    c_gs, c_nat = centroid(gs_mask), centroid(native_mask)
    row = {"gs_pixels": int(gs_mask.sum()), "native_pixels": int(native_mask.sum()),
           "intersection": inter, "union": union, "iou": iou,
           "gs_centroid_px": c_gs, "native_centroid_px": c_nat,
           "centroid_gap_px": float(np.hypot(c_gs[0] - c_nat[0], c_gs[1] - c_nat[1])),
           "median_depth_gap_m": depth_bias,
           "gs_median_depth_m": float(np.median(gs_depth[gs_mask])) if gs_mask.any() else None,
           "native_median_depth_m": float(np.median(z_with[native_mask])) if native_mask.any() else None}
    out["cameras"][cam_name] = row
    print("=== %s ===" % cam_name)
    print("  GS silhouette %5d px | native %5d px | IoU %.4f" % (
        row["gs_pixels"], row["native_pixels"], iou))
    print("  centroid gap %.2f px   median depth: GS %.4f m vs native %.4f m (gap %s)" % (
        row["centroid_gap_px"], row["gs_median_depth_m"] or -1,
        row["native_median_depth_m"] or -1,
        "n/a" if depth_bias is None else "%.4f m" % depth_bias))

    native_rgb = np.load(PROBE / ("rgb_without_%s.npy" % cam_name))
    native_rgb = (np.clip(native_rgb, 0, 1) * 255).astype(np.uint8)
    overlay = native_rgb.copy()
    overlay[native_mask & ~gs_mask] = (235, 70, 60)     # native only
    overlay[gs_mask & ~native_mask] = (80, 140, 255)    # GS only
    overlay[both] = (60, 230, 90)                       # agree
    panel = np.concatenate([
        np.asarray(Image.open(PROBE / ("native_with_%s.png" % cam_name)).convert("RGB")),
        gs_rgb, overlay], axis=1)
    Image.fromarray(panel).save(PROBE / ("align_%s.png" % cam_name))
    print("  wrote align_%s.png (native | 3DGS | overlay: green agree, red native-only,"
          " blue GS-only)" % cam_name)
    print()

(PROBE / "w3_align.json").write_text(json.dumps(out, indent=1))
print("wrote", PROBE / "w3_align.json")
