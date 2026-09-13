"""W2: drive the real AppearanceRenderer and pair its output with the native render.

Everything up to now called gsplat directly from scripts.  This goes through the
protocol the rest of the system is written against -- a PhysicsSnapshot, a
CameraSpec and an AppearanceAssetManifest in, a RenderedAppearance out -- and
pairs the result with the native MuJoCo render of the SAME state, which the
frozen conditioning set already provides for these cameras.

The question is not "does the GS look good" (S3 answered that with PSNR/SSIM).
It is "is the interface wired to the right asset, the right pose and the right
camera", which a picture that merely looks plausible cannot answer.  So a
negative runs alongside: the same call with the instance pose displaced by 5 mm.
If the paired metrics do not move, the comparison proves nothing and neither
would any later use of it.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline")
sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline/appearance")
sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline/assets")
import _modpath  # noqa: F401
_modpath.setup()

from appearance_geometry_gate import silhouette_iou  # noqa: E402
from appearance_gsplat_artifact import COLOR_DIRECT_RGB, file_sha256  # noqa: E402
from appearance_manifest import AppearanceAssetManifest  # noqa: E402
from appearance_renderer import (  # noqa: E402
    AppearanceInstancePose, CameraSpec, FrameStamp, PhysicsSnapshot)
from asset_package import load_package  # noqa: E402
from gsplat_renderer import GsplatAppearanceRenderer  # noqa: E402

RUN = Path("/root/stage1a_run")
PKG = Path("/root/asset_packages")
OUT = Path("/root/w2_pairs")
OUT.mkdir(exist_ok=True)
# the frozen test split uses its own camera indices, not 0..31
N_VIEWS = 4


def stamp():
    return FrameStamp(world_index=0, task_slot=0, state_id="canonical_rest",
                      episode_index=0, control_step=0, physics_substep=0,
                      sim_time_s=0.0, sample_phase="post_reset")


def manifest_for(asset, package):
    art = Path(package["appearance"]["artifact"]["path"])
    art = art if art.is_absolute() else PKG / asset / art
    # the manifest requires a real point count for a splat; read it from the
    # artifact rather than defaulting, since a wrong count here would be a
    # silent identity error
    with np.load(art) as archive:
        point_count = int(archive["means_splat_m"].shape[0])
    return AppearanceAssetManifest(
        schema_version=1, base_key=asset, kind="gaussian_splat",
        artifact_uri="artifact://%s" % art.name,
        artifact_sha256=file_sha256(art),
        producer="stage1a_gs_r0", producer_version="dense300",
        config_sha256="0" * 64, source="pilot", license="internal",
        redistribution="none",
        point_count=point_count, sh_degree=0, storage_format="gsplat_npz_v2", length_unit="m",
        T_object_splat=tuple(tuple(r) for r in package["appearance"]["T_object_splat"]),
        camera_convention="mujoco_opengl_c2w",
        training_view_manifest_sha256="0" * 64, qa_status="PASS",
        qa_reasons=(), qa_report_sha256="0" * 64), art


def cameras(asset):
    payload = json.loads((RUN / ("camera_test_%s.json" % asset)).read_text())["cameras"]
    f = stamp()
    out = []
    for cam in payload:
        out.append((cam["camera_index"], CameraSpec(
            frame=f, camera_role="main", camera_name="cam%03d" % cam["camera_index"],
            width=cam["width"], height=cam["height"],
            vertical_fov_degrees=cam["vertical_fov_degrees"],
            near_m=cam["near_m"], far_m=cam["far_m"],
            T_world_camera=cam["T_world_camera"],
            camera_convention=cam["camera_convention"],
            raster_convention=cam["raster_convention"])))
    return out


def native(asset, index):
    d = RUN / "conditioning" / asset / "orig"
    rgb = np.asarray(Image.open(d / "rgb" / ("cam%03d.png" % index)).convert("RGB"))
    mask = np.asarray(Image.open(d / "mask" / ("cam%03d.png" % index))) > 127
    return rgb * mask[..., None], mask


def compare(gs_rgb, nat_rgb, nat_mask):
    gs_mask = gs_rgb.max(axis=2) > 5
    roi = nat_mask
    mae = float(np.abs(gs_rgb[roi].astype(np.float64)
                       - nat_rgb[roi].astype(np.float64)).mean()) if roi.any() else float("nan")
    return {"roi_rgb_mae_255": mae,
            "silhouette_iou": silhouette_iou(gs_mask, nat_mask)}


report = {}
for asset in ("A01", "A04", "A07"):
    pkg = load_package(PKG / asset / "package.json", expected_asset_id=asset)
    man, art = manifest_for(asset, pkg)
    renderer = GsplatAppearanceRenderer(lambda uri, p=art: p,
                                        assume_color_encoding=COLOR_DIRECT_RGB)
    cam_list = cameras(asset)
    step = max(len(cam_list) // N_VIEWS, 1)
    chosen = [cam_list[i][0] for i in range(0, len(cam_list), step)][:N_VIEWS]
    cams = dict(cam_list)
    rows = {"aligned": [], "displaced_5mm": []}
    for v in chosen:
        cam = cams[v]
        nat_rgb, nat_mask = native(asset, v)
        for label, offset in (("aligned", 0.0), ("displaced_5mm", 0.005)):
            T = np.eye(4)
            T[:3, 3] = (offset, 0.0, 0.0)
            snap = PhysicsSnapshot(
                frame=stamp(), qpos=(0.0,), qvel=(0.0,),
                instance_poses=(AppearanceInstancePose(
                    instance_key=asset + "_1", base_key=asset,
                    T_world_base=tuple(tuple(r) for r in T.tolist())),),
                contacts=(), reward=0.0, predicate_vector=(True,))
            out = renderer.render(snap, cam, man)
            assert out.renderer_backend == "gsplat_cuda"
            assert out.frame == snap.frame and out.camera is cam
            rows[label].append(compare(np.asarray(out.rgb), nat_rgb, nat_mask))
            if label == "aligned" and v == chosen[0]:
                Image.fromarray(np.concatenate(
                    [nat_rgb.astype(np.uint8), np.asarray(out.rgb)], axis=1)
                ).save(OUT / ("%s_native_vs_gs_cam%03d.png" % (asset, v)))

    summary = {k: {"roi_rgb_mae_255": float(np.mean([r["roi_rgb_mae_255"] for r in rs])),
                   "silhouette_iou": float(np.mean([r["silhouette_iou"] for r in rs]))}
               for k, rs in rows.items()}
    report[asset] = {"per_view": rows, "summary": summary,
                     "artifact_sha256": man.artifact_sha256}
    print("=== %s ===" % asset, flush=True)
    for label, s in summary.items():
        print("  %-14s ROI MAE %7.2f /255   silhouette IoU %.4f"
              % (label, s["roi_rgb_mae_255"], s["silhouette_iou"]), flush=True)
    d_mae = summary["displaced_5mm"]["roi_rgb_mae_255"] - summary["aligned"]["roi_rgb_mae_255"]
    d_iou = summary["aligned"]["silhouette_iou"] - summary["displaced_5mm"]["silhouette_iou"]
    print("  negative control moves MAE %+.2f and IoU %+.4f -> %s" % (
        d_mae, -d_iou,
        "discriminating" if (d_mae > 1.0 or d_iou > 0.01) else "NOT DISCRIMINATING"),
        flush=True)
    report[asset]["negative_control_discriminating"] = bool(d_mae > 1.0 or d_iou > 0.01)
    print(flush=True)

(OUT / "w2_pairs.json").write_text(json.dumps(report, indent=2))
print("wrote %s" % (OUT / "w2_pairs.json"))
