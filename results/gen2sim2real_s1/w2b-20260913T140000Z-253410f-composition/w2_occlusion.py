"""W2: does the composited asset actually go behind what is in front of it?

The pair-wise run showed the interface draws the right asset at the right pose.
It rendered one object on black, which cannot answer the question a policy
depends on: when something is between the camera and the asset, is the asset
hidden?

A synthetic occluder is enough and is better than a real gripper here, because
its depth is known exactly, so the expected occluded fraction is known exactly
too.  A bar is placed across the middle of the frame at a depth NEARER than the
asset, and the same bar is placed FARTHER as the negative.  If the occluded
fraction does not collapse when the bar moves behind, the composite is not
reading depth at all and every later scene would be wrong while looking fine.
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

from appearance_gsplat_artifact import COLOR_DIRECT_RGB, file_sha256  # noqa: E402
from appearance_manifest import AppearanceAssetManifest  # noqa: E402
from appearance_renderer import (  # noqa: E402
    AppearanceInstancePose, CameraSpec, FrameStamp, PhysicsSnapshot)
from asset_package import load_package  # noqa: E402
from gsplat_renderer import GsplatAppearanceRenderer  # noqa: E402
from scene_composition import composite, occlusion_report  # noqa: E402

RUN = Path("/root/stage1a_run")
PKG = Path("/root/asset_packages")
OUT = Path("/root/w2_occlusion")
OUT.mkdir(exist_ok=True)


def stamp():
    return FrameStamp(world_index=0, task_slot=0, state_id="canonical_rest",
                      episode_index=0, control_step=0, physics_substep=0,
                      sim_time_s=0.0, sample_phase="post_reset")


def manifest_for(asset, package):
    art = Path(package["appearance"]["artifact"]["path"])
    art = art if art.is_absolute() else PKG / asset / art
    with np.load(art) as a:
        n = int(a["means_splat_m"].shape[0])
    return AppearanceAssetManifest(
        schema_version=1, base_key=asset, kind="gaussian_splat",
        artifact_uri="artifact://%s" % art.name, artifact_sha256=file_sha256(art),
        producer="stage1a_gs_r0", producer_version="dense300",
        config_sha256="0" * 64, source="pilot", license="internal",
        redistribution="none", point_count=n, sh_degree=0,
        storage_format="gsplat_npz_v2", length_unit="m",
        T_object_splat=tuple(tuple(r) for r in package["appearance"]["T_object_splat"]),
        camera_convention="mujoco_opengl_c2w",
        training_view_manifest_sha256="0" * 64, qa_status="PASS",
        qa_reasons=(), qa_report_sha256="0" * 64), art


report = {}
for asset in ("A01", "A04", "A07"):
    pkg = load_package(PKG / asset / "package.json", expected_asset_id=asset)
    man, art = manifest_for(asset, pkg)
    renderer = GsplatAppearanceRenderer(lambda uri, p=art: p,
                                        assume_color_encoding=COLOR_DIRECT_RGB)
    cams = json.loads((RUN / ("camera_test_%s.json" % asset)).read_text())["cameras"]
    cam_payload = cams[0]
    idx = cam_payload["camera_index"]
    cam = CameraSpec(
        frame=stamp(), camera_role="main", camera_name="cam%03d" % idx,
        width=cam_payload["width"], height=cam_payload["height"],
        vertical_fov_degrees=cam_payload["vertical_fov_degrees"],
        near_m=cam_payload["near_m"], far_m=cam_payload["far_m"],
        T_world_camera=cam_payload["T_world_camera"],
        camera_convention=cam_payload["camera_convention"],
        raster_convention=cam_payload["raster_convention"])

    snap = PhysicsSnapshot(
        frame=stamp(), qpos=(0.0,), qvel=(0.0,),
        instance_poses=(AppearanceInstancePose(
            instance_key=asset + "_1", base_key=asset,
            T_world_base=tuple(tuple(r) for r in np.eye(4).tolist())),),
        contacts=(), reward=0.0, predicate_vector=(True,))
    out = renderer.render(snap, cam, man)
    gs_rgb = np.asarray(out.rgb)
    gs_depth = np.asarray(out.depth_m)
    gs_alpha = np.asarray(out.alpha)
    covered = gs_alpha >= 0.5
    if not covered.any():
        print("%s: the asset covers no pixel; skipping" % asset)
        continue
    median_depth = float(np.median(gs_depth[covered]))

    h, w = gs_alpha.shape
    native_rgb = np.zeros((h, w, 3), np.uint8)
    native_rgb[:, :] = (40, 90, 160)
    bar = slice(int(h * 0.42), int(h * 0.58))
    rows = {}
    for label, delta in (("occluder_in_front", -0.05), ("occluder_behind", +0.05)):
        native_depth = np.zeros((h, w), np.float32)
        native_depth[bar, :] = median_depth + delta
        comp = composite(gs_rgb, gs_depth, gs_alpha, native_rgb, native_depth)
        rep = occlusion_report(gs_alpha, gs_depth, native_depth)
        rows[label] = {"occluded_fraction": rep["occluded_fraction"],
                       "visible_pixels": rep["visible_pixels"],
                       "asset_pixels": rep["asset_pixels"]}
        Image.fromarray(comp["rgb"]).save(OUT / ("%s_%s.png" % (asset, label)))

    front = rows["occluder_in_front"]["occluded_fraction"]
    behind = rows["occluder_behind"]["occluded_fraction"]
    # the bar covers this share of the asset's own pixels
    expected = float((covered[bar, :].sum()) / covered.sum())
    ok = front > 0.5 * expected and behind < 0.02
    report[asset] = {"median_asset_depth_m": median_depth,
                     "bar_covers_fraction_of_asset": expected,
                     **rows, "verdict": "PASS" if ok else "FAIL"}
    print("=== %s ===" % asset, flush=True)
    print("  asset median depth %.4f m; the bar covers %.3f of the asset's pixels"
          % (median_depth, expected), flush=True)
    print("  occluder IN FRONT : occluded fraction %.3f" % front, flush=True)
    print("  occluder BEHIND   : occluded fraction %.3f" % behind, flush=True)
    print("  %s" % ("PASS -- depth ordering is being read" if ok else
                    "FAIL -- the composite is not reading depth"), flush=True)
    print(flush=True)

(OUT / "w2_occlusion.json").write_text(json.dumps(report, indent=2))
print("wrote %s" % (OUT / "w2_occlusion.json"))
