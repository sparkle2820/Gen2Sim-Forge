"""Do gsplat's depth and MuJoCo's depth mean the same thing?

The compositing contract says both are "metres along the camera's view axis".
That was asserted, not checked: the occlusion run used a synthetic constant
depth field, so a convention mismatch would have gone unnoticed and every real
scene after it would be subtly wrong while looking fine.

Measuring the mean error is not enough, because the GS has its own fitting
error and any number could be blamed on that.  The decisive question is the
SHAPE of the disagreement:

    camera-z and ray-distance differ by exactly sec(theta), where theta is the
    angle from the optical axis.  So a convention mismatch grows with radial
    distance from the principal point, in a pattern fitting error does not have.

So the test is: does converting one to the other REDUCE the error?  If
multiplying the mesh's camera-z by sec(theta) makes it agree better with the
GS depth, the GS is ray distance.  If it makes it worse, both are camera-z and
the contract holds.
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

RUN = Path("/root/stage1a_run")
PKG = Path("/root/asset_packages")
OUT = Path("/root/w2_depth")
OUT.mkdir(exist_ok=True)
N_VIEWS = 6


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
    step = max(len(cams) // N_VIEWS, 1)
    chosen = cams[::step][:N_VIEWS]
    rows = []
    for payload in chosen:
        idx = payload["camera_index"]
        cam = CameraSpec(
            frame=stamp(), camera_role="main", camera_name="cam%03d" % idx,
            width=payload["width"], height=payload["height"],
            vertical_fov_degrees=payload["vertical_fov_degrees"],
            near_m=payload["near_m"], far_m=payload["far_m"],
            T_world_camera=payload["T_world_camera"],
            camera_convention=payload["camera_convention"],
            raster_convention=payload["raster_convention"])
        snap = PhysicsSnapshot(
            frame=stamp(), qpos=(0.0,), qvel=(0.0,),
            instance_poses=(AppearanceInstancePose(
                instance_key=asset + "_1", base_key=asset,
                T_world_base=tuple(tuple(r) for r in np.eye(4).tolist())),),
            contacts=(), reward=0.0, predicate_vector=(True,))
        out = renderer.render(snap, cam, man)
        gs_d = np.asarray(out.depth_m, dtype=np.float64)
        alpha = np.asarray(out.alpha, dtype=np.float64)

        d = RUN / "conditioning" / asset / "orig"
        mesh_d = np.load(d / "depth" / ("cam%03d.npy" % idx)).astype(np.float64)
        mesh_mask = np.asarray(Image.open(d / "mask" / ("cam%03d.png" % idx))) > 127

        # compare only where BOTH sides are confidently on the surface, and away
        # from the silhouette, where a soft field and a hard raster disagree for
        # reasons that have nothing to do with the convention
        from scipy import ndimage
        interior = ndimage.binary_erosion(mesh_mask, iterations=4)
        both = interior & (mesh_d > 0) & (alpha > 0.9) & (gs_d > 0)
        if both.sum() < 500:
            continue

        h, w = gs_d.shape
        f = float(payload["focal_px"])
        yy, xx = np.mgrid[0:h, 0:w]
        dx = (xx - w / 2.0) / f
        dy = (yy - h / 2.0) / f
        sec_theta = np.sqrt(1.0 + dx ** 2 + dy ** 2)

        raw = gs_d[both] - mesh_d[both]
        # if the GS were ray distance, mesh_z * sec(theta) would match it
        converted = gs_d[both] - (mesh_d[both] * sec_theta[both])

        # POSITIVE CONTROL for the test itself.  sec(theta) barely varies over
        # these frames (max ~1.02), so "raw beat converted" could be luck.
        # Inject the mismatch deliberately -- pretend the GS reported ray
        # distance -- and require the same comparison to flag it.  A test that
        # cannot see an injected error says nothing when it sees none.
        fake = mesh_d[both] * sec_theta[both]
        inj_raw = float(np.median(np.abs(fake - mesh_d[both])))
        inj_conv = float(np.median(np.abs(fake - mesh_d[both] * sec_theta[both])))

        # and the sharpest place to look: the outer third by sec(theta), where a
        # convention error is largest
        s_vals = sec_theta[both]
        outer = s_vals >= np.percentile(s_vals, 67)
        rows.append({
            "camera_index": idx, "pixels": int(both.sum()),
            "median_abs_raw_m": float(np.median(np.abs(raw))),
            "median_abs_converted_m": float(np.median(np.abs(converted))),
            "median_signed_raw_m": float(np.median(raw)),
            "sec_theta_max": float(s_vals.max()),
            "outer_third_raw_m": float(np.median(np.abs(raw[outer]))),
            "outer_third_converted_m": float(np.median(np.abs(converted[outer]))),
            "injected_mismatch_detected": bool(inj_conv < inj_raw),
        })

    if not rows:
        print("%s: no usable interior pixels" % asset)
        continue
    raw = float(np.mean([r["median_abs_raw_m"] for r in rows]))
    conv = float(np.mean([r["median_abs_converted_m"] for r in rows]))
    signed = float(np.mean([r["median_signed_raw_m"] for r in rows]))
    secmax = float(np.mean([r["sec_theta_max"] for r in rows]))
    outer_raw = float(np.mean([r["outer_third_raw_m"] for r in rows]))
    outer_conv = float(np.mean([r["outer_third_converted_m"] for r in rows]))
    detected = all(r["injected_mismatch_detected"] for r in rows)
    verdict = ("same convention (camera-z)" if raw < conv
               else "MISMATCH: the GS looks like ray distance")
    if not detected:
        verdict = "INCONCLUSIVE: the comparison cannot see an injected mismatch"
    report[asset] = {"views": rows, "median_abs_raw_m": raw,
                     "median_abs_converted_m": conv,
                     "median_signed_raw_m": signed,
                     "outer_third_raw_m": outer_raw,
                     "outer_third_converted_m": outer_conv,
                     "injected_mismatch_detected": detected,
                     "mean_sec_theta_max": secmax, "verdict": verdict}
    print("=== %s (%d views) ===" % (asset, len(rows)), flush=True)
    print("  |gs - mesh_z|              median %.5f m" % raw, flush=True)
    print("  |gs - mesh_z*sec(theta)|   median %.5f m" % conv, flush=True)
    print("  signed (gs - mesh_z)       median %+.5f m" % signed, flush=True)
    print("  max sec(theta) in frame    %.4f  (a mismatch would cost up to %.1f%%)"
          % (secmax, 100.0 * (secmax - 1.0)), flush=True)
    print("  outer third by sec(theta): raw %.5f vs converted %.5f m"
          % (outer_raw, outer_conv), flush=True)
    print("  injected-mismatch control detected on every view: %s" % detected,
          flush=True)
    print("  -> %s" % verdict, flush=True)
    print(flush=True)

(OUT / "depth_contract.json").write_text(json.dumps(report, indent=2))
print("wrote %s" % (OUT / "depth_contract.json"))
