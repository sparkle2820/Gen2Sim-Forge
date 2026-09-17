#!/usr/bin/env python
"""Render G01 at an x1 split's target poses with the compiled conditioning
model (orig/model.xml + injected cameras): the ground-truth control row for
the video-orbit experiment, and the check that the pose chain is right --
frame 0 must reproduce the centre crop of the source view pixel for pixel.

Writes conditioning/G01/gt_x1<tag>/{rgb,mask,depth}/cam1000..1015 in the same
layout the S3 loader reads (mask from the segmentation buffer, depth camera-z).
"""
import argparse
import json
import re
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

RUN = Path("/root/w5_appearance/run")
ASSET = "G01"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    split = f"x1{args.tag}"
    plan = json.loads((RUN / f"camera_{split}_{ASSET}.json").read_text())
    cams = plan["cameras"]
    W, H = cams[0]["width"], cams[0]["height"]
    src = RUN / "conditioning" / ASSET / "orig" / "model.xml"
    xml = src.read_text()
    inject = ""
    for c in cams:
        T = np.array(c["T_world_camera"])
        inject += '<camera name="cam%03d" pos="%r %r %r" xyaxes="%r %r %r %r %r %r" fovy="%r"/>\n' % (
            c["camera_index"], *T[:3, 3].tolist(), *T[:3, 0].tolist(), *T[:3, 1].tolist(), c["vertical_fov_degrees"])
    assert xml.count("</worldbody>") == 1
    xml = xml.replace("</worldbody>", inject + "</worldbody>")
    out_xml = RUN / "conditioning" / ASSET / f"gt_{split}" / "model.xml"
    out_xml.parent.mkdir(parents=True, exist_ok=True)
    out_xml.write_text(xml)
    # the compiled model resolves relative asset paths against the xml's dir;
    # keep it next to the original so meshdir/texturedir still resolve.
    model = mujoco.MjModel.from_xml_string(xml, {}) if False else mujoco.MjModel.from_xml_path(str(_alongside(src, xml)))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    mask_ids = [g for g in range(model.ngeom) if model.geom_contype[g] == 0 or True]  # all geoms of the visual model
    removed = RUN / "conditioning" / ASSET / "model.removed_geoms.json"
    manifest = json.loads((RUN / "conditioning_manifest.json").read_text()) if (RUN / "conditioning_manifest.json").exists() else {}
    out = out_xml.parent
    for d in ("rgb", "mask", "depth"):
        (out / d).mkdir(exist_ok=True)
    renderer = mujoco.Renderer(model, H, W)
    geom_type = int(mujoco.mjtObj.mjOBJ_GEOM)
    rows = []
    for c in cams:
        name = f"cam{c['camera_index']:03d}"
        cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name)
        assert cid >= 0, name
        c2w = np.eye(4); c2w[:3, :3] = data.cam_xmat[cid].reshape(3, 3); c2w[:3, 3] = data.cam_xpos[cid]
        err = float(np.abs(c2w - np.array(c["T_world_camera"])).max())
        assert err < 1e-6, (name, err)
        renderer.update_scene(data, camera=cid)
        rgb = renderer.render().copy()
        renderer.enable_depth_rendering(); renderer.update_scene(data, camera=cid)
        depth = renderer.render().copy().astype(np.float32); renderer.disable_depth_rendering()
        renderer.enable_segmentation_rendering(); renderer.update_scene(data, camera=cid)
        seg = renderer.render().copy(); renderer.disable_segmentation_rendering()
        mask = seg[..., 1] == geom_type
        Image.fromarray(rgb).save(out / "rgb" / f"{name}.png")
        Image.fromarray((mask * 255).astype(np.uint8)).save(out / "mask" / f"{name}.png")
        np.save(out / "depth" / f"{name}.npy", (depth * mask).astype(np.float32))
        rows.append({"camera": name, "c2w_err": err, "mask_frac": float(mask.mean())})
    renderer.close()
    # pose-chain check: frame 0 == centre crop of the source view
    gen_dir = Path("/root/x1_video/gen") / args.tag
    crop = np.asarray(Image.open(gen_dir / "input_crop.png").convert("RGB")).astype(np.float32)
    f0 = np.asarray(Image.open(out / "rgb" / f"cam{cams[0]['camera_index']:03d}.png").convert("RGB")).astype(np.float32)
    mse = float(np.mean((crop - f0) ** 2))
    psnr = 99.0 if mse == 0 else float(10 * np.log10(255 ** 2 / mse))
    print("frame0 vs input_crop: PSNR %.2f dB, max abs diff %d" % (psnr, int(np.abs(crop - f0).max())))
    print("mask frac per frame:", [round(r["mask_frac"], 3) for r in rows])
    (out / "render_manifest.json").write_text(json.dumps({"split": split, "frame0_vs_input_psnr_db": psnr, "frames": rows}, indent=1))
    print("DONE", out)


def _alongside(src, xml):
    p = src.parent / "model.x1tmp.xml"
    p.write_text(xml)
    return p


if __name__ == "__main__":
    main()
