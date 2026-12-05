#!/usr/bin/env python3
"""Stage1 A: conditioning renders -- original / G_ref grey / collision grey.

For each pilot asset this module builds deterministic MuJoCo models carrying
the frozen camera list, then renders three (+1) conditions from the exact same
cameras:

- ``orig``      the asset's original materials (toaster: the kitchen's flat
                grey; its semi-transparent debug collision box is made
                invisible and that edit is recorded).
- ``gref``      the original visible surface as flat grey (G_ref).
- ``coll``      the collision surface (box compound / wrapper box) as flat
                grey, visual mesh hidden.
- ``proctruth`` toaster only: a generated two-colour checker texture, clearly
                recorded as synthetic tool-chain truth, never presented as a
                real photo.

Outputs per condition and camera: RGB PNG, float32 depth in **camera-z
metres** (0 = no hit; MuJoCo's raw depth convention is measured once at
startup and recorded), and an exact instance mask from MuJoCo's segmentation
buffer -- no colour-threshold heuristics (the S0 three-colour approach does
not transfer to real assets).

Source files are never modified: all edited XMLs are written into the run dir.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

# Walk up to `pipeline/` by name, not by a fixed dirname() count: the
# 2026-09-04 split moved modules a level deeper and broke every hardcoded-depth
# bootstrap silently.  Pinned by `meta/test_modpath_bootstrap.py`.
_p = os.path.abspath(__file__)
while os.path.basename(_p) != "pipeline" and _p != "/":
    _p = os.path.dirname(_p)
sys.path.insert(0, _p)
from _modpath import setup as _modpath_setup  # noqa: E402
_modpath_setup()

import mujoco  # noqa: E402
from PIL import Image  # noqa: E402

SCHEMA = "stage1a_conditioning_v1"
GREY = "0.55 0.55 0.55 1.0"

CONDITIONS = ("orig", "gref", "coll")
CONDITIONS_TOASTER = CONDITIONS + ("proctruth",)


# --------------------------------------------------------------------------
# XML surgery
# --------------------------------------------------------------------------

def _load(mjcf: Path) -> ET.ElementTree:
    return ET.parse(mjcf)


def _visual_geoms(root) -> list[ET.Element]:
    out = []
    for body in root.iter("body"):
        for g in body.findall("geom"):
            if g.get("type", "sphere") == "mesh":
                out.append(g)
    return out


def _collision_geoms(root) -> list[ET.Element]:
    out = []
    for body in root.iter("body"):
        for g in body.findall("geom"):
            if g.get("type", "sphere") != "mesh":
                out.append(g)
    return out


def make_condition_xml(
    mjcf: Path,
    condition: str,
    cameras: list[dict],
    out_path: Path,
    extra_material: dict | None = None,
    base_body_name: str | None = None,
) -> Path:
    """Write a run-local MJCF: condition materials + injected fixed cameras.

    Each condition XML keeps only the geoms that define its surface (visual
    mesh for orig/gref, collision geoms for coll).  Transparent-but-present
    geoms would still claim pixels in the segmentation buffer, so removed
    rather than hidden.  The physics snapshot comes from the unmodified model
    in stage1a_asset_import; these XMLs are render-only artifacts.

    ``base_body_name`` pins the frame.  The canonical mesh and the camera plan
    both live in the base body's local frame -- ``stage1a_asset_import``
    reconstructs vertices with ``body_pos``/``body_quat`` removed -- so the
    condition render has to place that body at the origin too.  Measured on
    2026-09-10 with A07 akita_black_bowl, whose source MJCF puts the body at
    ``pos="0 -0.1 0"``: leaving the pose in shifted the rendered object 0.1 m
    off the cameras' look-at target and drove the bake-back control to
    silhouette IoU 0.093 and depth p95 0.128 m.  A01/A04/A06 all happen to sit
    at the origin, which is why three passing assets never exposed this.
    """
    tree = _load(mjcf)
    root = tree.getroot()
    removed = {"visual": 0, "collision": 0}

    if base_body_name:
        for body in root.iter("body"):
            if body.get("name") == base_body_name:
                body.set("pos", "0 0 0")
                body.set("quat", "1 0 0 0")
                break

    # the condition XML lives in the run dir, so resolve every asset path
    # against the source XML's directory and pin it absolutely
    base_dir = mjcf.parent
    compiler_el = root.find("compiler")
    src_meshdir = (compiler_el.get("meshdir") if compiler_el is not None else None) or ""
    for mesh in root.iter("mesh"):
        f = mesh.get("file")
        if f and not Path(f).is_absolute():
            mesh.set("file", str((base_dir / src_meshdir / f).resolve()))
    for tex in root.iter("texture"):
        f = tex.get("file")
        if f and not Path(f).is_absolute():
            tex.set("file", str((base_dir / src_meshdir / f).resolve()))
    if compiler_el is not None:
        compiler_el.attrib.pop("meshdir", None)

    for body in root.iter("body"):
        for g in list(body.findall("geom")):
            is_visual = g.get("type", "sphere") == "mesh"
            if condition in ("orig", "gref", "proctruth"):
                if not is_visual:
                    body.remove(g)
                    removed["collision"] += 1
                    continue
                if condition == "gref":
                    g.set("material", "")
                    g.set("rgba", GREY)
                elif condition == "proctruth":
                    g.set("material", "procedural_tool_truth")
                    g.set("rgba", "1 1 1 1")
            elif condition == "coll":
                if is_visual:
                    body.remove(g)
                    removed["visual"] += 1
                    continue
                g.set("rgba", GREY)
                g.set("material", "")

    asset_el = root.find("asset")
    if condition == "proctruth":
        if asset_el is None:
            asset_el = ET.SubElement(root, "asset")
        ET.SubElement(
            asset_el, "texture",
            {"name": "proc_truth_tex", "type": "2d", "file": extra_material["texture_file"]},
        )
        ET.SubElement(
            asset_el, "material",
            {"name": "procedural_tool_truth", "texture": "proc_truth_tex",
             "texrepeat": "1 1", "texuniform": "false", "shininess": "0.1"},
        )

    worldbody = root.find("worldbody")
    for cam in cameras:
        c2w = np.array(cam["T_world_camera"], dtype=np.float64)
        R = c2w[:3, :3]
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, R.reshape(9).astype(np.float64))
        ET.SubElement(
            worldbody, "camera",
            {
                "name": f"cam{cam['camera_index']:03d}",
                "mode": "fixed",
                "pos": " ".join(f"{v:.12g}" for v in c2w[:3, 3]),
                "quat": " ".join(f"{v:.12g}" for v in quat),
            },
        )

    # offscreen framebuffer must cover the render size (MuJoCo default is 640x480)
    max_w = max(c["width"] for c in cameras)
    max_h = max(c["height"] for c in cameras)
    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    global_el = visual.find("global")
    if global_el is None:
        global_el = ET.SubElement(visual, "global")
    global_el.set("offwidth", str(max_w))
    global_el.set("offheight", str(max_h))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tree.write(out_path, encoding="utf-8", xml_declaration=False)
    out_path.with_suffix(".removed_geoms.json").write_text(
        json.dumps(removed, indent=2), encoding="utf-8"
    )
    return out_path


def make_procedural_checker(path: Path, squares: int = 8, size: int = 512) -> dict:
    """Two-colour checker with an orientation marker; declared synthetic."""
    half = size // (squares * 2)
    idx = np.arange(size) // half
    checker = (idx[:, None] + idx[None, :]) % 2  # 0/1 checkerboard, HxW
    rgb = np.where(checker[..., None] == 0,
                   np.array([25, 25, 60], dtype=np.uint8),
                   np.array([205, 205, 220], dtype=np.uint8)).astype(np.uint8)
    # orientation marker: red square in the top-left UV corner
    rgb[: size // 16, : size // 16] = (220, 30, 30)
    Image.fromarray(rgb).save(path)
    return {
        "generator": "stage1a_conditioning.make_procedural_checker",
        "params": {"squares": squares, "size": size, "colors": "grey checker + red orientation marker"},
        "declaration": "SYNTHETIC_TOOL_TRUTH_NOT_A_PHOTO",
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------

def measure_mujoco_depth_convention() -> str:
    """Determine MuJoCo depth semantics once, empirically, per session.

    Renders a box face perpendicular to the view axis; for such a face the
    centre pixel gives the true distance under either convention, while an
    off-axis pixel separates ray distance (larger) from camera-z (constant).
    """
    xml = """
<mujoco>
  <worldbody>
    <camera name="dcam" pos="0 -1 0" quat="0.7071068 0.7071068 0 0"/>
    <geom name="wall" type="box" size="1 0.001 1" pos="0 0 0"/>
  </worldbody>
</mujoco>
"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, 128, 128)
    r.enable_depth_rendering()
    r.update_scene(d, camera=0)
    depth = r.render()
    r.disable_depth_rendering()
    r.close()
    cx, cy = 64, 64
    center = float(depth[cy, cx])
    off = float(depth[cy, cx + 40])
    if abs(off - center) < 1e-4:
        return "camera_z_m_along_view_axis"
    if off > center:
        return "ray_distance_m_requires_cos_correction"
    return f"UNKNOWN center={center} off={off}"


def render_condition(
    model_path: Path,
    cameras: list[dict],
    out_dir: Path,
    mask_geom_ids: list[int],
    depth_convention: str,
    lookat_target: list[float],
) -> dict:
    """Render RGB/depth/mask for every camera of one compiled condition model.

    Depth is stored as **camera-z metres** (float32, 0 = no hit; the MuJoCo
    buffer is measured once per session and converted if it is ray distance).
    Background zeroing uses the exact segmentation buffer, not a colour
    threshold.
    """
    rgb_dir, depth_dir, mask_dir = out_dir / "rgb", out_dir / "depth", out_dir / "mask"
    for d in (rgb_dir, depth_dir, mask_dir):
        d.mkdir(parents=True, exist_ok=True)
    focal = float(cameras[0]["focal_px"])
    cx = cameras[0]["width"] / 2.0
    cy = cameras[0]["height"] / 2.0

    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    renderer = mujoco.Renderer(model, 512, 512)
    manifest = {"depth_stored_as": "camera_z_m", "mujoco_depth_convention": depth_convention,
                "frames": []}

    for cam in cameras:
        name = f"cam{cam['camera_index']:03d}"
        cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name)
        if cam_id < 0:
            raise RuntimeError(f"camera {name} missing in {model_path}")
        # camera identity check: compiled pose must equal the frozen plan
        c2w_plan = np.array(cam["T_world_camera"])
        c2w_compiled = np.eye(4)
        c2w_compiled[:3, :3] = data.cam_xmat[cam_id].reshape(3, 3)
        c2w_compiled[:3, 3] = data.cam_xpos[cam_id]
        err = float(np.abs(c2w_compiled - c2w_plan).max())
        if err > 1e-9:
            raise RuntimeError(f"camera {name} pose mismatch plan vs compiled: {err}")

        renderer.update_scene(data, camera=cam_id)
        rgb = renderer.render()
        Image.fromarray(rgb).save(rgb_dir / f"{name}.png")

        renderer.enable_depth_rendering()
        renderer.update_scene(data, camera=cam_id)
        raw_depth = renderer.render().copy().astype(np.float64)
        renderer.disable_depth_rendering()

        if depth_convention == "ray_distance_m_requires_cos_correction":
            yy, xx = np.indices(raw_depth.shape)
            dx, dy = xx - cx, yy - cy
            cos_theta = focal / np.sqrt(focal**2 + dx**2 + dy**2)
            depth = raw_depth * cos_theta
        elif depth_convention == "camera_z_m_along_view_axis":
            depth = raw_depth
        else:
            raise RuntimeError(f"unhandled MuJoCo depth convention: {depth_convention}")

        renderer.enable_segmentation_rendering()
        renderer.update_scene(data, camera=cam_id)
        seg = renderer.render().copy()
        renderer.disable_segmentation_rendering()

        # seg channels: [..., 0] = object id, [..., 1] = object type
        # (verified empirically: a hit reads [geom_id, 5] with mjOBJ_GEOM=5)
        geom_type = int(mujoco.mjtObj.mjOBJ_GEOM)
        objtype, objid = seg[..., 1], seg[..., 0]
        segid = np.where(objtype == geom_type, objid, -1)
        mask = np.isin(segid, mask_geom_ids)
        Image.fromarray((mask * 255).astype(np.uint8)).save(mask_dir / f"{name}.png")

        # depth: camera-z metres, 0 = no hit (background zeroed via the exact
        # segmentation, not a colour threshold)
        depth = depth * mask
        np.save(depth_dir / f"{name}.npy", depth.astype(np.float32))
        np.save(depth_dir / f"{name}_raw.npy", raw_depth.astype(np.float32))

        # look-at positive control: the orbit target must project to the image
        # centre.  This is the guard that catches camera-convention drift.
        c2w = c2w_plan
        lookat = np.array(lookat_target)
        t_cam = c2w[:3, :3].T @ (lookat - c2w[:3, 3])
        f = float(cam["focal_px"])
        px = cam["width"] / 2.0 + f * (t_cam[0] / -t_cam[2])
        py = cam["height"] / 2.0 - f * (t_cam[1] / -t_cam[2])
        reproj_err = float(np.hypot(px - cam["width"] / 2.0, py - cam["height"] / 2.0))
        if reproj_err > 0.5:
            raise RuntimeError(
                f"camera {name}: look-at target reprojects {reproj_err:.3f}px off centre "
                "-- camera convention broken"
            )

        manifest["frames"].append(
            {
                "camera_index": cam["camera_index"],
                "camera_name": name,
                "c2w_check_max_abs_err": err,
                "lookat_reprojection_err_px": reproj_err,
                "rgb": f"rgb/{name}.png",
                "depth_camera_z": f"depth/{name}.npy",
                "depth_raw": f"depth/{name}_raw.npy",
                "mask": f"mask/{name}.png",
                "mask_pixels": int(mask.sum()),
            }
        )

    renderer.close()
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--assets", default="A01,A04,A06")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    report_path = run_dir / "import_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    inv_by_id = {r["asset_id"]: r for r in report["assets"]}

    # one global depth-convention measurement (MuJoCo behaviour, not per asset)
    conv = measure_mujoco_depth_convention()

    out_report = {"schema": SCHEMA, "mujoco_depth_convention": conv, "assets": {}}

    for asset_id in [a.strip() for a in args.assets.split(",")]:
        info = inv_by_id[asset_id]
        mjcf = Path(info["mjcf_used"])
        prov = json.loads(
            (run_dir / "canonical_asset" / asset_id / "provenance.json").read_text(encoding="utf-8")
        )

        cameras = []
        for split in ("train", "dev", "test"):
            payload = json.loads(
                (run_dir / f"camera_{split}_{asset_id}.json").read_text(encoding="utf-8")
            )
            cameras.extend(payload["cameras"])

        asset_out = run_dir / "conditioning" / asset_id
        conditions = CONDITIONS_TOASTER if asset_id == "A06" else CONDITIONS
        asset_report = {"conditions": {}}

        for condition in conditions:
            xml_path = asset_out / condition / "model.xml"
            extra = None
            if condition == "proctruth":
                (asset_out / condition).mkdir(parents=True, exist_ok=True)
                tex_info = make_procedural_checker(asset_out / condition / "proc_truth.png")
                extra = {"texture_file": "proc_truth.png"}
                (asset_out / condition / "proc_truth_record.json").write_text(
                    json.dumps(tex_info, indent=2), encoding="utf-8"
                )
            make_condition_xml(mjcf, condition, cameras, xml_path, extra,
                               base_body_name=prov.get("base_body_name"))

            # resolve mask geom ids from the compiled condition model
            model = mujoco.MjModel.from_xml_path(str(xml_path))
            if condition == "coll":
                mask_ids = [
                    g for g in range(model.ngeom)
                    if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH
                    and (model.geom_contype[g] or model.geom_conaffinity[g])
                ]
            else:
                mask_ids = [
                    g for g in range(model.ngeom)
                    if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
                ]

            bbox_center = [
                0.5 * (lo + hi)
                for lo, hi in zip(prov["bbox_min_m"], prov["bbox_max_m"])
            ]
            cond_manifest = render_condition(
                xml_path, cameras, asset_out / condition, mask_ids, conv, bbox_center
            )
            cond_manifest["condition"] = condition
            cond_manifest["model_xml"] = str(xml_path)
            cond_manifest["mask_geom_ids"] = mask_ids
            asset_report["conditions"][condition] = cond_manifest
            print(f"{asset_id} {condition}: rendered {len(cond_manifest['frames'])} frames")

        out_report["assets"][asset_id] = asset_report

    (run_dir / "conditioning_manifest.json").write_text(
        json.dumps(out_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"depth convention: {conv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
