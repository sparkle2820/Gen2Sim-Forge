#!/usr/bin/env python3
"""H0y V1 acceptance: the background swap must not move a single object pixel.

Independent of the patched code path: the camera is rebuilt from the recorded
`render_summary.json` and the segmentation is re-rendered here, so "which
pixels are object" is measured rather than inferred from the diff.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

import mujoco

VIEWS = {"top": (90.0, -89.0), "oblique": (45.0, -25.0), "side": (90.0, 0.0)}
MODES = ("collision", "visual", "overlay")


def load_summary(path: Path) -> dict:
    return json.loads((path / "render_summary.json").read_text())


def compare_summaries(before: dict, after: dict) -> list:
    problems = []
    b = dict(before)
    a = dict(after)
    b.pop("background_rgb", None)
    a.pop("background_rgb", None)
    # paths differ by output dir; compare them by suffix
    for key in ("candidate_grid", "comparison_grid"):
        if Path(a.get(key, "")).name != Path(b.get(key, "")).name:
            problems.append(f"grid name changed: {key}")
        a.pop(key, None)
        b.pop(key, None)
    for key in sorted(set(b) | set(a)):
        if key in ("candidate_grid", "comparison_grid"):
            continue
        if key == "visual_pixel_diffs":
            bd = {view: {k: v for k, v in row.items() if k != "heatmap"}
                  for view, row in (b.get(key) or {}).items()}
            ad = {view: {k: v for k, v in row.items() if k != "heatmap"}
                  for view, row in (a.get(key) or {}).items()}
            if bd != ad:
                problems.append(f"summary field changed: {key}: {bd!r} -> {ad!r}")
            continue
        if b.get(key) != a.get(key):
            problems.append(f"summary field changed: {key}: {b.get(key)!r} -> {a.get(key)!r}")
    return problems


def segmentation_ids(mjcf: Path, width: int, height: int, center, distance,
                     azimuth: float, elevation: float,
                     collision_groups, visual_groups) -> np.ndarray:
    model = mujoco.MjModel.from_xml_path(str(mjcf))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    option = mujoco.MjvOption()
    option.geomgroup[:] = 0
    for group in set(collision_groups) | set(visual_groups):
        option.geomgroup[group] = 1
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = center
    camera.distance = distance
    camera.azimuth = azimuth
    camera.elevation = elevation
    renderer = mujoco.Renderer(model, height=height, width=width)
    try:
        renderer.enable_segmentation_rendering()
        renderer.update_scene(data, camera=camera, scene_option=option)
        return np.asarray(renderer.render())[..., 0].copy()
    finally:
        renderer.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", required=True)
    ap.add_argument("--after", required=True)
    ap.add_argument("--mjcf", required=True)
    args = ap.parse_args()
    before_dir, after_dir = Path(args.before), Path(args.after)
    before, after = load_summary(before_dir), load_summary(after_dir)
    problems = compare_summaries(before, after)
    requested = after.get("background_rgb")
    bg = (np.array([round(255 * v) for v in requested], dtype=np.uint8)
          if requested else None)
    width, height = after["resolution"]
    center = np.array(after["camera_center"], dtype=float)
    distance = float(after["camera_distance"])
    cg, vg = after["collision_groups"], after["visual_groups"]
    stats = {"object_pixels": 0, "background_pixels": 0, "object_max_abs_diff": 0,
             "background_max_dev_from_requested": 0}
    for view, (azimuth, elevation) in VIEWS.items():
        for mode in MODES:
            # The mask must describe the geometry this MODE actually draws:
            # collision mode hides group 1, visual mode hides group 0.
            if mode == "collision":
                mask_groups = (list(cg), list(cg))
            elif mode == "visual":
                mask_groups = (list(vg), list(vg))
            else:
                mask_groups = (list(cg), list(vg))
            ids = segmentation_ids(Path(args.mjcf), width, height, center, distance,
                                   azimuth, elevation, mask_groups[0], mask_groups[1])
            is_object = ids >= 0
            stats["object_pixels"] += int(is_object.sum())
            stats["background_pixels"] += int((~is_object).sum())
            name = f"candidate.{view}.{mode}.png"
            a = np.asarray(Image.open(after_dir / name).convert("RGB"), dtype=np.int16)
            b = np.asarray(Image.open(before_dir / name).convert("RGB"), dtype=np.int16)
            if is_object.any():
                stats["object_max_abs_diff"] = max(
                    stats["object_max_abs_diff"],
                    int(np.abs(a[is_object] - b[is_object]).max()))
            if bg is not None and (~is_object).any():
                deviation = np.abs(a[~is_object].astype(int) - bg.astype(int)).max()
                stats["background_max_dev_from_requested"] = max(
                    stats["background_max_dev_from_requested"], int(deviation))
    if stats["object_max_abs_diff"] != 0:
        problems.append(f"object pixels moved: max abs diff {stats['object_max_abs_diff']}")
    if bg is not None and stats["background_max_dev_from_requested"] != 0:
        problems.append("background pixels are not the requested colour: max deviation "
                        f"{stats['background_max_dev_from_requested']}")
    print(json.dumps({"problems": problems, "stats": stats,
                      "background_rgb": requested,
                      "before_background_field": before.get("background_rgb", None)},
                     indent=2, ensure_ascii=False))
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
