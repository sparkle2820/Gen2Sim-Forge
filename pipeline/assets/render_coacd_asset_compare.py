#!/usr/bin/env python3
"""Render reproducible visual/collision overlays for a CoACD MJCF candidate."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw


VIEWS = {
    "top": (90.0, -89.0),
    "oblique": (45.0, -25.0),
    "side": (90.0, 0.0),
}
MODES = ("collision", "visual", "overlay")
# Green-screen bright green distinguishes collision geometry from most household
# objects; use --collision-rgba when the object itself is green.
DEFAULT_COLLISION_RGBA = (0.0, 1.0, 0.25, 1.0)
# A light neutral background so the object silhouette is readable in
# review pages; replaced only in the written image, never in metrics.
DEFAULT_BACKGROUND_RGB = (0.95, 0.95, 0.95)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_groups(values: list[int], label: str) -> tuple[int, ...]:
    groups = tuple(sorted(set(values)))
    if not groups or any(group < 0 or group > 5 for group in groups):
        raise ValueError(f"{label} groups must be nonempty values in [0, 5]")
    return groups


def group_mask(groups: tuple[int, ...]) -> np.ndarray:
    mask = np.zeros(6, dtype=np.uint8)
    mask[list(groups)] = 1
    return mask


def render_one(
    model: mujoco.MjModel,
    *,
    width: int,
    height: int,
    center: np.ndarray,
    distance: float,
    azimuth: float,
    elevation: float,
    mode: str,
    collision_groups: tuple[int, ...],
    visual_groups: tuple[int, ...],
    collision_rgba: tuple[float, float, float, float],
    background_rgb: tuple[float, float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    collision_ids = np.flatnonzero(np.isin(model.geom_group, collision_groups))
    visual_ids = np.flatnonzero(np.isin(model.geom_group, visual_groups))
    if mode in ("collision", "overlay"):
        model.geom_rgba[collision_ids] = collision_rgba
    if mode == "overlay":
        model.geom_rgba[collision_ids, 3] = 0.72
        model.geom_rgba[visual_ids, 3] = 0.32

    option = mujoco.MjvOption()
    option.geomgroup[:] = 0
    if mode in ("collision", "overlay"):
        option.geomgroup[:] |= group_mask(collision_groups)
    if mode in ("visual", "overlay"):
        option.geomgroup[:] |= group_mask(visual_groups)

    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = center
    camera.distance = distance
    camera.azimuth = azimuth
    camera.elevation = elevation

    renderer = mujoco.Renderer(model, height=height, width=width)
    try:
        renderer.update_scene(data, camera=camera, scene_option=option)
        frame = np.asarray(renderer.render()).copy()
        if background_rgb is None:
            return frame, frame
        # One extra segmentation pass makes "this pixel hit no geometry" a
        # measurement instead of a colour guess.  The recolouring is applied to
        # the IMAGE only; the frame handed back for metrics keeps its pixels.
        renderer.enable_segmentation_rendering()
        renderer.update_scene(data, camera=camera, scene_option=option)
        segmentation = np.asarray(renderer.render())
    finally:
        renderer.close()
    background = segmentation[..., 0] < 0
    shown = frame.copy()
    shown[background] = (
        np.asarray(background_rgb, dtype=float) * 255.0).round().astype(np.uint8)
    return shown, frame


def labelled(image: Image.Image, label: str) -> Image.Image:
    output = Image.new("RGB", (image.width, image.height + 28), "white")
    output.paste(image, (0, 28))
    ImageDraw.Draw(output).text((8, 7), label, fill="black")
    return output


def make_grid(
    images: dict[tuple[str, str, str], Path],
    output: Path,
    *,
    variants: tuple[str, ...],
    modes: tuple[str, ...],
) -> None:
    cells = []
    for view in VIEWS:
        row = []
        for variant in variants:
            for mode in modes:
                path = images[(variant, view, mode)]
                row.append(labelled(Image.open(path).convert("RGB"), f"{view} | {variant} | {mode}"))
        cells.append(row)
    cell_width = max(cell.width for row in cells for cell in row)
    cell_height = max(cell.height for row in cells for cell in row)
    grid = Image.new(
        "RGB",
        (cell_width * len(cells[0]), cell_height * len(cells)),
        "white",
    )
    for row_index, row in enumerate(cells):
        for column_index, cell in enumerate(row):
            grid.paste(cell, (column_index * cell_width, row_index * cell_height))
    grid.save(output)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-mjcf", type=Path, required=True)
    parser.add_argument("--candidate-mjcf", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--width", type=int, default=384)
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--collision-groups", nargs="+", type=int, default=(0,))
    parser.add_argument("--visual-groups", nargs="+", type=int, default=(1,))
    parser.add_argument("--collision-rgba", nargs=4, type=float,
                        default=DEFAULT_COLLISION_RGBA)
    parser.add_argument("--background-rgb", nargs=3, type=float,
                        default=DEFAULT_BACKGROUND_RGB,
                        help="colour for pixels that hit no geometry, each 0-1")
    parser.add_argument("--max-visual-mean-abs-diff", type=float, default=0.5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    original_path = args.original_mjcf.expanduser().resolve()
    candidate_path = args.candidate_mjcf.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if not original_path.is_file() or not candidate_path.is_file():
        raise FileNotFoundError(f"missing MJCF: {original_path} or {candidate_path}")
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite output directory: {output_dir}")
    if args.width < 64 or args.height < 64:
        raise ValueError("render dimensions must be at least 64 pixels")
    if args.max_visual_mean_abs_diff < 0:
        raise ValueError("--max-visual-mean-abs-diff must be nonnegative")
    collision_rgba = tuple(float(v) for v in args.collision_rgba)
    if len(collision_rgba) != 4 or any(v < 0.0 or v > 1.0 for v in collision_rgba):
        raise ValueError("--collision-rgba must contain four values in [0, 1]")
    background_rgb = tuple(float(v) for v in args.background_rgb)
    if len(background_rgb) != 3 or any(v < 0.0 or v > 1.0 for v in background_rgb):
        raise ValueError("--background-rgb must contain three values in [0, 1]")
    collision_groups = validate_groups(list(args.collision_groups), "collision")
    visual_groups = validate_groups(list(args.visual_groups), "visual")
    overlap = set(collision_groups) & set(visual_groups)
    if overlap:
        raise ValueError(f"collision and visual groups overlap: {sorted(overlap)}")

    original_model = mujoco.MjModel.from_xml_path(str(original_path))
    candidate_model = mujoco.MjModel.from_xml_path(str(candidate_path))
    center = 0.5 * (
        np.asarray(original_model.stat.center, dtype=np.float64)
        + np.asarray(candidate_model.stat.center, dtype=np.float64)
    )
    extent = max(float(original_model.stat.extent), float(candidate_model.stat.extent))
    distance = max(2.4 * extent, 0.12)
    output_dir.mkdir(parents=True)

    images: dict[tuple[str, str, str], Path] = {}
    rendered: dict[tuple[str, str, str], np.ndarray] = {}
    for variant, path in (("original", original_path), ("candidate", candidate_path)):
        for view, (azimuth, elevation) in VIEWS.items():
            for mode in MODES:
                # Reload because overlay alpha changes are intentionally local to a frame.
                model = mujoco.MjModel.from_xml_path(str(path))
                shown, raw = render_one(
                    model,
                    width=args.width,
                    height=args.height,
                    center=center,
                    distance=distance,
                    azimuth=azimuth,
                    elevation=elevation,
                    mode=mode,
                    collision_groups=collision_groups,
                    visual_groups=visual_groups,
                    collision_rgba=collision_rgba,
                    background_rgb=background_rgb,
                )
                image_path = output_dir / f"{variant}.{view}.{mode}.png"
                Image.fromarray(shown).save(image_path)
                images[(variant, view, mode)] = image_path
                # Every numeric judgement below is made on the raw pixels.
                rendered[(variant, view, mode)] = raw

    visual_diffs = {}
    for view in VIEWS:
        first = rendered[("original", view, "visual")].astype(np.int16)
        second = rendered[("candidate", view, "visual")].astype(np.int16)
        difference = np.abs(first - second)
        heatmap = np.max(difference, axis=2).astype(np.uint8)
        heatmap_path = output_dir / f"visual_diff.{view}.png"
        Image.fromarray(heatmap, mode="L").save(heatmap_path)
        visual_diffs[view] = {
            "mean_abs": float(np.mean(difference)),
            "max_abs": int(np.max(difference)),
            "nonzero_pixels": int(np.count_nonzero(np.max(difference, axis=2))),
            "heatmap": str(heatmap_path),
        }

    candidate_grid = output_dir / "candidate_collision_visual_overlay_grid.png"
    comparison_grid = output_dir / "original_candidate_collision_overlay_grid.png"
    make_grid(
        images,
        candidate_grid,
        variants=("candidate",),
        modes=("collision", "visual", "overlay"),
    )
    make_grid(
        images,
        comparison_grid,
        variants=("original", "candidate"),
        modes=("collision", "overlay"),
    )

    maximum_mean = max(item["mean_abs"] for item in visual_diffs.values())
    payload = {
        "format_version": 1,
        "mujoco_version": mujoco.__version__,
        "gl_backend": os.environ.get("MUJOCO_GL"),
        "original_mjcf": str(original_path),
        "original_mjcf_sha256": sha256_file(original_path),
        "candidate_mjcf": str(candidate_path),
        "candidate_mjcf_sha256": sha256_file(candidate_path),
        "resolution": [args.width, args.height],
        "camera_center": center.tolist(),
        "camera_distance": distance,
        "views": VIEWS,
        "collision_groups": list(collision_groups),
        "visual_groups": list(visual_groups),
        "collision_rgba": list(collision_rgba),
        "background_rgb": list(background_rgb),
        "visual_pixel_diffs": visual_diffs,
        "visual_identity_pass": maximum_mean <= args.max_visual_mean_abs_diff,
        "max_visual_mean_abs_diff": args.max_visual_mean_abs_diff,
        "candidate_grid": str(candidate_grid),
        "comparison_grid": str(comparison_grid),
    }
    summary_path = output_dir / "render_summary.json"
    summary_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True))
    if not payload["visual_identity_pass"]:
        raise AssertionError(
            f"visual-only rendering changed: mean abs diff {maximum_mean:.4f} > "
            f"{args.max_visual_mean_abs_diff:.4f}"
        )


if __name__ == "__main__":
    main()
