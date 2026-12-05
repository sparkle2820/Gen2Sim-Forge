#!/usr/bin/env python3
"""Build measured CoACD quality-complexity curves from a hull-cap sweep."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from coacd_all_assets_curve import (
    atomic_json,
    configured_threshold_value,
    threshold_slug,
    utc_now,
)
from coacd_surface_metrics import ALGORITHM, measure_surface_hausdorff


CAP_UNREACHABLE_WARNING = (
    "No more convex hulls to merge, cannot reach the given convex hull limits"
)


def best_by_actual_count(points: list[dict], field: str) -> list[dict]:
    """Return the lowest measured error at every actual hull count."""
    best: dict[int, dict] = {}
    for point in points:
        count = int(point["part_count"])
        current = best.get(count)
        if current is None or float(point[field]) < float(current[field]):
            best[count] = point
    return [best[count] for count in sorted(best)]


def pareto_front(points: list[dict], field: str) -> list[dict]:
    """Return measured points not dominated in hull count and error."""
    frontier: list[dict] = []
    best_error = math.inf
    for point in best_by_actual_count(points, field):
        error = float(point[field])
        if error < best_error:
            frontier.append(point)
            best_error = error
    return frontier


def load_inventory(root: Path) -> dict:
    path = root / "inventory.json"
    if not path.is_file():
        raise FileNotFoundError(f"missing inventory: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def inventory_signature(inventory: dict) -> dict[str, str]:
    return {
        item["asset"]: item["canonical_sha256"]
        for item in inventory.get("assets", [])
    }


def valid_cached_metric(
    payload: dict,
    record: dict,
    *,
    surface_samples: int,
    vertex_samples: int,
    seed: int,
) -> bool:
    return (
        payload.get("algorithm") == ALGORITHM
        and payload.get("artifact_index_sha256") == record.get("index_sha256")
        and payload.get("surface_samples_per_direction") == surface_samples
        and payload.get("vertex_sample_cap_per_direction") == vertex_samples
        and payload.get("seed") == seed
    )


def cap_unreachable_warning(path: Path) -> bool:
    return path.is_file() and CAP_UNREACHABLE_WARNING in path.read_text(
        encoding="utf-8", errors="replace"
    )


def relocated_record_paths(root: Path, record: dict, slug: str) -> tuple[Path, Path]:
    """Resolve artifacts from their cap root, not machine-specific record paths."""
    asset = record["asset"]
    return (
        root / "coacd" / asset / slug,
        root / "logs" / asset / f"{slug}.log",
    )


def enrich_sweep_records(args: argparse.Namespace, inventory: dict) -> list[dict]:
    expected = inventory_signature(inventory)
    enriched: list[dict] = []
    for cap in args.caps:
        root = args.sweep_root / f"cap_{cap:03d}"
        cap_inventory = load_inventory(root)
        if inventory_signature(cap_inventory) != expected:
            raise RuntimeError(f"canonical inventory differs for hull cap {cap}")
        progress_path = root / "progress.json"
        progress = (
            json.loads(progress_path.read_text(encoding="utf-8"))
            if progress_path.is_file()
            else {}
        )
        if not args.allow_incomplete and (
            progress.get("pending") != 0 or progress.get("failures") != 0
        ):
            raise RuntimeError(f"hull cap {cap} is incomplete: {progress}")

        records = sorted((root / "records").glob("*/*.json"))
        for path in records:
            record = json.loads(path.read_text(encoding="utf-8"))
            if record.get("status") != "success":
                continue
            asset = record["asset"]
            if asset not in expected:
                raise RuntimeError(f"unknown asset in {path}: {asset}")
            if record.get("input_sha256") != expected[asset]:
                raise RuntimeError(f"canonical input hash differs in {path}")
            actual_count = int(record["part_count"])

            threshold = configured_threshold_value(record)
            slug = threshold_slug(threshold)
            output_root, log_path = relocated_record_paths(root, record, slug)
            if not (output_root / "index.json").is_file():
                raise FileNotFoundError(
                    f"missing relocated CoACD artifact for {asset}: {output_root}"
                )
            cache_path = root / "hausdorff" / asset / f"{slug}.json"
            metric = None
            if cache_path.is_file():
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                if valid_cached_metric(
                    cached,
                    record,
                    surface_samples=args.hausdorff_samples,
                    vertex_samples=args.hausdorff_vertex_samples,
                    seed=args.hausdorff_seed,
                ):
                    metric = cached
            if metric is None:
                print(
                    f"Hausdorff cap={cap} asset={asset} threshold={threshold:g}",
                    flush=True,
                )
                metric = measure_surface_hausdorff(
                    root / "inputs" / f"{asset}.obj",
                    output_root,
                    scale=(1.0, 1.0, 1.0),
                    surface_samples=args.hausdorff_samples,
                    vertex_samples=args.hausdorff_vertex_samples,
                    seed=args.hausdorff_seed,
                )
                atomic_json(cache_path, metric)
            enriched.append(
                {
                    **record,
                    "output_root": str(output_root),
                    "log": str(log_path),
                    "configured_threshold_value": threshold,
                    "configured_max_convex_hull": cap,
                    "configured_cap_exceeded": actual_count > cap,
                    "configured_cap_unreachable_warning": cap_unreachable_warning(log_path),
                    "source_kind": "hull_cap_sweep",
                    "sampled_symmetric_hausdorff": metric[
                        "sampled_symmetric_hausdorff"
                    ],
                    "sampled_symmetric_hausdorff_normalized": metric[
                        "sampled_symmetric_hausdorff_normalized"
                    ],
                    "sampled_symmetric_hausdorff_mm": metric[
                        "sampled_symmetric_hausdorff_mm"
                    ],
                    "hausdorff_artifact": str(cache_path),
                }
            )
    return enriched


def load_background(args: argparse.Namespace, expected: dict[str, str]) -> list[dict]:
    if args.background_report is None:
        return []
    payload = json.loads(args.background_report.read_text(encoding="utf-8"))
    quality = payload.get("quality_metric", {})
    required = {
        "algorithm": ALGORITHM,
        "surface_samples_per_direction": args.hausdorff_samples,
        "vertex_sample_cap_per_direction": args.hausdorff_vertex_samples,
        "seed": args.hausdorff_seed,
    }
    if any(quality.get(key) != value for key, value in required.items()):
        raise RuntimeError(
            f"background Hausdorff methodology differs: {quality} != {required}"
        )
    result = []
    for record in payload.get("records", []):
        asset = record.get("asset")
        if asset not in expected:
            continue
        if record.get("input_sha256") != expected[asset]:
            raise RuntimeError(f"background canonical input hash differs for {asset}")
        result.append(
            {
                **record,
                "configured_max_convex_hull": args.background_max_convex_hull,
                "source_kind": "threshold_sweep_background",
            }
        )
    return result


def write_table(path: Path, records: list[dict]) -> None:
    fields = [
        "asset",
        "category",
        "source_kind",
        "configured_max_convex_hull",
        "configured_cap_exceeded",
        "configured_cap_unreachable_warning",
        "configured_threshold_value",
        "configured_threshold_unit",
        "configured_real_threshold_m",
        "configured_normalized_threshold",
        "real_metric",
        "part_count",
        "output_faces",
        "sampled_symmetric_hausdorff_mm",
        "sampled_symmetric_hausdorff_normalized",
        "input_sha256",
        "index_sha256",
        "hausdorff_artifact",
    ]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


def write_asset_summary(output_dir: Path, summary: list[dict]) -> None:
    fields = [
        "asset",
        "sweep_status",
        "sweep_points",
        "configured_caps",
        "actual_hull_counts",
        "configured_cap_exceeded_points",
        "configured_cap_unreachable_warning_points",
        "cap_insensitive",
        "minimum_sweep_hausdorff_mm",
        "combined_unique_hull_counts",
        "pareto_points",
    ]
    rows = []
    for item in summary:
        rows.append(
            {
                **item,
                "configured_caps": ",".join(
                    str(value) for value in item["configured_caps"]
                ),
                "actual_hull_counts": ",".join(
                    str(value) for value in item["actual_hull_counts"]
                ),
                "minimum_sweep_hausdorff_mm_display": (
                    ""
                    if item["minimum_sweep_hausdorff_mm"] is None
                    else f"{item['minimum_sweep_hausdorff_mm']:.6g}"
                ),
            }
        )
    with (output_dir / "asset_status.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "| Asset | Status | Caps | Actual hull counts | Cap unreachable | Min Hausdorff (mm) | Pareto points |",
        "|---|---|---|---|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {asset} | {sweep_status} | {configured_caps} | "
            "{actual_hull_counts} | {configured_cap_unreachable_warning_points} | "
            "{minimum_sweep_hausdorff_mm_display} | {pareto_points} |".format(
                **row
            )
        )
    (output_dir / "asset_status.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def plot_curves(
    output_dir: Path,
    asset_names: list[str],
    records: list[dict],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    by_asset: dict[str, list[dict]] = {}
    for record in records:
        by_asset.setdefault(record["asset"], []).append(record)
    columns = 6
    rows = math.ceil(len(asset_names) / columns)
    for field, ylabel, filename in (
        (
            "sampled_symmetric_hausdorff_mm",
            "Sampled symmetric Hausdorff (mm)",
            "all_assets_hull_count_vs_hausdorff_mm.png",
        ),
        (
            "sampled_symmetric_hausdorff_normalized",
            "Hausdorff / source bbox diagonal",
            "all_assets_hull_count_vs_hausdorff_normalized.png",
        ),
    ):
        fig, axes = plt.subplots(
            rows,
            columns,
            figsize=(24, 3.6 * rows),
        )
        fig.subplots_adjust(
            left=0.055,
            right=0.99,
            top=0.86 if rows == 1 else 0.94,
            bottom=0.18 if rows == 1 else 0.08,
            hspace=0.42,
            wspace=0.28,
        )
        for axis, asset in zip(np.asarray(axes).flat, asset_names):
            points = by_asset.get(asset, [])
            background = [
                point
                for point in points
                if point["source_kind"] == "threshold_sweep_background"
            ]
            sweep = [
                point for point in points if point["source_kind"] == "hull_cap_sweep"
            ]
            if background:
                axis.scatter(
                    [point["part_count"] for point in background],
                    [point[field] for point in background],
                    s=13,
                    color="#aeb4b8",
                    alpha=0.55,
                    linewidths=0,
                    zorder=1,
                )
            if sweep:
                axis.scatter(
                    [point["part_count"] for point in sweep],
                    [point[field] for point in sweep],
                    s=28,
                    color="#167d8d",
                    edgecolors="white",
                    linewidths=0.4,
                    zorder=3,
                )
            if points:
                exact_best = best_by_actual_count(points, field)
                axis.plot(
                    [point["part_count"] for point in exact_best],
                    [point[field] for point in exact_best],
                    color="#386fa4",
                    linewidth=1.1,
                    marker=".",
                    markersize=3,
                    alpha=0.9,
                    zorder=2,
                )
                frontier = pareto_front(points, field)
                axis.plot(
                    [point["part_count"] for point in frontier],
                    [point[field] for point in frontier],
                    color="#c23b22",
                    linewidth=2.1,
                    marker="o",
                    markersize=3.8,
                    zorder=4,
                )
            else:
                axis.text(
                    0.5,
                    0.5,
                    "pending / failed",
                    ha="center",
                    va="center",
                    transform=axis.transAxes,
                )
            unique_sweep_counts = len({int(point["part_count"]) for point in sweep})
            suffix = ""
            if sweep and unique_sweep_counts < 2:
                suffix = " [cap-insensitive]"
                axis.text(
                    0.03,
                    0.06,
                    "one actual hull count",
                    fontsize=6.5,
                    color="#555555",
                    transform=axis.transAxes,
                )
            axis.set_title(asset + suffix, fontsize=8.5)
            axis.grid(True, alpha=0.2)
            axis.tick_params(labelsize=7)
            axis.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
        for axis in np.asarray(axes).flat[len(asset_names) :]:
            axis.set_visible(False)
        fig.supxlabel(
            "Actual output convex hull count", y=0.075 if rows == 1 else 0.04
        )
        fig.supylabel(ylabel)
        fig.suptitle(
            "LIBERO CoACD measured quality-complexity curves\n"
            "lines connect measured counts only; no fitted or interpolated values",
            fontsize=14,
        )
        fig.legend(
            handles=[
                Line2D([], [], marker="o", linestyle="", color="#aeb4b8", label="threshold-sweep raw points"),
                Line2D([], [], marker="o", linestyle="", color="#167d8d", label="controlled hull-cap points"),
                Line2D([], [], color="#386fa4", linewidth=1.1, label="best measured error at each count"),
                Line2D([], [], color="#c23b22", linewidth=2.1, marker="o", label="Pareto frontier"),
            ],
            loc="lower center",
            bbox_to_anchor=(0.5, 0.01),
            ncol=4,
            fontsize=9,
            frameon=False,
        )
        fig.savefig(output_dir / filename, dpi=180)
        plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep-root", type=Path, required=True)
    parser.add_argument("--canonical-root", type=Path)
    parser.add_argument("--caps", nargs="+", type=int, default=(10, 12, 15, 18, 20))
    parser.add_argument("--background-report", type=Path)
    parser.add_argument("--background-max-convex-hull", type=int, default=20)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--hausdorff-samples", type=int, default=5_000)
    parser.add_argument("--hausdorff-vertex-samples", type=int, default=5_000)
    parser.add_argument("--hausdorff-seed", type=int, default=0)
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()
    args.sweep_root = args.sweep_root.expanduser().resolve()
    args.canonical_root = (
        args.canonical_root.expanduser().resolve()
        if args.canonical_root is not None
        else args.sweep_root / "canonical"
    )
    if args.background_report is not None:
        args.background_report = args.background_report.expanduser().resolve()
    args.output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else args.sweep_root / "reports"
    )
    if len(set(args.caps)) != len(args.caps) or any(cap < 1 for cap in args.caps):
        parser.error("--caps must contain unique positive integers")
    if args.hausdorff_samples < 100 or args.hausdorff_vertex_samples < 1:
        parser.error("Hausdorff sample counts are invalid")
    return args


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    inventory = load_inventory(args.canonical_root)
    expected = inventory_signature(inventory)
    sweep = enrich_sweep_records(args, inventory)
    background = load_background(args, expected)
    records = background + sweep
    if not records:
        raise RuntimeError("no successful measurements found")
    asset_names = [item["asset"] for item in inventory["assets"]]

    summary = []
    for asset in asset_names:
        asset_points = [point for point in records if point["asset"] == asset]
        sweep_points = [
            point
            for point in asset_points
            if point["source_kind"] == "hull_cap_sweep"
        ]
        summary.append(
            {
                "asset": asset,
                "sweep_status": (
                    "complete" if len(sweep_points) == len(args.caps) else "incomplete"
                ),
                "sweep_points": len(sweep_points),
                "configured_caps": sorted(
                    {int(point["configured_max_convex_hull"]) for point in sweep_points}
                ),
                "actual_hull_counts": sorted(
                    {int(point["part_count"]) for point in sweep_points}
                ),
                "configured_cap_exceeded_points": sum(
                    bool(point.get("configured_cap_exceeded"))
                    for point in sweep_points
                ),
                "configured_cap_unreachable_warning_points": sum(
                    bool(point.get("configured_cap_unreachable_warning"))
                    for point in sweep_points
                ),
                "cap_insensitive": len(
                    {int(point["part_count"]) for point in sweep_points}
                )
                < 2,
                "minimum_sweep_hausdorff_mm": min(
                    (
                        float(point["sampled_symmetric_hausdorff_mm"])
                        for point in sweep_points
                    ),
                    default=None,
                ),
                "combined_unique_hull_counts": len(
                    {int(point["part_count"]) for point in asset_points}
                ),
                "pareto_points": len(
                    pareto_front(
                        asset_points, "sampled_symmetric_hausdorff_normalized"
                    )
                ),
            }
        )

    write_table(args.output_dir / "hull_cap_curve_points.csv", records)
    write_asset_summary(args.output_dir, summary)
    atomic_json(
        args.output_dir / "hull_cap_curve_points.json",
        {
            "format_version": 1,
            "created_at_utc": utc_now(),
            "quality_metric": {
                "algorithm": ALGORITHM,
                "surface_samples_per_direction": args.hausdorff_samples,
                "vertex_sample_cap_per_direction": args.hausdorff_vertex_samples,
                "seed": args.hausdorff_seed,
            },
            "curve_semantics": (
                "raw measurements plus the minimum measured error at each actual "
                "hull count and the non-dominated Pareto frontier; no regression, "
                "smoothing, or interpolation"
            ),
            "configured_cap_semantics": (
                "max_convex_hull is CoACD's intended result limit, while returned "
                "part_count is measured independently; upstream merge code can stop "
                "above the limit when no finite merge candidate remains and emits an "
                "explicit cannot-reach warning"
            ),
            "caps": args.caps,
            "background_report": (
                str(args.background_report) if args.background_report else None
            ),
            "asset_summary": summary,
            "records": records,
        },
    )
    plot_curves(args.output_dir, asset_names, records)
    print(
        f"wrote {len(records)} measured points for {len(asset_names)} assets to "
        f"{args.output_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
