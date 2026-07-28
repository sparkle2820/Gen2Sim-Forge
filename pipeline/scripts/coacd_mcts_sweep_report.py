#!/usr/bin/env python3
"""Combine base and expanded CoACD MCTS sweeps into measured static Pareto reports."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np


def atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inventory_signature(path: Path) -> dict[str, str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        item["asset"]: item["canonical_sha256"]
        for item in payload.get("assets", [])
    }


def geometry_fingerprint(index_path: Path) -> str:
    index = json.loads(index_path.read_text(encoding="utf-8"))
    assets = index.get("assets", [])
    if len(assets) != 1:
        raise ValueError(f"expected one asset in {index_path}")
    part_hashes = [item["sha256"] for item in assets[0].get("parts", [])]
    if not part_hashes:
        raise ValueError(f"no part hashes in {index_path}")
    digest = hashlib.sha256()
    for value in part_hashes:
        digest.update(value.encode("ascii"))
        digest.update(b"\0")
    return digest.hexdigest()


def dominates(first: dict, second: dict) -> bool:
    fields = (
        "part_count",
        "output_faces",
        "sampled_symmetric_hausdorff_normalized",
    )
    return all(first[field] <= second[field] for field in fields) and any(
        first[field] < second[field] for field in fields
    )


def pareto_front(points: list[dict]) -> list[dict]:
    return [
        point
        for point in points
        if not any(other is not point and dominates(other, point) for other in points)
    ]


def base_configuration(root: Path) -> dict:
    report_path = root / "reports" / "hull_cap_curve_points.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    records = [
        item
        for item in report.get("records", [])
        if item.get("source_kind") == "hull_cap_sweep"
    ]
    if not records:
        raise RuntimeError(f"base sweep report has no controlled records: {report_path}")
    keys = (
        "configured_mcts_nodes",
        "configured_mcts_iterations",
        "configured_mcts_max_depth",
        "real_metric",
        "configured_threshold_unit",
    )
    values = {key: records[0].get(key) for key in keys}
    for record in records[1:]:
        if any(record.get(key) != value for key, value in values.items()):
            raise RuntimeError(f"base sweep mixes configurations: {report_path}")
    nodes = int(values["configured_mcts_nodes"])
    iterations = int(values["configured_mcts_iterations"])
    depth = int(values["configured_mcts_max_depth"])
    return {
        "slug": f"n{nodes:04d}_i{iterations:04d}_d{depth}",
        "mcts_nodes": nodes,
        "mcts_iterations": iterations,
        "mcts_max_depth": depth,
        "allow_experimental_mcts_nodes": nodes > 40,
        "real_metric": bool(values["real_metric"]),
        "configured_threshold_unit": values["configured_threshold_unit"],
        "source_kind": "base_hull_cap_sweep",
    }


def config_sources(args: argparse.Namespace) -> list[tuple[Path, dict]]:
    result = [
        (
            args.base_sweep_root,
            base_configuration(args.base_sweep_root),
        )
    ]
    for path in sorted(args.expanded_root.glob("n*_i*_d*")):
        config_path = path / "configuration.json"
        report_path = path / "reports" / "hull_cap_curve_points.json"
        if config_path.is_file() and report_path.is_file():
            config = json.loads(config_path.read_text(encoding="utf-8"))
            config["source_kind"] = "expanded_mcts_hull_cap_sweep"
            result.append((path, config))
    return result


def load_points(args: argparse.Namespace) -> tuple[list[dict], dict[str, str], list[dict]]:
    sources = config_sources(args)
    if not sources:
        raise RuntimeError("no sweep reports found")
    expected = None
    quality = None
    records: list[dict] = []
    configurations: list[dict] = []
    for root, config in sources:
        signature = inventory_signature(root / "cap_010" / "inventory.json")
        if expected is None:
            expected = signature
        elif signature != expected:
            raise RuntimeError(f"inventory differs for {root}")
        report_path = root / "reports" / "hull_cap_curve_points.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if quality is None:
            quality = report["quality_metric"]
        elif report["quality_metric"] != quality:
            raise RuntimeError(f"quality metric differs for {root}")
        configurations.append({**config, "root": str(root)})
        for record in report.get("records", []):
            if record.get("source_kind") != "hull_cap_sweep":
                continue
            asset = record["asset"]
            cap = int(record["configured_max_convex_hull"])
            artifact = root / f"cap_{cap:03d}" / "coacd" / asset / "t0.005"
            index_path = artifact / "index.json"
            if not index_path.is_file():
                raise FileNotFoundError(f"missing relocated artifact: {index_path}")
            if sha256_file(index_path) != record["index_sha256"]:
                raise RuntimeError(f"index hash mismatch: {index_path}")
            records.append(
                {
                    **record,
                    "source_kind": config["source_kind"],
                    "mcts_config": config["slug"],
                    "configured_mcts_nodes": int(config["mcts_nodes"]),
                    "configured_mcts_iterations": int(config["mcts_iterations"]),
                    "configured_mcts_max_depth": int(config["mcts_max_depth"]),
                    "allow_experimental_mcts_nodes": bool(
                        config["allow_experimental_mcts_nodes"]
                    ),
                    "artifact": str(artifact),
                    "geometry_fingerprint": geometry_fingerprint(index_path),
                }
            )
    assert expected is not None and quality is not None
    return records, quality, configurations


def deduplicate(points: list[dict]) -> tuple[list[dict], list[dict]]:
    groups: dict[tuple[str, str], list[dict]] = {}
    for point in points:
        groups.setdefault(
            (point["asset"], point["geometry_fingerprint"]), []
        ).append(point)
    unique = []
    duplicates = []
    for group in groups.values():
        group.sort(
            key=lambda item: (
                float(item["elapsed_seconds"]),
                int(item["configured_mcts_nodes"]),
                int(item["configured_mcts_iterations"]),
                int(item["configured_max_convex_hull"]),
            )
        )
        unique.append(group[0])
        for item in group[1:]:
            duplicates.append(
                {
                    "asset": item["asset"],
                    "geometry_fingerprint": item["geometry_fingerprint"],
                    "kept_mcts_config": group[0]["mcts_config"],
                    "duplicate_mcts_config": item["mcts_config"],
                    "kept_cap": group[0]["configured_max_convex_hull"],
                    "duplicate_cap": item["configured_max_convex_hull"],
                }
            )
    return unique, duplicates


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = [
        "asset",
        "mcts_config",
        "configured_mcts_nodes",
        "configured_mcts_iterations",
        "configured_mcts_max_depth",
        "configured_max_convex_hull",
        "part_count",
        "output_faces",
        "sampled_symmetric_hausdorff_mm",
        "sampled_symmetric_hausdorff_normalized",
        "elapsed_seconds",
        "input_sha256",
        "index_sha256",
        "geometry_fingerprint",
        "artifact",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def plot_grid(
    output_dir: Path,
    assets: list[str],
    records: list[dict],
    frontier: list[dict],
    configurations: list[dict],
    *,
    x_field: str,
    y_field: str,
    xlabel: str,
    ylabel: str,
    filename: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    labels = [item["slug"] for item in configurations]
    palette = plt.get_cmap("tab20").colors
    colors = {label: palette[index % len(palette)] for index, label in enumerate(labels)}
    columns = 6
    rows = math.ceil(len(assets) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(24, 3.6 * rows))
    single_row = rows == 1
    fig.subplots_adjust(
        left=0.055,
        right=0.99,
        top=0.76 if single_row else 0.92,
        bottom=0.30 if single_row else 0.09,
        hspace=0.42,
        wspace=0.28,
    )
    for axis, asset in zip(np.asarray(axes).flat, assets):
        points = [item for item in records if item["asset"] == asset]
        selected = [item for item in frontier if item["asset"] == asset]
        for label in labels:
            subset = [item for item in points if item["mcts_config"] == label]
            if subset:
                axis.scatter(
                    [item[x_field] for item in subset],
                    [item[y_field] for item in subset],
                    s=18,
                    alpha=0.72,
                    color=colors[label],
                    linewidths=0,
                )
        if selected:
            ordered = sorted(selected, key=lambda item: (item[x_field], item[y_field]))
            axis.plot(
                [item[x_field] for item in ordered],
                [item[y_field] for item in ordered],
                color="#c23b22",
                linewidth=1.8,
                marker="o",
                markersize=3.2,
                zorder=4,
            )
        axis.set_title(asset, fontsize=8.5)
        axis.grid(True, alpha=0.2)
        axis.tick_params(labelsize=7)
        if x_field in {"part_count", "configured_mcts_nodes"}:
            axis.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
    for axis in np.asarray(axes).flat[len(assets) :]:
        axis.set_visible(False)
    fig.supxlabel(xlabel, y=0.18 if single_row else 0.045)
    fig.supylabel(ylabel)
    fig.suptitle(
        "LIBERO CoACD expanded MCTS sweep\nraw measurements and static non-dominated frontier; no fitting or interpolation",
        fontsize=14,
    )
    handles = [
        Line2D([], [], marker="o", linestyle="", color=colors[label], label=label)
        for label in labels
    ]
    handles.append(
        Line2D([], [], color="#c23b22", marker="o", linewidth=1.8, label="static Pareto")
    )
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.03 if single_row else 0.005),
        ncol=min(7, len(handles)),
        frameon=False,
        fontsize=8,
    )
    fig.savefig(output_dir / filename, dpi=180)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-sweep-root", type=Path, required=True)
    parser.add_argument("--expanded-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    for name in ("base_sweep_root", "expanded_root", "output_dir"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    return args


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records, quality, configurations = load_points(args)
    unique, duplicates = deduplicate(records)
    assets = sorted({item["asset"] for item in records})
    frontier = []
    summary = []
    for asset in assets:
        points = [item for item in unique if item["asset"] == asset]
        selected = pareto_front(points)
        selected.sort(
            key=lambda item: (
                item["part_count"],
                item["sampled_symmetric_hausdorff_normalized"],
                item["output_faces"],
            )
        )
        frontier.extend(selected)
        summary.append(
            {
                "asset": asset,
                "raw_points": sum(item["asset"] == asset for item in records),
                "unique_geometries": len(points),
                "static_pareto_points": len(selected),
                "mcts_configurations": sorted(
                    {item["mcts_config"] for item in records if item["asset"] == asset}
                ),
            }
        )
    write_csv(args.output_dir / "all_static_points.csv", records)
    write_csv(args.output_dir / "static_pareto.csv", frontier)
    atomic_json(
        args.output_dir / "expanded_static_report.json",
        {
            "format_version": 1,
            "quality_metric": quality,
            "curve_semantics": "raw measured points; no fitted, smoothed, or interpolated values",
            "static_pareto_objectives": [
                "minimize actual output convex hull count",
                "minimize output triangle faces",
                "minimize sampled symmetric Hausdorff normalized by source bbox diagonal",
            ],
            "configurations": configurations,
            "raw_point_count": len(records),
            "unique_geometry_count": len(unique),
            "duplicate_geometry_count": len(duplicates),
            "asset_count": len(assets),
            "asset_summary": summary,
            "duplicate_geometries": duplicates,
            "records": records,
            "static_pareto": frontier,
        },
    )
    plot_grid(
        args.output_dir,
        assets,
        records,
        frontier,
        configurations,
        x_field="part_count",
        y_field="sampled_symmetric_hausdorff_mm",
        xlabel="Actual output convex hull count",
        ylabel="Sampled symmetric Hausdorff (mm)",
        filename="all_assets_hulls_vs_hausdorff_mm.png",
    )
    plot_grid(
        args.output_dir,
        assets,
        records,
        frontier,
        configurations,
        x_field="part_count",
        y_field="sampled_symmetric_hausdorff_normalized",
        xlabel="Actual output convex hull count",
        ylabel="Hausdorff / source bbox diagonal",
        filename="all_assets_hulls_vs_hausdorff_normalized.png",
    )
    plot_grid(
        args.output_dir,
        assets,
        records,
        frontier,
        configurations,
        x_field="configured_mcts_nodes",
        y_field="sampled_symmetric_hausdorff_normalized",
        xlabel="Configured MCTS nodes",
        ylabel="Hausdorff / source bbox diagonal",
        filename="all_assets_mcts_nodes_vs_hausdorff_normalized.png",
    )
    print(
        f"combined {len(records)} points, {len(unique)} unique geometries, "
        f"{len(frontier)} static Pareto candidates across {len(assets)} assets"
    )


if __name__ == "__main__":
    main()
