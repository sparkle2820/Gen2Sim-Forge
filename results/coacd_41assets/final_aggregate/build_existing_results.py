#!/usr/bin/env python3
"""Build the final CoACD inventory from existing records only.

This script deliberately has no CoACD import and never invokes a generator,
simulator, renderer, or Hausdorff calculator.  It only parses archived JSON,
CSV, and log files and plots the measurements already stored in them.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


OUT = Path(__file__).resolve().parent
ASSETS = OUT.parent
LXC = OUT / "sources" / "lxc"
LOCAL = OUT / "sources" / "local"
COMPLETE_JSON = (
    ASSETS
    / "curve_sweep_287pts"
    / "hausdorff_20260726"
    / "hull_count_vs_hausdorff.json"
)
SIMPLE_RACK_ASSESSMENT = (
    ASSETS
    / "curve_sweep_287pts"
    / "visual_checks"
    / "simple_rack"
    / "assessment.json"
)


# Canonical experiment roots only.  Explicitly omit invalid/legacy subtrees and
# white_bowl_early_h10_h20_qualify, which was superseded by white_bowl_task37.
DYNAMIC_EXPERIMENTS = {
    "akita_black_bowl": LXC / "coacd_pareto_20260720",
    "alphabet_soup": LXC / "coacd_multi_asset_20260724" / "alphabet_soup",
    "basket": LXC / "coacd_multi_asset_20260724" / "basket",
    "desk_caddy": LXC / "coacd_multi_asset_20260724" / "desk_caddy",
    "glazed_rim_porcelain_ramekin": (
        LXC / "coacd_multi_asset_20260724" / "ramekin"
    ),
    "plate": LXC / "coacd_multi_asset_20260724" / "plate",
    "tomato_sauce": LXC / "coacd_multi_asset_20260724" / "tomato_sauce",
    "white_yellow_mug": LXC / "coacd_multi_asset_20260724" / "white_yellow_mug",
    "wine_bottle": LXC / "coacd_multi_asset_20260724" / "wine_bottle",
    "chefmate_8_frypan": (
        LXC / "coacd_expanded_assets_20260726" / "chefmate_8_frypan"
    ),
    "porcelain_mug": LXC / "coacd_expanded_assets_20260726" / "porcelain_mug",
    "white_bowl": (
        LXC / "coacd_expanded_assets_20260726" / "white_bowl_task37"
    ),
}

DISPLAY_NAMES = {
    "glazed_rim_porcelain_ramekin": "ramekin",
}

CATEGORY_LABELS = {
    "stable_scanned_objects": "scanned",
    "stable_hope_objects": "HOPE",
    "turbosquid_objects": "TurboSquid",
}

POINT_FIELDS = [
    "methodology",
    "asset",
    "category",
    "source_experiment",
    "status",
    "config_slug",
    "threshold",
    "configured_normalized_threshold",
    "real_metric",
    "hull_cap",
    "parts",
    "faces",
    "vertices",
    "hausdorff_mm",
    "hausdorff_normalized",
    "metric_surface_samples",
    "metric_vertex_cap",
    "on_quality_complexity_pareto",
    "dynamic_tested",
    "dynamic_eligible",
    "success_worlds",
    "world_trials",
    "graph_pass",
    "throughput_env_steps_s",
    "original_throughput_env_steps_s",
    "throughput_ratio",
    "source_paths",
]

SUMMARY_FIELDS = [
    "asset",
    "category",
    "complete_points",
    "complete_coverage",
    "hull_min",
    "hull_max",
    "face_min",
    "face_max",
    "minimum_hausdorff_mm",
    "minimum_hausdorff_normalized",
    "minimum_hausdorff_threshold",
    "minimum_hausdorff_hulls",
    "minimum_hausdorff_faces",
    "measured_pareto_points",
    "legacy_cap10_status",
    "legacy_cap20_status",
    "dynamic_records",
    "dynamic_eligible",
    "best_success_worlds",
    "best_world_trials",
    "best_graph_pass",
    "best_candidate_slug",
    "best_candidate_success_worlds",
    "best_candidate_world_trials",
    "best_candidate_parts",
    "best_candidate_faces",
    "best_candidate_hausdorff_mm",
    "best_throughput_env_steps_s",
    "original_throughput_env_steps_s",
    "best_throughput_ratio",
    "visual_status",
    "final_disposition",
]


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(OUT.resolve()))
    except ValueError:
        return str(path.resolve())


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def as_bool_text(value: Any) -> str:
    if value is True:
        return "true"
    if value is False:
        return "false"
    return ""


def finite_number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def max_translation_success(data: Dict[str, Any]) -> Tuple[Optional[int], Optional[int]]:
    pairs = []
    for item in data.get("translations", []):
        success = item.get("success_worlds")
        trials = item.get("world_trials")
        if isinstance(success, int) and isinstance(trials, int) and trials > 0:
            pairs.append((success / trials, success, trials))
    if not pairs:
        selected = data.get("selected_translation_success_worlds")
        if isinstance(selected, int):
            return selected, 40
        return None, None
    _, success, trials = max(pairs)
    return success, trials


def max_translation_throughput(data: Dict[str, Any]) -> Optional[float]:
    translations = data.get("translations", [])
    selected = data.get("selected_translation")
    if isinstance(selected, list):
        for item in translations:
            value = finite_number(item.get("bench_env_steps_per_second"))
            if item.get("translation") == selected and value is not None:
                return value

    successful_benchmarks = []
    for item in translations:
        value = finite_number(item.get("bench_env_steps_per_second"))
        success = item.get("success_worlds")
        trials = item.get("world_trials")
        if value is None or not isinstance(success, int) or not isinstance(trials, int):
            continue
        if trials > 0:
            successful_benchmarks.append((success / trials, value))
    if successful_benchmarks:
        best_rate = max(rate for rate, _ in successful_benchmarks)
        return max(value for rate, value in successful_benchmarks if rate == best_rate)

    values = [
        finite_number(item.get("bench_env_steps_per_second"))
        for item in translations
    ]
    values = [value for value in values if value is not None]
    return max(values) if values else None


def parse_bench_throughput(path: Path) -> Optional[float]:
    if not path.exists():
        return None
    pattern = re.compile(r"^\s*\d+\s+[0-9.]+\s+([0-9,]+)\s+")
    values = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = pattern.match(line)
        if match:
            values.append(float(match.group(1).replace(",", "")))
    return values[-1] if values else None


def source_asset_from_root(root: Path) -> str:
    for asset, candidate in DYNAMIC_EXPERIMENTS.items():
        if root == candidate:
            return asset
    raise KeyError(root)


def dynamic_files(root: Path) -> List[Path]:
    directory = root / "dynamic"
    return sorted(directory.glob("*.json")) if directory.exists() else []


def visual_status(root: Optional[Path], asset: str) -> str:
    if asset == "simple_rack" and SIMPLE_RACK_ASSESSMENT.exists():
        return "manual: low thresholds preserve shape; t>=0.10 rejected"
    if asset == "akita_black_bowl":
        overlay = (
            ASSETS
            / "results"
            / "coacd_normt07157_d5_n50_i250_pca_20260717"
            / "akita_black_bowl_h15_n40_pca_z15942_collision_visual_overlay_grid.png"
        )
        if overlay.exists():
            return "local collision/visual overlay archived"
    if root is None or not root.exists():
        return "not checked"
    reports = sorted(root.glob("**/render_summary.json"))
    reports = [path for path in reports if "invalid_" not in str(path)]
    if not reports:
        return "not checked"
    passes = 0
    for path in reports:
        try:
            if load_json(path).get("visual_identity_pass") is True:
                passes += 1
        except (OSError, ValueError):
            pass
    if passes == len(reports):
        return f"{len(reports)} render record(s); visual identity PASS only"
    return f"{len(reports)} render record(s); mixed/incomplete"


def parse_complete_points() -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    document = load_json(COMPLETE_JSON)
    metric = document["quality_metric"]
    points = []
    for record in document["records"]:
        points.append(
            {
                "methodology": "complete_41x7_cap20_5k",
                "asset": record["asset"],
                "category": record.get("category", ""),
                "source_experiment": rel(COMPLETE_JSON),
                "status": record.get("status", ""),
                "config_slug": f"t{record['nominal_threshold']:.12g}_h20_v64_s0",
                "threshold": record.get("nominal_threshold"),
                "configured_normalized_threshold": record.get(
                    "configured_normalized_threshold"
                ),
                "real_metric": as_bool_text(record.get("real_metric")),
                "hull_cap": 20,
                "parts": record.get("part_count"),
                "faces": record.get("output_faces"),
                "vertices": record.get("output_vertices"),
                "hausdorff_mm": record.get("sampled_symmetric_hausdorff_mm"),
                "hausdorff_normalized": record.get(
                    "sampled_symmetric_hausdorff_normalized"
                ),
                "metric_surface_samples": metric.get("surface_samples_per_direction"),
                "metric_vertex_cap": metric.get("vertex_sample_cap_per_direction"),
                "on_quality_complexity_pareto": as_bool_text(
                    record.get("on_quality_complexity_pareto")
                ),
                "dynamic_tested": "false",
                "dynamic_eligible": "",
                "success_worlds": "",
                "world_trials": "",
                "graph_pass": "",
                "throughput_env_steps_s": "",
                "original_throughput_env_steps_s": "",
                "throughput_ratio": "",
                "source_paths": rel(COMPLETE_JSON),
            }
        )
    return document, points


def find_static(root: Path, stem: str) -> Tuple[Optional[Path], Optional[Dict[str, Any]]]:
    path = root / "static" / f"{stem}.json"
    if path.exists():
        return path, load_json(path)
    return None, None


def find_dynamic(root: Path, stem: str) -> Tuple[Optional[Path], Optional[Dict[str, Any]]]:
    path = root / "dynamic" / f"{stem}.json"
    if path.exists():
        return path, load_json(path)
    return None, None


def parse_targeted_points() -> Tuple[List[Dict[str, Any]], Dict[Tuple[str, str], Dict[str, Any]]]:
    points_by_key: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
    dynamic_index: Dict[Tuple[str, str], Dict[str, Any]] = {}

    for asset, root in DYNAMIC_EXPERIMENTS.items():
        for path in dynamic_files(root):
            data = load_json(path)
            dynamic_index[(asset, path.stem)] = data

        hausdorff_dir = root / "hausdorff"
        if not hausdorff_dir.exists():
            continue
        for haus_path in sorted(hausdorff_dir.glob("*.json")):
            metric = load_json(haus_path)
            static_path, static = find_static(root, haus_path.stem)
            dynamic_path, dynamic = find_dynamic(root, haus_path.stem)
            static = static or {}
            dynamic = dynamic or {}
            config = static.get("config") or dynamic.get("config") or {}
            success, trials = max_translation_success(dynamic)
            throughput = max_translation_throughput(dynamic)
            original = parse_bench_throughput(root / "original.bench.log")
            index_sha = metric.get("artifact_index_sha256") or static.get("index_sha256")
            key = (
                asset,
                index_sha,
                metric.get("surface_samples_per_direction"),
                metric.get("vertex_sample_cap_per_direction"),
                metric.get("sampled_symmetric_hausdorff"),
            )
            source_paths = [haus_path]
            if static_path:
                source_paths.append(static_path)
            if dynamic_path:
                source_paths.append(dynamic_path)
            point = {
                "methodology": "targeted_high_density_20k",
                "asset": asset,
                "category": "",
                "source_experiment": rel(root),
                "status": "success",
                "config_slug": config.get("slug", haus_path.stem),
                "threshold": config.get("threshold"),
                "configured_normalized_threshold": static.get(
                    "configured_normalized_threshold", config.get("threshold")
                ),
                "real_metric": as_bool_text(static.get("real_metric")),
                "hull_cap": config.get("hulls"),
                "parts": static.get("part_count", metric.get("coacd_part_count")),
                "faces": static.get("total_faces"),
                "vertices": static.get("total_vertices"),
                "hausdorff_mm": metric.get("sampled_symmetric_hausdorff_mm"),
                "hausdorff_normalized": metric.get(
                    "sampled_symmetric_hausdorff_normalized"
                ),
                "metric_surface_samples": metric.get("surface_samples_per_direction"),
                "metric_vertex_cap": metric.get("vertex_sample_cap_per_direction"),
                "on_quality_complexity_pareto": "",
                "dynamic_tested": as_bool_text(bool(dynamic_path)),
                "dynamic_eligible": as_bool_text(dynamic.get("eligible")),
                "success_worlds": success if success is not None else "",
                "world_trials": trials if trials is not None else "",
                "graph_pass": as_bool_text((dynamic.get("graph") or {}).get("pass")),
                "throughput_env_steps_s": throughput if throughput is not None else "",
                "original_throughput_env_steps_s": original if original is not None else "",
                "throughput_ratio": (
                    throughput / original if throughput is not None and original else ""
                ),
                "source_paths": ";".join(rel(item) for item in source_paths),
            }
            if key in points_by_key:
                old_paths = points_by_key[key]["source_paths"].split(";")
                points_by_key[key]["source_paths"] = ";".join(
                    sorted(set(old_paths + point["source_paths"].split(";")))
                )
            else:
                points_by_key[key] = point

    # Preserve dynamic-only measurements (notably the historic black-bowl sweep)
    # without inventing a Hausdorff value for them.
    existing_dynamic = {
        (point["asset"], point["config_slug"])
        for point in points_by_key.values()
        if point["dynamic_tested"] == "true"
    }
    for (asset, stem), dynamic in sorted(dynamic_index.items()):
        config = dynamic.get("config") or {}
        slug = config.get("slug", stem)
        if (asset, slug) in existing_dynamic:
            continue
        static = dynamic.get("static") or {}
        success, trials = max_translation_success(dynamic)
        throughput = max_translation_throughput(dynamic)
        root = DYNAMIC_EXPERIMENTS[asset]
        original = parse_bench_throughput(root / "original.bench.log")
        points_by_key[("dynamic-only", asset, slug)] = {
            "methodology": "historic_or_dynamic_only",
            "asset": asset,
            "category": "",
            "source_experiment": rel(root),
            "status": "success",
            "config_slug": slug,
            "threshold": config.get("threshold"),
            "configured_normalized_threshold": static.get(
                "configured_normalized_threshold", config.get("threshold")
            ),
            "real_metric": as_bool_text(static.get("real_metric")),
            "hull_cap": config.get("hulls"),
            "parts": static.get("part_count"),
            "faces": static.get("total_faces"),
            "vertices": static.get("total_vertices"),
            "hausdorff_mm": "",
            "hausdorff_normalized": "",
            "metric_surface_samples": "",
            "metric_vertex_cap": "",
            "on_quality_complexity_pareto": "",
            "dynamic_tested": "true",
            "dynamic_eligible": as_bool_text(dynamic.get("eligible")),
            "success_worlds": success if success is not None else "",
            "world_trials": trials if trials is not None else "",
            "graph_pass": as_bool_text((dynamic.get("graph") or {}).get("pass")),
            "throughput_env_steps_s": throughput if throughput is not None else "",
            "original_throughput_env_steps_s": original if original is not None else "",
            "throughput_ratio": throughput / original if throughput is not None and original else "",
            "source_paths": rel(root / "dynamic" / f"{stem}.json"),
        }

    return list(points_by_key.values()), dynamic_index


def legacy_record_point(path: Path, methodology: str, hull_cap: int) -> Dict[str, Any]:
    data = load_json(path)
    asset = path.parent.name
    return {
        "methodology": methodology,
        "asset": asset,
        "category": data.get("category", ""),
        "source_experiment": rel(path.parents[2]),
        "status": data.get("status", "unknown"),
        "config_slug": path.stem,
        "threshold": data.get("nominal_threshold", data.get("configured_normalized_threshold")),
        "configured_normalized_threshold": data.get("configured_normalized_threshold"),
        "real_metric": as_bool_text(data.get("real_metric")),
        "hull_cap": hull_cap,
        "parts": data.get("part_count"),
        "faces": data.get("output_faces"),
        "vertices": data.get("output_vertices"),
        # Deliberately blank: these stopped sweeps are inventory, not complete curves.
        "hausdorff_mm": "",
        "hausdorff_normalized": "",
        "metric_surface_samples": "",
        "metric_vertex_cap": "",
        "on_quality_complexity_pareto": "",
        "dynamic_tested": "false",
        "dynamic_eligible": "",
        "success_worlds": "",
        "world_trials": "",
        "graph_pass": "",
        "throughput_env_steps_s": "",
        "original_throughput_env_steps_s": "",
        "throughput_ratio": "",
        "source_paths": rel(path),
    }


def parse_legacy_points() -> List[Dict[str, Any]]:
    points = []
    cap10 = (
        LXC
        / "coacd_hull_cap_curve_20260726"
        / "cap_010"
        / "records"
    )
    for path in sorted(cap10.glob("*/t0.005.json")):
        points.append(legacy_record_point(path, "legacy_incomplete_cap10", 10))
    cap20 = (
        LOCAL
        / "coacd_hull_cap_curve_20260726_local_cap20"
        / "cap_020"
        / "records"
    )
    for path in sorted(cap20.glob("*/t0.005.json")):
        points.append(legacy_record_point(path, "legacy_incomplete_cap20", 20))
    return points


def qualification_override(asset: str, summary: Dict[str, Any]) -> None:
    if asset != "akita_black_bowl":
        return
    path = (
        LXC
        / "coacd_pareto_20260720"
        / "qualification_20260721"
        / "summary.json"
    )
    if not path.exists():
        return
    variants = load_json(path).get("variants", [])
    original = next((item for item in variants if item.get("label") == "original"), None)
    candidates = [item for item in variants if item.get("label") != "original"]
    if not original or not candidates:
        return
    best = max(candidates, key=lambda item: item.get("median", -1))
    summary.update(
        {
            "best_candidate_slug": best.get("slug", best.get("label", "")),
            "best_candidate_success_worlds": 40,
            "best_candidate_world_trials": 40,
            "best_candidate_parts": best.get("parts", ""),
            "best_candidate_faces": best.get("faces", ""),
            "best_graph_pass": best.get("graph_pass", ""),
            "best_throughput_env_steps_s": best.get("median", ""),
            "original_throughput_env_steps_s": original.get("median", ""),
            "best_throughput_ratio": best.get("relative_to_original", ""),
        }
    )


def dynamic_summary(asset: str, root: Optional[Path]) -> Dict[str, Any]:
    empty = {
        "dynamic_records": 0,
        "dynamic_eligible": 0,
        "best_success_worlds": "",
        "best_world_trials": "",
        "best_graph_pass": "",
        "best_candidate_slug": "",
        "best_candidate_success_worlds": "",
        "best_candidate_world_trials": "",
        "best_candidate_parts": "",
        "best_candidate_faces": "",
        "best_candidate_hausdorff_mm": "",
        "best_throughput_env_steps_s": "",
        "original_throughput_env_steps_s": "",
        "best_throughput_ratio": "",
    }
    if root is None or not root.exists():
        return empty
    records = []
    for path in dynamic_files(root):
        data = load_json(path)
        success, trials = max_translation_success(data)
        records.append(
            {
                "path": path,
                "data": data,
                "success": success,
                "trials": trials,
                "throughput": max_translation_throughput(data),
            }
        )
    if not records:
        return empty
    eligible = [item for item in records if item["data"].get("eligible") is True]
    best_success = max(
        records,
        key=lambda item: (
            (item["success"] or -1) / (item["trials"] or 1),
            item["success"] or -1,
        ),
    )
    throughput_records = [item for item in eligible if item["throughput"] is not None]
    if throughput_records:
        best = max(throughput_records, key=lambda item: item["throughput"])
    elif eligible:
        best = max(eligible, key=lambda item: item["success"] or -1)
    else:
        best = best_success
    data = best["data"]
    candidate_success, candidate_trials = max_translation_success(data)
    static = data.get("static") or {}
    slug = (data.get("config") or {}).get("slug", best["path"].stem)
    original = parse_bench_throughput(root / "original.bench.log")
    hausdorff_path = root / "hausdorff" / f"{best['path'].stem}.json"
    hausdorff_mm: Any = ""
    if hausdorff_path.exists():
        hausdorff_mm = load_json(hausdorff_path).get("sampled_symmetric_hausdorff_mm", "")
    result = {
        "dynamic_records": len(records),
        "dynamic_eligible": len(eligible),
        "best_success_worlds": (
            best_success["success"] if best_success["success"] is not None else ""
        ),
        "best_world_trials": (
            best_success["trials"] if best_success["trials"] is not None else ""
        ),
        "best_graph_pass": (data.get("graph") or {}).get("pass", ""),
        "best_candidate_slug": slug,
        "best_candidate_success_worlds": (
            candidate_success if candidate_success is not None else ""
        ),
        "best_candidate_world_trials": (
            candidate_trials if candidate_trials is not None else ""
        ),
        "best_candidate_parts": static.get("part_count", ""),
        "best_candidate_faces": static.get("total_faces", ""),
        "best_candidate_hausdorff_mm": hausdorff_mm,
        "best_throughput_env_steps_s": (
            best["throughput"] if best["throughput"] is not None else ""
        ),
        "original_throughput_env_steps_s": original if original is not None else "",
        "best_throughput_ratio": (
            best["throughput"] / original if best["throughput"] and original else ""
        ),
    }
    qualification_override(asset, result)
    return result


def legacy_status(points: Sequence[Dict[str, Any]], asset: str, methodology: str) -> str:
    matches = [
        point for point in points
        if point["asset"] == asset and point["methodology"] == methodology
    ]
    if not matches:
        return "not run"
    statuses = sorted({str(point["status"]) for point in matches})
    return "/".join(statuses)


def final_disposition(asset: str, dynamic: Dict[str, Any]) -> str:
    if asset == "simple_rack":
        return "closed; keep native primitive collision"
    if asset == "akita_black_bowl":
        return "closed; bare gain did not survive frozen end-to-end test"
    if dynamic["dynamic_records"] == 0:
        return "closed; static measurements only"
    if dynamic["dynamic_eligible"] == 0:
        return "closed; dynamic candidates rejected"
    return "closed; experimental candidates archived, none promoted"


def build_summaries(
    complete_points: Sequence[Dict[str, Any]],
    legacy_points: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for point in complete_points:
        grouped[point["asset"]].append(point)
    summaries = []
    for asset in sorted(grouped):
        points = grouped[asset]
        best_quality = min(points, key=lambda point: float(point["hausdorff_mm"]))
        root = DYNAMIC_EXPERIMENTS.get(asset)
        dynamic = dynamic_summary(asset, root)
        summary = {
            "asset": asset,
            "category": points[0]["category"],
            "complete_points": len(points),
            "complete_coverage": "complete" if len(points) == 7 else "incomplete",
            "hull_min": min(int(point["parts"]) for point in points),
            "hull_max": max(int(point["parts"]) for point in points),
            "face_min": min(int(point["faces"]) for point in points),
            "face_max": max(int(point["faces"]) for point in points),
            "minimum_hausdorff_mm": best_quality["hausdorff_mm"],
            "minimum_hausdorff_normalized": best_quality["hausdorff_normalized"],
            "minimum_hausdorff_threshold": best_quality["threshold"],
            "minimum_hausdorff_hulls": best_quality["parts"],
            "minimum_hausdorff_faces": best_quality["faces"],
            "measured_pareto_points": sum(
                point["on_quality_complexity_pareto"] == "true" for point in points
            ),
            "legacy_cap10_status": legacy_status(
                legacy_points, asset, "legacy_incomplete_cap10"
            ),
            "legacy_cap20_status": legacy_status(
                legacy_points, asset, "legacy_incomplete_cap20"
            ),
            **dynamic,
            "visual_status": visual_status(root, asset),
            "final_disposition": final_disposition(asset, dynamic),
        }
        summaries.append(summary)
    return summaries


def write_csv(path: Path, rows: Sequence[Dict[str, Any]], fields: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def fmt_int(value: Any) -> str:
    return f"{int(round(float(value))):,}" if value not in ("", None) else "-"


def fmt_float(value: Any, digits: int = 3) -> str:
    return f"{float(value):.{digits}f}" if value not in ("", None) else "-"


def dynamic_cell(row: Dict[str, Any]) -> str:
    if not row["dynamic_records"]:
        return "not run"
    success = (
        f"{row['best_success_worlds']}/{row['best_world_trials']}"
        if row["best_world_trials"] != ""
        else "-"
    )
    graph = as_bool_text(row["best_graph_pass"]) or "-"
    candidate_success = (
        f"{row['best_candidate_success_worlds']}/{row['best_candidate_world_trials']}"
        if row["best_candidate_world_trials"] != ""
        else "-"
    )
    return (
        f"{row['dynamic_records']} tested; {row['dynamic_eligible']} eligible; "
        f"max {success}; speed point {candidate_success}; Graph {graph}"
    )


def throughput_cell(row: Dict[str, Any]) -> str:
    if row["best_throughput_env_steps_s"] == "":
        return "-"
    ratio = (
        f" ({float(row['best_throughput_ratio']):.3f}x)"
        if row["best_throughput_ratio"] != ""
        else ""
    )
    return fmt_int(row["best_throughput_env_steps_s"]) + ratio


def write_summary_markdown(rows: Sequence[Dict[str, Any]]) -> None:
    lines = [
        "# CoACD existing-result asset inventory",
        "",
        "This table is generated from archived measurements only. `7/7` is the complete ",
        "cap-20 scan with `real_metric=false`; targeted dynamic results use a separate ",
        "20k-surface/10k-vertex Hausdorff measurement where available. A visual-identity ",
        "PASS only proves that the visual mesh was not replaced; it is not collision accuracy.",
        "",
        "| Asset | Category | Unified coverage | Hulls / faces | Minimum measured HD | Pareto | Legacy inventory | Dynamic gate | Best bare throughput | Visual evidence | Final disposition |",
        "|---|---|---:|---:|---:|---:|---|---|---:|---|---|",
    ]
    for row in rows:
        category = CATEGORY_LABELS.get(row["category"], row["category"])
        quality = (
            f"{fmt_float(row['minimum_hausdorff_mm'])} mm @ "
            f"t={float(row['minimum_hausdorff_threshold']):.5g}, "
            f"h={row['minimum_hausdorff_hulls']}"
        )
        legacy = f"cap10 {row['legacy_cap10_status']}; cap20 {row['legacy_cap20_status']}"
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{row['asset']}`",
                    category,
                    f"{row['complete_points']}/7",
                    f"{row['hull_min']}--{row['hull_max']} / {row['face_min']}--{row['face_max']}",
                    quality,
                    str(row["measured_pareto_points"]),
                    legacy,
                    dynamic_cell(row),
                    throughput_cell(row),
                    row["visual_status"],
                    row["final_disposition"],
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "Final rule: no row in this table is promoted to the public/default collision set. ",
            "The original LIBERO collision definitions remain authoritative.",
            "",
        ]
    )
    (OUT / "asset_summary.md").write_text("\n".join(lines), encoding="utf-8")


def complete_pareto(points: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [point for point in points if point["on_quality_complexity_pareto"] == "true"]


def plot_quality_complexity(points: Sequence[Dict[str, Any]]) -> None:
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for point in points:
        grouped[point["asset"]].append(point)
    assets = sorted(grouped)
    columns = 6
    rows = math.ceil(len(assets) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(21, 22), squeeze=False)
    cmap = plt.get_cmap("viridis")
    thresholds = sorted({float(point["threshold"]) for point in points})
    norm = plt.Normalize(min(thresholds), max(thresholds))
    for ax, asset in zip(axes.flat, assets):
        asset_points = grouped[asset]
        x = [float(point["parts"]) for point in asset_points]
        y = [100.0 * float(point["hausdorff_normalized"]) for point in asset_points]
        c = [float(point["threshold"]) for point in asset_points]
        ax.scatter(x, y, c=c, cmap=cmap, norm=norm, s=26, edgecolor="white", linewidth=0.35)
        frontier = sorted(
            complete_pareto(asset_points),
            key=lambda point: (float(point["parts"]), float(point["hausdorff_normalized"])),
        )
        if frontier:
            ax.plot(
                [float(point["parts"]) for point in frontier],
                [100.0 * float(point["hausdorff_normalized"]) for point in frontier],
                color="#c43c39",
                marker="o",
                markersize=3.5,
                linewidth=1.1,
                zorder=3,
            )
        ax.set_title(asset.replace("_", " "), fontsize=8.5)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
        ax.grid(alpha=0.2, linewidth=0.5)
        ax.tick_params(labelsize=7)
    for ax in axes.flat[len(assets):]:
        ax.axis("off")
    fig.suptitle(
        "All 41 assets: measured quality vs actual hull count (287 raw points)",
        fontsize=16,
        y=0.998,
    )
    fig.supylabel("Sampled symmetric Hausdorff / bbox diagonal (%)", fontsize=12)
    colorbar_ax = fig.add_axes([0.15, 0.075, 0.70, 0.012])
    colorbar = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap),
        cax=colorbar_ax,
        orientation="horizontal",
    )
    colorbar.set_label("Configured normalized threshold (real_metric=false)")
    fig.text(
        0.5,
        0.008,
        "Dots are measurements. Red segments connect only measured per-asset Pareto points; no fit, smoothing, or interpolation.",
        ha="center",
        fontsize=9,
    )
    fig.supxlabel("Actual output convex hull count", fontsize=12, y=0.035)
    fig.subplots_adjust(left=0.055, right=0.99, top=0.97, bottom=0.125, hspace=0.48, wspace=0.34)
    fig.savefig(OUT / "all_assets_quality_complexity_raw.png", dpi=180)
    plt.close(fig)


def plot_threshold_response(points: Sequence[Dict[str, Any]]) -> None:
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for point in points:
        grouped[point["asset"]].append(point)
    assets = sorted(grouped)
    columns = 6
    rows = math.ceil(len(assets) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(21, 22), squeeze=False)
    cmap = plt.get_cmap("plasma")
    norm = plt.Normalize(1, 20)
    for ax, asset in zip(axes.flat, assets):
        asset_points = sorted(grouped[asset], key=lambda point: float(point["threshold"]))
        ax.scatter(
            [float(point["threshold"]) for point in asset_points],
            [float(point["faces"]) for point in asset_points],
            c=[float(point["parts"]) for point in asset_points],
            cmap=cmap,
            norm=norm,
            s=28,
            edgecolor="white",
            linewidth=0.35,
        )
        ax.set_title(asset.replace("_", " "), fontsize=8.5)
        ax.grid(alpha=0.2, linewidth=0.5)
        ax.tick_params(labelsize=7)
        ax.set_xlim(0.035, 0.125)
    for ax in axes.flat[len(assets):]:
        ax.axis("off")
    fig.suptitle(
        "All 41 assets: configured threshold response (287 raw points)",
        fontsize=16,
        y=0.998,
    )
    fig.supylabel("Output triangle faces", fontsize=12)
    colorbar_ax = fig.add_axes([0.15, 0.075, 0.70, 0.012])
    colorbar = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap),
        cax=colorbar_ax,
        orientation="horizontal",
    )
    colorbar.set_label("Actual output convex hull count")
    fig.text(
        0.5,
        0.008,
        "Raw measured points only. The fixed 20-hull cap explains many saturated, non-monotonic face-count responses.",
        ha="center",
        fontsize=9,
    )
    fig.supxlabel("Configured normalized threshold (real_metric=false)", fontsize=12, y=0.035)
    fig.subplots_adjust(left=0.055, right=0.99, top=0.97, bottom=0.125, hspace=0.48, wspace=0.34)
    fig.savefig(OUT / "all_assets_threshold_response_raw.png", dpi=180)
    plt.close(fig)


def plot_dynamic_quality_throughput(points: Sequence[Dict[str, Any]]) -> None:
    candidates = []
    for point in points:
        if point["methodology"] != "targeted_high_density_20k":
            continue
        if point["hausdorff_normalized"] in ("", None):
            continue
        if point["throughput_env_steps_s"] in ("", None):
            continue
        if point["original_throughput_env_steps_s"] in ("", None, 0):
            continue
        candidates.append(point)
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for point in candidates:
        grouped[point["asset"]].append(point)
    assets = sorted(grouped)
    if not assets:
        return
    columns = 3
    rows = math.ceil(len(assets) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(15, 4.6 * rows), squeeze=False)
    colors = {True: "#178f65", False: "#6f7782"}
    for ax, asset in zip(axes.flat, assets):
        asset_points = grouped[asset]
        for point in asset_points:
            eligible = point["dynamic_eligible"] == "true"
            ax.scatter(
                100.0 * float(point["hausdorff_normalized"]),
                float(point["throughput_env_steps_s"])
                / float(point["original_throughput_env_steps_s"]),
                s=38,
                color=colors[eligible] if eligible else "none",
                edgecolor=colors[eligible],
                linewidth=1.0,
            )
        best = max(
            asset_points,
            key=lambda point: float(point["throughput_env_steps_s"]),
        )
        label_match = re.search(r"_h(\d+).*_v(\d+)", best["config_slug"])
        label = (
            f"h{label_match.group(1)}/v{label_match.group(2)}"
            if label_match
            else best["config_slug"]
        )
        ax.annotate(
            label,
            (
                100.0 * float(best["hausdorff_normalized"]),
                float(best["throughput_env_steps_s"])
                / float(best["original_throughput_env_steps_s"]),
            ),
            xytext=(4, 5),
            textcoords="offset points",
            fontsize=8,
        )
        ax.axhline(1.0, color="#2f343b", linestyle="--", linewidth=0.8, alpha=0.65)
        ax.set_title(asset.replace("_", " "), fontsize=11)
        ax.set_xlabel("Hausdorff / bbox diagonal (%)")
        ax.set_ylabel("Bare throughput / original")
        ax.grid(alpha=0.2, linewidth=0.5)
    for ax in axes.flat[len(assets):]:
        ax.axis("off")
    legend = [
        Line2D([0], [0], marker="o", linestyle="", color="#178f65", label="dynamic eligible"),
        Line2D(
            [0], [0], marker="o", linestyle="", markerfacecolor="none",
            markeredgecolor="#6f7782", color="#6f7782", label="not eligible"
        ),
        Line2D([0], [0], linestyle="--", color="#2f343b", label="original throughput"),
    ]
    fig.legend(handles=legend, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.965))
    fig.suptitle(
        "Targeted dynamic candidates: high-density quality vs within-task bare throughput",
        fontsize=15,
        y=0.995,
    )
    fig.text(
        0.5,
        0.012,
        "20k surface + 10k vertex samples. Panels have different tasks/models and must not be compared by absolute throughput.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0.02, 0.045, 0.98, 0.92))
    fig.savefig(OUT / "dynamic_candidates_quality_throughput.png", dpi=180)
    plt.close(fig)


def source_manifest() -> Dict[str, Any]:
    source_files = [COMPLETE_JSON]
    if SIMPLE_RACK_ASSESSMENT.exists():
        source_files.append(SIMPLE_RACK_ASSESSMENT)
    source_files.extend(
        sorted(
            path
            for path in (OUT / "sources").rglob("*")
            if path.is_file()
        )
    )
    files = []
    hashes: Dict[str, List[str]] = defaultdict(list)
    for path in source_files:
        digest = sha256(path)
        item = {
            "path": rel(path),
            "bytes": path.stat().st_size,
            "sha256": digest,
        }
        files.append(item)
        hashes[digest].append(item["path"])
    duplicate_groups = [
        {"sha256": digest, "paths": paths}
        for digest, paths in sorted(hashes.items())
        if len(paths) > 1
    ]
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "policy": (
            "Read existing records only; no CoACD generation, retry, Hausdorff recomputation, "
            "fit, smoothing, or interpolation."
        ),
        "methodologies": {
            "complete_41x7_cap20_5k": {
                "assets": 41,
                "points": 287,
                "real_metric": False,
                "max_convex_hull": 20,
                "surface_samples_per_direction": 5000,
                "vertex_sample_cap_per_direction": 5000,
            },
            "targeted_high_density_20k": {
                "scope": "selected dynamically tested assets only",
                "surface_samples_per_direction": 20000,
                "vertex_sample_cap_per_direction": 10000,
            },
            "legacy_incomplete_cap10_cap20": {
                "scope": "inventory only; excluded from Hausdorff curves"
            },
        },
        "source_file_count": len(files),
        "source_bytes": sum(item["bytes"] for item in files),
        "files": files,
        "exact_duplicate_groups": duplicate_groups,
    }


def write_duplicate_manifest(manifest: Dict[str, Any]) -> None:
    def manifest_path(value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else OUT / path

    rows = []
    for group in manifest["exact_duplicate_groups"]:
        canonical = sorted(group["paths"])[0]
        for duplicate in sorted(group["paths"])[1:]:
            canonical_path = manifest_path(canonical)
            duplicate_path = manifest_path(duplicate)
            hardlinked = (
                canonical_path.exists()
                and duplicate_path.exists()
                and canonical_path.stat().st_dev == duplicate_path.stat().st_dev
                and canonical_path.stat().st_ino == duplicate_path.stat().st_ino
            )
            rows.append(
                {
                    "sha256": group["sha256"],
                    "canonical_path": canonical,
                    "duplicate_path": duplicate,
                    "action": (
                        "hardlinked; both paths retained"
                        if hardlinked
                        else "retained_path; eligible_for_hardlink_only"
                    ),
                }
            )
    write_csv(
        OUT / "duplicate_manifest.csv",
        rows,
        ["sha256", "canonical_path", "duplicate_path", "action"],
    )


def write_readme(
    complete_count: int,
    targeted_count: int,
    legacy_count: int,
    summary_count: int,
) -> None:
    text = f"""# CoACD existing-result closeout archive

This directory is the final read-only aggregation of the CoACD work completed before
2026-07-27. The builder imports no CoACD module and runs no generator, simulator,
renderer, or Hausdorff calculator.

## Contents

- `asset_summary.csv` / `asset_summary.md`: one row for each of {summary_count} canonical LIBERO object assets.
- `existing_points.csv` / `existing_points.json`: {complete_count} complete-sweep points, {targeted_count} targeted/dynamic points, and {legacy_count} incomplete legacy inventory rows.
- `all_assets_quality_complexity_raw.png`: 41 per-asset quality-complexity panels.
- `all_assets_threshold_response_raw.png`: 41 per-asset threshold-face panels.
- `dynamic_candidates_quality_throughput.png`: high-density quality vs within-task bare-throughput panels.
- `source_manifest.json`: hashes, methodology boundaries, and provenance.
- `duplicate_manifest.csv`: exact-content duplicate audit; paths are retained for provenance.

## Rebuild

```bash
python3 \\
  results/coacd_41assets/final_aggregate/build_existing_results.py
```

Running this on a different checkout path reproduces every measured value
byte-for-byte, but it also rewrites the `source_experiment`/`source_paths`
provenance strings in `existing_points.csv`/`.json` to the local absolute
path (they otherwise deliberately preserve the original generation machine's
path). Don't commit the regenerated output over the checked-in files unless
you intend to replace that provenance trail.

The plots show raw measurements only. There is no fitted curve, smoothing, or
interpolation. Red lines in the quality-complexity grid connect only measured
per-asset Pareto points. The incomplete cap-10/cap-20 sweeps are inventory rows and
are excluded from Hausdorff plots.

No archived candidate is the public/default collision set. The original LIBERO
collision assets remain the default, and this CoACD branch is closed.
"""
    (OUT / "README.md").write_text(text, encoding="utf-8")


def validate(
    complete_document: Dict[str, Any],
    complete_points: Sequence[Dict[str, Any]],
    summaries: Sequence[Dict[str, Any]],
) -> None:
    assert len(complete_document["records"]) == 287
    assert len(complete_points) == 287
    assert len(summaries) == 41
    assert all(row["complete_points"] == 7 for row in summaries)
    assert all(point["real_metric"] == "false" for point in complete_points)
    assert all(
        point["metric_surface_samples"] == 5000
        and point["metric_vertex_cap"] == 5000
        for point in complete_points
    )


def main() -> None:
    complete_document, complete_points = parse_complete_points()
    targeted_points, _ = parse_targeted_points()
    legacy_points = parse_legacy_points()
    summaries = build_summaries(complete_points, legacy_points)
    validate(complete_document, complete_points, summaries)

    all_points = complete_points + sorted(
        targeted_points + legacy_points,
        key=lambda point: (
            point["methodology"],
            point["asset"],
            str(point["config_slug"]),
        ),
    )
    write_csv(OUT / "asset_summary.csv", summaries, SUMMARY_FIELDS)
    write_summary_markdown(summaries)
    write_csv(OUT / "existing_points.csv", all_points, POINT_FIELDS)
    (OUT / "existing_points.json").write_text(
        json.dumps(
            {
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "policy": "existing measured records only",
                "records": all_points,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    plot_quality_complexity(complete_points)
    plot_threshold_response(complete_points)
    plot_dynamic_quality_throughput(targeted_points)

    manifest = source_manifest()
    (OUT / "source_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    write_duplicate_manifest(manifest)
    write_readme(
        complete_count=len(complete_points),
        targeted_count=len(targeted_points),
        legacy_count=len(legacy_points),
        summary_count=len(summaries),
    )
    print(
        json.dumps(
            {
                "assets": len(summaries),
                "complete_points": len(complete_points),
                "targeted_dynamic_points": len(targeted_points),
                "legacy_inventory_points": len(legacy_points),
                "source_files": manifest["source_file_count"],
                "exact_duplicate_groups": len(manifest["exact_duplicate_groups"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
