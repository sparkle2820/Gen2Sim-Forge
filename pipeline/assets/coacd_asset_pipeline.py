#!/usr/bin/env python3
"""Non-destructive, reproducible CoACD preprocessing for collision meshes."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.metadata
import json
import math
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import trimesh


SUPPORTED_MESH_SUFFIXES = {".obj", ".off", ".ply", ".stl"}
SCHEMA_VERSION = 1
CONVEX_REPAIR_LIMITS = {
    "relative_volume_gap": 1e-6,
    "relative_area_gap": 1e-4,
    "surface_gap_over_scale": 5e-3,
    "surface_subdivisions": 8,
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect_inputs(values: list[str], recursive: bool) -> list[Path]:
    paths: list[Path] = []
    for value in values:
        path = Path(value).expanduser().resolve()
        if path.is_file():
            paths.append(path)
            continue
        if not path.is_dir():
            raise FileNotFoundError(f"input does not exist: {path}")
        iterator = path.rglob("*") if recursive else path.glob("*")
        paths.extend(
            candidate.resolve()
            for candidate in iterator
            if candidate.is_file()
            and candidate.suffix.lower() in SUPPORTED_MESH_SUFFIXES
        )
    unique = sorted(set(paths))
    if not unique:
        suffixes = ", ".join(sorted(SUPPORTED_MESH_SUFFIXES))
        raise ValueError(f"no supported meshes found; expected one of: {suffixes}")
    return unique


def load_triangle_mesh(path: Path, scale: np.ndarray) -> trimesh.Trimesh:
    loaded = trimesh.load(path, force="mesh", process=False)
    if isinstance(loaded, trimesh.Scene):
        if not loaded.geometry:
            raise ValueError(f"mesh scene is empty: {path}")
        loaded = trimesh.util.concatenate(tuple(loaded.geometry.values()))
    if not isinstance(loaded, trimesh.Trimesh):
        raise TypeError(f"unsupported trimesh result for {path}: {type(loaded)}")

    vertices = np.asarray(loaded.vertices, dtype=np.float64) * scale[None, :]
    faces = np.asarray(loaded.faces, dtype=np.int64)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 4:
        raise ValueError(f"invalid vertices in {path}: {vertices.shape}")
    if faces.ndim != 2 or faces.shape[1] != 3 or len(faces) < 4:
        raise ValueError(f"CoACD requires a triangle mesh: {path}, faces={faces.shape}")
    if not np.isfinite(vertices).all():
        raise ValueError(f"mesh contains non-finite vertices: {path}")
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def mesh_stats(mesh: trimesh.Trimesh, *, include_convex: bool = False) -> dict:
    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    stats = {
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "watertight": bool(mesh.is_watertight),
        "bounds": bounds.tolist(),
        "extents": (bounds[1] - bounds[0]).tolist(),
    }
    if include_convex:
        stats["convex"] = bool(mesh.is_convex)
    return stats


def deterministic_surface_samples(
    mesh: trimesh.Trimesh, subdivisions: int
) -> np.ndarray:
    weights = np.asarray(
        [
            (first / subdivisions, second / subdivisions, third / subdivisions)
            for first in range(subdivisions + 1)
            for second in range(subdivisions + 1 - first)
            for third in (subdivisions - first - second,)
        ],
        dtype=np.float64,
    )
    return np.einsum("fvc,pv->fpc", mesh.triangles, weights).reshape((-1, 3))


def numerical_convexity_repair(
    mesh: trimesh.Trimesh,
) -> tuple[trimesh.Trimesh, dict]:
    hull = mesh.convex_hull
    scale = float(mesh.scale)
    if not math.isfinite(scale) or scale <= 0:
        raise RuntimeError(f"invalid mesh scale for convex repair: {scale}")

    nonzero = mesh.area_faces > trimesh.constants.tol.zero
    adjacency_ok = nonzero[mesh.face_adjacency].all(axis=1)
    projections = mesh.face_adjacency_projections[adjacency_ok]
    max_projection = float(projections.max()) if len(projections) else math.inf
    volume = abs(float(mesh.volume))
    hull_volume = abs(float(hull.volume))
    area = float(mesh.area)
    hull_area = float(hull.area)
    denominator = np.finfo(np.float64).eps
    relative_volume_gap = abs(hull_volume - volume) / max(hull_volume, denominator)
    relative_area_gap = abs(hull_area - area) / max(hull_area, denominator)

    subdivisions = int(CONVEX_REPAIR_LIMITS["surface_subdivisions"])
    # Normalize distance queries to make absolute triangle tolerances scale-independent.
    center = np.asarray(mesh.bounds).mean(axis=0)
    query_mesh = mesh.copy()
    query_hull = hull.copy()
    query_mesh.vertices = (np.asarray(mesh.vertices)-center)/scale
    query_hull.vertices = (np.asarray(hull.vertices)-center)/scale
    mesh_samples = deterministic_surface_samples(query_mesh, subdivisions)
    hull_samples = deterministic_surface_samples(query_hull, subdivisions)
    mesh_to_hull = trimesh.proximity.closest_point_naive(query_hull, mesh_samples)[1]
    hull_to_mesh = trimesh.proximity.closest_point_naive(query_mesh, hull_samples)[1]
    surface_gap = float(max(mesh_to_hull.max(), hull_to_mesh.max()))*scale
    metrics = {
        "method": "replace_with_exact_convex_hull_of_returned_vertices",
        "raw_vertices": int(len(mesh.vertices)),
        "raw_faces": int(len(mesh.faces)),
        "repaired_vertices": int(len(hull.vertices)),
        "repaired_faces": int(len(hull.faces)),
        "relative_volume_gap": relative_volume_gap,
        "relative_area_gap": relative_area_gap,
        "max_projection": max_projection,
        "max_projection_over_scale": max_projection / scale,
        "surface_query_frame": "unit bbox diagonal, original metric mesh bytes preserved",
        "surface_gap": surface_gap,
        "surface_gap_over_scale": surface_gap / scale,
        "scale": scale,
        "limits": CONVEX_REPAIR_LIMITS,
    }
    violations = [
        key
        for key in (
            "relative_volume_gap",
            "relative_area_gap",
            "surface_gap_over_scale",
        )
        if not math.isfinite(metrics[key])
        or metrics[key] > float(CONVEX_REPAIR_LIMITS[key])
    ]
    metrics["violations"] = violations
    metrics["accepted"] = not violations
    if violations:
        raise RuntimeError(
            "numerical convexity repair exceeds limits: "
            + json.dumps(metrics, sort_keys=True)
        )
    if not hull.is_watertight or not hull.is_convex:
        raise RuntimeError(
            "numerical convexity repair did not produce a watertight convex hull"
        )
    return hull, metrics


def coacd_parameters(args: argparse.Namespace) -> dict:
    return {
        "threshold": args.threshold,
        "max_convex_hull": args.max_convex_hull,
        "preprocess_mode": args.preprocess_mode,
        "preprocess_resolution": args.preprocess_resolution,
        "resolution": args.resolution,
        "mcts_nodes": args.mcts_nodes,
        "mcts_iterations": args.mcts_iterations,
        "mcts_max_depth": args.mcts_max_depth,
        "pca": args.pca,
        "merge": not args.no_merge,
        "decimate": args.decimate,
        "max_ch_vertex": args.max_ch_vertex,
        "extrude": args.extrude,
        "extrude_margin": args.extrude_margin,
        "apx_mode": args.approximate_mode,
        "seed": args.seed,
        "real_metric": args.real_metric,
    }


def validate_args(args: argparse.Namespace) -> None:
    if args.threshold <= 0:
        raise ValueError("--threshold must be positive")
    if not args.real_metric and not 0.005 <= args.threshold <= 1.0:
        raise ValueError("normalized --threshold must be in [0.005, 1.0]")
    if args.max_convex_hull == 0 or args.max_convex_hull < -1:
        raise ValueError("--max-convex-hull must be -1 or positive")
    if args.no_merge and args.max_convex_hull != -1:
        raise ValueError("--max-convex-hull requires merge; remove --no-merge")
    if args.preprocess_resolution < 20 or args.preprocess_resolution > 100:
        raise ValueError("--preprocess-resolution must be in [20, 100]")
    if args.resolution < 1000 or args.resolution > 10000:
        raise ValueError("--resolution must be in [1000, 10000]")
    if args.mcts_nodes < 10:
        raise ValueError("--mcts-nodes must be at least 10")
    if args.mcts_nodes > 40 and not args.allow_experimental_mcts_nodes:
        raise ValueError(
            "--mcts-nodes above the documented maximum 40 requires "
            "--allow-experimental-mcts-nodes"
        )
    if args.mcts_iterations < 60 or args.mcts_iterations > 2000:
        raise ValueError("--mcts-iterations must be in [60, 2000]")
    if args.mcts_max_depth < 2 or args.mcts_max_depth > 7:
        raise ValueError("--mcts-max-depth must be in [2, 7]")
    if args.max_ch_vertex < 4:
        raise ValueError("--max-ch-vertex must be at least 4")
    if args.extrude_margin < 0:
        raise ValueError("--extrude-margin must be nonnegative")
    if args.seed < 0:
        raise ValueError("--seed must be nonnegative")
    scale = np.asarray(args.scale, dtype=np.float64)
    if scale.shape != (3,) or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("--scale requires three finite positive values")


def run_one(
    source: Path,
    destination: Path,
    scale: np.ndarray,
    parameters: dict,
    repair_numerical_convexity: bool = False,
) -> dict:
    import coacd

    source_hash = sha256_file(source)
    mesh = load_triangle_mesh(source, scale)
    source_stats = mesh_stats(mesh)
    coacd_mesh = coacd.Mesh(
        np.asarray(mesh.vertices, dtype=np.float64),
        np.asarray(mesh.faces, dtype=np.int32),
    )

    started = time.perf_counter()
    parts = coacd.run_coacd(coacd_mesh, **parameters)
    elapsed = time.perf_counter() - started
    if not parts:
        raise RuntimeError(f"CoACD returned no convex parts for {source}")

    destination.mkdir(parents=True)
    output_parts = []
    total_vertices = 0
    total_faces = 0
    raw_total_vertices = 0
    raw_total_faces = 0
    convex_repair_count = 0
    for index, (vertices, faces) in enumerate(parts):
        part = trimesh.Trimesh(
            vertices=np.asarray(vertices, dtype=np.float64),
            faces=np.asarray(faces, dtype=np.int64),
            process=False,
        )
        if len(part.vertices) < 4 or len(part.faces) < 4:
            raise RuntimeError(
                f"CoACD part {index} is degenerate: "
                f"vertices={len(part.vertices)} faces={len(part.faces)}"
            )
        raw_part_stats = mesh_stats(part, include_convex=True)
        raw_total_vertices += raw_part_stats["vertices"]
        raw_total_faces += raw_part_stats["faces"]
        convex_repair = None
        if not raw_part_stats["watertight"]:
            raise RuntimeError(
                f"CoACD part {index} failed geometry validation: "
                f"watertight={raw_part_stats['watertight']} "
                f"convex={raw_part_stats['convex']}"
            )
        if not raw_part_stats["convex"]:
            if not repair_numerical_convexity:
                raise RuntimeError(
                    f"CoACD part {index} failed geometry validation: "
                    f"watertight={raw_part_stats['watertight']} "
                    f"convex={raw_part_stats['convex']}"
                )
            part, convex_repair = numerical_convexity_repair(part)
            convex_repair_count += 1
        part_stats = mesh_stats(part, include_convex=True)
        if not part_stats["watertight"] or not part_stats["convex"]:
            raise RuntimeError(
                f"CoACD part {index} failed post-repair validation: "
                f"watertight={part_stats['watertight']} "
                f"convex={part_stats['convex']}"
            )
        filename = f"part_{index:03d}.obj"
        output_path = destination / filename
        part.export(output_path, file_type="obj")
        part_record = {
            "index": index,
            "file": filename,
            "sha256": sha256_file(output_path),
            "raw_vertices": raw_part_stats["vertices"],
            "raw_faces": raw_part_stats["faces"],
            "raw_convex": raw_part_stats["convex"],
            "convex_repair": convex_repair,
            **part_stats,
        }
        output_parts.append(part_record)
        total_vertices += part_record["vertices"]
        total_faces += part_record["faces"]

    record = {
        "source": str(source),
        "source_sha256": source_hash,
        "scale_applied": scale.tolist(),
        "source_mesh": source_stats,
        "parameters": parameters,
        "validation": {
            "repair_numerical_convexity": repair_numerical_convexity,
            "convex_repair_limits": CONVEX_REPAIR_LIMITS,
        },
        "elapsed_seconds": elapsed,
        "part_count": len(output_parts),
        "convex_repair_count": convex_repair_count,
        "raw_output_vertices": raw_total_vertices,
        "raw_output_faces": raw_total_faces,
        "output_vertices": total_vertices,
        "output_faces": total_faces,
        "parts": output_parts,
    }
    write_json_atomic(destination / "manifest.json", record)
    return record


def write_json_atomic(path: Path, payload: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")
    os.replace(temporary, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run CoACD without modifying source assets. The output directory must "
            "not already exist, and every parameter is recorded in index.json."
        )
    )
    parser.add_argument("--input", nargs="+", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--scale", nargs=3, type=float, default=(1.0, 1.0, 1.0))
    parser.add_argument("--threshold", type=float, default=0.05)
    parser.add_argument("--real-metric", action="store_true")
    parser.add_argument("--max-convex-hull", type=int, default=-1)
    parser.add_argument(
        "--preprocess-mode", choices=("auto", "on", "off"), default="auto"
    )
    parser.add_argument("--preprocess-resolution", type=int, default=50)
    parser.add_argument("--resolution", type=int, default=2000)
    parser.add_argument("--mcts-nodes", type=int, default=20)
    parser.add_argument(
        "--allow-experimental-mcts-nodes",
        action="store_true",
        help="allow values above CoACD's documented maximum of 40",
    )
    parser.add_argument("--mcts-iterations", type=int, default=150)
    parser.add_argument("--mcts-max-depth", type=int, default=3)
    parser.add_argument("--pca", action="store_true")
    parser.add_argument("--no-merge", action="store_true")
    parser.add_argument("--decimate", action="store_true")
    parser.add_argument("--max-ch-vertex", type=int, default=256)
    parser.add_argument(
        "--repair-numerical-convexity",
        action="store_true",
        help=(
            "replace a watertight near-convex CoACD part with the exact convex "
            "hull of its returned vertices only when fixed fail-closed limits pass"
        ),
    )
    parser.add_argument("--extrude", action="store_true")
    parser.add_argument("--extrude-margin", type=float, default=0.01)
    parser.add_argument(
        "--approximate-mode", choices=("ch", "box"), default="ch"
    )
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    validate_args(args)
    if args.mcts_nodes > 40:
        print(
            "WARNING: --mcts-nodes exceeds CoACD's documented maximum of 40; "
            "treat this as an experimental parameter",
            file=sys.stderr,
        )
    sources = collect_inputs(args.input, args.recursive)
    scale = np.asarray(args.scale, dtype=np.float64)
    parameters = coacd_parameters(args)
    output_root = Path(args.output_root).expanduser().resolve()

    print(f"inputs={len(sources)}")
    for source in sources:
        mesh = load_triangle_mesh(source, scale)
        stats = mesh_stats(mesh)
        print(
            f"{source}: vertices={stats['vertices']} faces={stats['faces']} "
            f"watertight={stats['watertight']} extents={stats['extents']}"
        )
    if args.dry_run:
        print("dry-run: no output written")
        return
    if output_root.exists():
        raise FileExistsError(
            f"refusing to overwrite output root: {output_root}; choose a new path"
        )

    output_root.parent.mkdir(parents=True, exist_ok=True)
    temporary_root = Path(
        tempfile.mkdtemp(prefix=f".{output_root.name}.tmp-", dir=output_root.parent)
    )
    try:
        records = []
        for source in sources:
            source_hash = sha256_file(source)
            asset_name = f"{source.stem}-{source_hash[:10]}"
            record = run_one(
                source,
                temporary_root / "assets" / asset_name,
                scale,
                parameters,
                args.repair_numerical_convexity,
            )
            record["asset"] = asset_name
            records.append(record)

        index = {
            "schema_version": SCHEMA_VERSION,
            "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "tool": "coacd_asset_pipeline.py",
            "coacd_version": importlib.metadata.version("coacd"),
            "trimesh_version": importlib.metadata.version("trimesh"),
            "assets": records,
        }
        write_json_atomic(temporary_root / "index.json", index)
        os.replace(temporary_root, output_root)
    except BaseException:
        shutil.rmtree(temporary_root, ignore_errors=True)
        raise

    print(f"wrote {output_root}")
    for record in records:
        print(
            f"{record['asset']}: parts={record['part_count']} "
            f"faces={record['output_faces']} repairs={record['convex_repair_count']} "
            f"elapsed={record['elapsed_seconds']:.3f}s"
        )


if __name__ == "__main__":
    main()
