#!/usr/bin/env python3
"""Deterministic sampled surface-distance metrics for CoACD artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh


ALGORITHM = "sampled_symmetric_surface_hausdorff_v2"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_mesh(path: Path) -> trimesh.Trimesh:
    loaded = trimesh.load(path, force="mesh", process=False)
    if isinstance(loaded, trimesh.Scene):
        if not loaded.geometry:
            raise ValueError(f"empty mesh scene: {path}")
        loaded = trimesh.util.concatenate(tuple(loaded.geometry.values()))
    if not isinstance(loaded, trimesh.Trimesh):
        raise TypeError(f"unsupported mesh type for {path}: {type(loaded)}")
    if not len(loaded.faces) or not len(loaded.vertices):
        raise ValueError(f"empty mesh: {path}")
    nondegenerate = loaded.nondegenerate_faces()
    if not np.all(nondegenerate):
        loaded.update_faces(nondegenerate)
        loaded.remove_unreferenced_vertices()
    if not len(loaded.faces):
        raise ValueError(f"mesh contains no nondegenerate triangles: {path}")
    return loaded


def load_source(path: Path, scale: tuple[float, float, float]) -> trimesh.Trimesh:
    mesh = load_mesh(path)
    mesh.vertices = np.asarray(mesh.vertices, dtype=np.float64) * np.asarray(
        scale, dtype=np.float64
    )
    mesh.remove_unreferenced_vertices()
    return mesh


def load_parts(artifact_root: Path) -> tuple[list[trimesh.Trimesh], dict]:
    index_path = artifact_root / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    assets = index.get("assets", [])
    if len(assets) != 1:
        raise ValueError(f"expected one asset in {index_path}, got {len(assets)}")
    record = assets[0]
    asset_root = artifact_root / "assets" / record["asset"]
    parts = [load_mesh(asset_root / item["file"]) for item in record["parts"]]
    if not parts:
        raise ValueError(f"CoACD artifact has no parts: {artifact_root}")
    return parts, index


def outward_planes(mesh: trimesh.Trimesh) -> tuple[np.ndarray, np.ndarray]:
    normals = np.asarray(mesh.face_normals, dtype=np.float64).copy()
    origins = np.asarray(mesh.triangles[:, 0], dtype=np.float64)
    center = np.asarray(mesh.vertices, dtype=np.float64).mean(axis=0)
    inward = np.einsum("ij,ij->i", center - origins, normals) > 0.0
    normals[inward] *= -1.0
    offsets = np.einsum("ij,ij->i", origins, normals)
    return normals, offsets


def inside_or_on_convex(
    points: np.ndarray,
    normals: np.ndarray,
    offsets: np.ndarray,
    tolerance: float,
    batch_size: int = 4096,
) -> np.ndarray:
    result = np.zeros(len(points), dtype=bool)
    for start in range(0, len(points), batch_size):
        stop = min(start + batch_size, len(points))
        signed = points[start:stop] @ normals.T - offsets[None, :]
        result[start:stop] = np.max(signed, axis=1) <= tolerance
    return result


def exterior_mesh(parts: list[trimesh.Trimesh], tolerance: float) -> tuple[trimesh.Trimesh, dict]:
    planes = [outward_planes(part) for part in parts]
    exterior_triangles: list[np.ndarray] = []
    removed = 0
    total = 0
    for part_id, part in enumerate(parts):
        triangles = np.asarray(part.triangles, dtype=np.float64)
        centroids = triangles.mean(axis=1)
        internal = np.zeros(len(triangles), dtype=bool)
        for other_id, (normals, offsets) in enumerate(planes):
            if other_id == part_id:
                continue
            pending = np.flatnonzero(~internal)
            if not len(pending):
                break
            internal[pending] = inside_or_on_convex(
                centroids[pending], normals, offsets, tolerance
            )
        exterior_triangles.append(triangles[~internal])
        removed += int(internal.sum())
        total += len(triangles)
    triangles = np.concatenate(exterior_triangles, axis=0)
    if not len(triangles):
        raise ValueError("convex-union exterior filtering removed every triangle")
    vertices = triangles.reshape(-1, 3)
    faces = np.arange(len(vertices), dtype=np.int64).reshape(-1, 3)
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    return mesh, {
        "all_part_faces": total,
        "exterior_faces": int(len(mesh.faces)),
        "internal_or_shared_faces_removed": removed,
        "filter": "face_centroid_inside_or_on_another_convex_part",
        "tolerance": tolerance,
    }


def deterministic_points(
    mesh: trimesh.Trimesh,
    surface_samples: int,
    vertex_samples: int,
    seed: int,
) -> np.ndarray:
    sampled, _ = trimesh.sample.sample_surface(mesh, surface_samples, seed=seed)
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    if len(vertices) > vertex_samples:
        indices = np.linspace(0, len(vertices) - 1, vertex_samples, dtype=np.int64)
        vertices = vertices[indices]
    return np.concatenate((np.asarray(sampled, dtype=np.float64), vertices), axis=0)


def directed_distances(target: trimesh.Trimesh, points: np.ndarray) -> np.ndarray:
    try:
        _, distances, _ = trimesh.proximity.closest_point(target, points)
    except ModuleNotFoundError as exc:
        if exc.name == "rtree":
            raise RuntimeError(
                "surface Hausdorff requires rtree; install requirements-assets.txt"
            ) from exc
        raise
    distances = np.asarray(distances, dtype=np.float64)
    if len(distances) != len(points) or not np.isfinite(distances).all():
        raise RuntimeError("nearest-surface query returned invalid distances")
    return distances


def summarize_distances(distances: np.ndarray) -> dict:
    return {
        "max": float(np.max(distances)),
        "p99": float(np.quantile(distances, 0.99)),
        "p95": float(np.quantile(distances, 0.95)),
        "mean": float(np.mean(distances)),
    }


def measure_surface_hausdorff(
    source_path: Path,
    artifact_root: Path,
    *,
    scale: tuple[float, float, float],
    surface_samples: int = 20_000,
    vertex_samples: int = 10_000,
    seed: int = 0,
) -> dict:
    if surface_samples < 100 or vertex_samples < 1 or seed < 0:
        raise ValueError("invalid Hausdorff sampling parameters")
    source_path = source_path.expanduser().resolve()
    artifact_root = artifact_root.expanduser().resolve()
    source = load_source(source_path, scale)
    parts, index = load_parts(artifact_root)
    diagonal = float(np.linalg.norm(np.asarray(source.extents, dtype=np.float64)))
    if not np.isfinite(diagonal) or diagonal <= 0.0:
        raise ValueError(f"invalid source bbox diagonal: {diagonal}")
    tolerance = max(diagonal * 1e-8, 1e-12)
    candidate, exterior = exterior_mesh(parts, tolerance)

    source_points = deterministic_points(
        source, surface_samples, vertex_samples, seed
    )
    candidate_points = deterministic_points(
        candidate, surface_samples, vertex_samples, seed + 1
    )
    source_to_candidate = directed_distances(candidate, source_points)
    candidate_to_source = directed_distances(source, candidate_points)
    forward = summarize_distances(source_to_candidate)
    reverse = summarize_distances(candidate_to_source)
    symmetric = max(forward["max"], reverse["max"])
    return {
        "format_version": 1,
        "algorithm": ALGORITHM,
        "semantics": (
            "maximum of deterministic surface samples to exact nearest target "
            "triangle in both directions; a sampled estimate of continuous Hausdorff"
        ),
        "source": str(source_path),
        "source_sha256": sha256_file(source_path),
        "artifact": str(artifact_root),
        "artifact_index_sha256": sha256_file(artifact_root / "index.json"),
        "scale": list(scale),
        "seed": seed,
        "surface_samples_per_direction": surface_samples,
        "vertex_sample_cap_per_direction": vertex_samples,
        "source_query_points": int(len(source_points)),
        "candidate_query_points": int(len(candidate_points)),
        "source_bbox_diagonal": diagonal,
        "source_to_candidate": forward,
        "candidate_to_source": reverse,
        "sampled_symmetric_hausdorff": symmetric,
        "sampled_symmetric_hausdorff_normalized": symmetric / diagonal,
        "sampled_symmetric_hausdorff_mm": symmetric * 1000.0,
        "candidate_exterior": exterior,
        "coacd_part_count": len(parts),
        "coacd_index_format_version": index.get("schema_version"),
    }
