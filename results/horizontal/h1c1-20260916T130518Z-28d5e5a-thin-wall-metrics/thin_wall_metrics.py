#!/usr/bin/env python3
"""Diagnostic metrics for H1c-1: thickness, adaptive containment, surface distance."""
from __future__ import annotations

import numpy as np
import trimesh


def _first_hit(mesh, origins, directions, min_distance):
    locations, index_ray, _ = mesh.ray.intersects_location(
        ray_origins=origins, ray_directions=directions, multiple_hits=True)
    out = np.full(len(origins), np.inf, dtype=float)
    if len(index_ray):
        dist = np.linalg.norm(locations - origins[index_ray], axis=1)
        valid = dist > min_distance
        if np.any(valid):
            np.minimum.at(out, index_ray[valid], dist[valid])
    return out


def local_thickness(mesh, pts, normals):
    """Return thickness along -n (fallback +n), with statistics."""
    diag = float(np.linalg.norm(mesh.extents))
    eps = 1e-5 * diag
    pts = np.asarray(pts, dtype=float)
    normals = np.asarray(normals, dtype=float)
    minus = _first_hit(mesh, pts - normals * eps, -normals, 2 * eps)
    plus = _first_hit(mesh, pts + normals * eps, normals, 2 * eps)
    both = np.isfinite(minus) & np.isfinite(plus)
    only_plus = ~np.isfinite(minus) & np.isfinite(plus)
    only_minus = np.isfinite(minus) & ~np.isfinite(plus)
    thickness = np.full(len(pts), np.nan, dtype=float)
    thickness[both] = np.minimum(minus[both], plus[both])
    thickness[only_plus] = plus[only_plus]
    thickness[only_minus] = minus[only_minus]
    stats = {
        "epsilon_m": eps,
        "only_plus_frac": float(np.mean(only_plus)) if len(pts) else 0.0,
        "only_minus_frac": float(np.mean(only_minus)) if len(pts) else 0.0,
        "nan_frac": float(np.mean(~np.isfinite(thickness))) if len(pts) else 1.0,
    }
    return thickness, stats


def adaptive_containment(mesh, n_probe=2000, seed=0, base_frac=0.01, k=0.5):
    """Containment with a per-point step capped by local wall thickness."""
    pts, face_idx = trimesh.sample.sample_surface(mesh, n_probe, seed=seed)
    normals = np.asarray(mesh.face_normals, dtype=np.float64)[face_idx]
    thickness, stats = local_thickness(mesh, pts, normals)
    diag = float(np.linalg.norm(mesh.extents))
    valid = np.isfinite(thickness)
    excluded = float(np.mean(~valid))
    if not np.any(valid):
        raise ValueError("all probes excluded: no valid local thickness")
    step = np.minimum(base_frac * diag, k * thickness[valid])
    p = np.asarray(pts, dtype=float)[valid]
    n = np.asarray(normals, dtype=float)[valid]
    outward = p + n * step[:, None]
    inward = p - n * step[:, None]
    outward_ok = ~mesh.contains(outward)
    inward_ok = mesh.contains(inward)
    return {
        "outward": float(np.mean(outward_ok)),
        "inward": float(np.mean(inward_ok)),
        "agreement": float((np.count_nonzero(outward_ok) + np.count_nonzero(inward_ok))
                           / (2.0 * len(p))),
        "excluded": excluded,
        "step_p10_mm": float(np.percentile(step, 10) * 1000),
        "step_median_mm": float(np.median(step) * 1000),
        "step_p90_mm": float(np.percentile(step, 90) * 1000),
        "epsilon_m": stats["epsilon_m"],
        "only_plus_frac": stats["only_plus_frac"],
        "only_minus_frac": stats["only_minus_frac"],
        "nan_frac": stats["nan_frac"],
    }


def _q(values):
    values = np.asarray(values, dtype=float)
    return {
        "p50_mm": float(np.percentile(values, 50) * 1000),
        "p95_mm": float(np.percentile(values, 95) * 1000),
        "max_mm": float(np.max(values) * 1000),
    }


def surface_distance(visual_mesh, part_meshes, n=20000, seed=0):
    """Symmetric surface distance without any inside/outside containment gate."""
    diag = float(np.linalg.norm(visual_mesh.extents))
    vpts, _ = trimesh.sample.sample_surface(visual_mesh, n, seed=seed)
    min_vc = np.full(len(vpts), np.inf, dtype=float)
    for part in part_meshes:
        _, dist, _ = trimesh.proximity.closest_point(part, vpts)
        min_vc = np.minimum(min_vc, dist)

    areas = np.asarray([max(float(p.area), 0.0) for p in part_meshes])
    weights = areas / areas.sum() if areas.sum() > 0 else np.full(len(part_meshes), 1.0 / len(part_meshes))
    counts = np.maximum(np.floor(weights * n).astype(int), 1)
    cpts_list, source = [], []
    for i, (part, count) in enumerate(zip(part_meshes, counts)):
        pts, _ = trimesh.sample.sample_surface(part, int(count), seed=seed + i)
        cpts_list.append(pts)
        source.append(np.full(len(pts), i, dtype=int))
    cpts = np.vstack(cpts_list)
    source = np.concatenate(source)
    keep = np.ones(len(cpts), dtype=bool)
    for i, part in enumerate(part_meshes):
        mask = source != i
        if not np.any(mask):
            continue
        inside = part.contains(cpts[mask])
        if np.any(inside):
            indices = np.flatnonzero(mask)[inside]
            keep[indices] = False
    cpts = cpts[keep]
    if len(cpts) == 0:
        raise ValueError("all collision surface samples were inside another part")
    _, min_cv, _ = trimesh.proximity.closest_point(visual_mesh, cpts)
    vis_to_col = _q(min_vc.astype(float))
    col_to_vis = _q(np.asarray(min_cv, dtype=float))
    bilateral_p95 = max(vis_to_col["p95_mm"], col_to_vis["p95_mm"])
    return {
        "visual_to_collision": vis_to_col,
        "collision_to_visual": col_to_vis,
        "bilateral_p95_mm": bilateral_p95,
        "bilateral_p95_normalized": bilateral_p95 / (diag * 1000),
        "kept_collision_samples": int(len(cpts)),
        "diag_mm": diag * 1000,
    }
