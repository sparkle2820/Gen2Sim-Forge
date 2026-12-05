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

