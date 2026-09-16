#!/usr/bin/env python3
"""H1c-2 surfaces: read compiled MJCF surfaces and remove seam faces by boolean union."""
from __future__ import annotations

import numpy as np
import trimesh


def _apply_geom(mesh: trimesh.Trimesh, data, gid: int) -> trimesh.Trimesh:
    T = np.eye(4)
    T[:3, :3] = np.asarray(data.geom_xmat[gid]).reshape(3, 3)
    T[:3, 3] = np.asarray(data.geom_xpos[gid])
    mesh.apply_transform(T)
    return mesh


def _geom_mesh(model, data, gid: int) -> trimesh.Trimesh:
    import mujoco
    gt = model.geom_type[gid]
    if gt == mujoco.mjtGeom.mjGEOM_MESH:
        mid = int(model.geom_dataid[gid])
        va, vn = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
        fa, fn = int(model.mesh_faceadr[mid]), int(model.mesh_facenum[mid])
        verts = np.asarray(model.mesh_vert[va:va + vn], dtype=float)
        faces = np.asarray(model.mesh_face[fa:fa + fn], dtype=int)
        return _apply_geom(trimesh.Trimesh(vertices=verts, faces=faces, process=False), data, gid)
    size = np.asarray(model.geom_size[gid], dtype=float)
    if gt == mujoco.mjtGeom.mjGEOM_BOX:
        return _apply_geom(trimesh.creation.box(extents=2.0 * size), data, gid)
    if gt == mujoco.mjtGeom.mjGEOM_SPHERE:
        return _apply_geom(trimesh.creation.icosphere(radius=float(size[0])), data, gid)
    if gt == mujoco.mjtGeom.mjGEOM_CAPSULE:
        return _apply_geom(trimesh.creation.capsule(radius=float(size[0]), height=2.0 * float(size[1])),
                           data, gid)
    if gt == mujoco.mjtGeom.mjGEOM_CYLINDER:
        return _apply_geom(trimesh.creation.cylinder(radius=float(size[0]), height=2.0 * float(size[1])),
                           data, gid)
    raise ValueError(f"unsupported non-mesh geom type {int(gt)} at geom {gid}")


def surfaces_from_mjcf(xml_path, visual_groups=(1,), collision_groups=(0,)):
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    visual_parts, collision_parts = [], []
    nonmesh_collision = 0
    for gid in range(m.ngeom):
        group = int(m.geom_group[gid])
        if group in visual_groups:
            visual_parts.append(_geom_mesh(m, d, gid))
        elif group in collision_groups:
            mesh = _geom_mesh(m, d, gid)
            collision_parts.append(mesh)
            if m.geom_type[gid] != mujoco.mjtGeom.mjGEOM_MESH:
                nonmesh_collision += 1
    visual = trimesh.util.concatenate(visual_parts) if visual_parts else trimesh.Trimesh()
    return {
        "visual": visual,
        "parts": collision_parts,
        "visual_bbox_mm": np.asarray(visual.extents, dtype=float) * 1000.0,
        "collision_bbox_mm": np.asarray(trimesh.util.concatenate(collision_parts).extents, dtype=float) * 1000.0,
        "nonmesh_collision": nonmesh_collision,
    }


def union_exterior(parts, tol_frac=1e-4):
    import manifold3d
    try:
        manifolds = []
        for part in parts:
            m = manifold3d.Manifold(manifold3d.Mesh(
                vert_properties=np.asarray(part.vertices, dtype=np.float32),
                tri_verts=np.asarray(part.faces, dtype=np.uint32)))
            manifolds.append(m)
        if hasattr(manifold3d.Manifold, "batch_boolean"):
            out = manifold3d.Manifold.batch_boolean(manifolds, manifold3d.OpType.Add)
        else:
            out = manifolds[0]
            for m in manifolds[1:]:
                out = out + m
        raw = out.to_mesh()
        mesh = trimesh.Trimesh(vertices=np.asarray(raw.vert_properties)[:, :3],
                               faces=np.asarray(raw.tri_verts), process=False)
        return mesh, "union", 0
    except Exception:
        return None, "tolerance_fallback", len(parts)


def _quantiles(values):
    values = np.asarray(values, dtype=float)
    return {"p50_mm": float(np.percentile(values, 50) * 1000),
            "p95_mm": float(np.percentile(values, 95) * 1000),
            "max_mm": float(np.max(values) * 1000)}


def _tolerance_filtered(parts, samples, source, tau):
    keep = np.ones(len(samples), dtype=bool)
    for i, part in enumerate(parts):
        mask = source != i
        if not np.any(mask):
            continue
        pts = samples[mask]
        _, dist, _ = trimesh.proximity.closest_point(part, pts)
        inside = part.contains(pts)
        reject = inside | (dist <= tau)
        if np.any(reject):
            idx = np.flatnonzero(mask)[reject]
            keep[idx] = False
    return samples[keep]


def surface_distance_v2(visual, parts, n=20000, seed=0, tol_frac=1e-4):
    diag = float(np.linalg.norm(visual.extents))
    vpts, _ = trimesh.sample.sample_surface(visual, n, seed=seed)
    v2c = np.full(len(vpts), np.inf, dtype=float)
    for p in parts:
        _, dist, _ = trimesh.proximity.closest_point(p, vpts)
        v2c = np.minimum(v2c, dist)
    union, method, failed = union_exterior(parts, tol_frac)
    if union is not None:
        cpts, _ = trimesh.sample.sample_surface(union, n, seed=seed)
    else:
        areas = np.asarray([max(float(p.area), 0.0) for p in parts])
        weights = areas / areas.sum()
        counts = np.maximum(np.floor(weights * n).astype(int), 1)
        samples, source = [], []
        for i, (p, count) in enumerate(zip(parts, counts)):
            pts, _ = trimesh.sample.sample_surface(p, int(count), seed=seed + i)
            samples.append(pts); source.append(np.full(len(pts), i, dtype=int))
        samples = np.vstack(samples); source = np.concatenate(source)
        cpts = _tolerance_filtered(parts, samples, source, tol_frac * diag)
    _, c2v, _ = trimesh.proximity.closest_point(visual, cpts)
    v2c_q = _quantiles(v2c)
    c2v_q = _quantiles(c2v)
    return {
        "method": method,
        "failed_parts": failed,
        "parts": len(parts),
        "v2c_p50_mm": v2c_q["p50_mm"], "v2c_p95_mm": v2c_q["p95_mm"],
        "v2c_max_mm": v2c_q["max_mm"],
        "c2v_p50_mm": c2v_q["p50_mm"], "c2v_p95_mm": c2v_q["p95_mm"],
        "c2v_max_mm": c2v_q["max_mm"],
        "bilateral_p95_mm": max(v2c_q["p95_mm"], c2v_q["p95_mm"]),
        "bilateral_p95_normalized": max(v2c_q["p95_mm"], c2v_q["p95_mm"]) / (diag * 1000),
        "visual_bbox_mm": (np.asarray(visual.extents) * 1000).tolist(),
        "collision_bbox_mm": (np.asarray(trimesh.util.concatenate(parts).extents) * 1000).tolist(),
    }
