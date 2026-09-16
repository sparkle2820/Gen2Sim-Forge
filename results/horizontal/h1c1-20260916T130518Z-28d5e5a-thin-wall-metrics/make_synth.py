#!/usr/bin/env python3
"""Build H1c-1 synthetic thin-shell samples and their collision-part controls."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh


def shell(R: float, thickness: float, closed: bool) -> trimesh.Trimesh:
    theta = np.linspace(0.0, np.pi / 2.0, 96)
    outer = np.column_stack([R * np.cos(theta), -R * np.sin(theta)])
    inner = np.column_stack([(R - thickness) * np.cos(theta[::-1]),
                             -(R - thickness) * np.sin(theta[::-1])])
    if closed:
        profile = np.vstack([outer, inner, outer[:1]])
    else:
        profile = np.vstack([outer, inner[::-1]])
    mesh = trimesh.creation.revolve(profile, sections=96)
    mesh.fix_normals()
    return mesh


def bin_convex_parts(mesh: trimesh.Trimesh, n_azimuth: int = 16,
                     n_height: int = 4, drop_azimuth: tuple[int, ...] = ()) -> list[trimesh.Trimesh]:
    v = np.asarray(mesh.vertices, dtype=float)
    xy = v[:, :2]
    az = np.mod(np.arctan2(xy[:, 1], xy[:, 0]), 2 * np.pi)
    z = v[:, 2]
    az_idx = np.minimum((az / (2 * np.pi) * n_azimuth).astype(int), n_azimuth - 1)
    lo, hi = float(z.min()), float(z.max())
    z_idx = np.minimum(((z - lo) / max(hi - lo, 1e-12) * n_height).astype(int), n_height - 1)
    parts = []
    for a in range(n_azimuth):
        if a in drop_azimuth:
            continue
        for h in range(n_height):
            pts = v[(az_idx == a) & (z_idx == h)]
            if len(pts) < 4:
                continue
            hull = trimesh.convex.convex_hull(pts)
            if len(hull.faces) >= 4 and hull.is_convex:
                parts.append(hull)
    return parts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", required=True)
    ap.add_argument("--parts", required=True)
    args = ap.parse_args()
    synth = Path(args.synth); parts_root = Path(args.parts)
    synth.mkdir(parents=True, exist_ok=True); parts_root.mkdir(parents=True, exist_ok=True)
    manifest = {"samples": [], "parts": []}
    samples = {
        "shell_1mm": (shell(0.06, 0.001, True), {"outer_radius_m": 0.06, "thickness_m": 0.001, "closed": True}),
        "shell_3mm": (shell(0.06, 0.003, True), {"outer_radius_m": 0.06, "thickness_m": 0.003, "closed": True}),
        "shell_1mm_open": (shell(0.06, 0.001, False), {"outer_radius_m": 0.06, "thickness_m": 0.001, "closed": False}),
        "solid_box": (trimesh.creation.box(extents=(0.06, 0.04, 0.10)), {"extents_m": [0.06, 0.04, 0.10]}),
    }
    for name, (mesh, truth) in samples.items():
        path = synth / f"{name}.obj"
        mesh.export(path)
        checked = trimesh.load(path, force="mesh", process=True)
        rec = {"name": name, "path": str(path), "truth": truth,
               "watertight": bool(checked.is_watertight),
               "vertices": int(len(checked.vertices)), "faces": int(len(checked.faces))}
        manifest["samples"].append(rec)
        print(name, "watertight", rec["watertight"], "faces", rec["faces"])
    base = samples["shell_1mm"][0]
    controls = {
        "good": bin_convex_parts(base),
        "filled": [trimesh.convex.convex_hull(base.vertices)],
        "missing": bin_convex_parts(base, drop_azimuth=(0, 1, 2, 3)),
    }
    for name, plist in controls.items():
        target = parts_root / name
        target.mkdir(parents=True, exist_ok=True)
        for i, part in enumerate(plist):
            part.export(target / f"part_{i:03d}.obj")
        all_convex = all(p.is_convex for p in plist)
        manifest["parts"].append({"name": name, "count": len(plist), "all_convex": bool(all_convex),
                                  "path": str(target)})
        print("parts", name, len(plist), "all_convex", all_convex)
    (synth / "synth_manifest.json").write_text(json.dumps(manifest, indent=2))
    print("wrote", synth / "synth_manifest.json")


if __name__ == "__main__":
    main()
