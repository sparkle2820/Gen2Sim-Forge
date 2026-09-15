"""Why is a flat finger on a flat face only touching over 1.9 mm?

A01's hull is convex by construction and has exactly its bounding box's volume,
so the face the fingers pinch is nominally a flat rectangle, and the alignment
probe says the finger meets it within 0.11-1.30 deg. A face-on contact that
narrow is what a slightly DOMED face produces: CoACD builds hulls from a
voxelised point set, and a nominally planar face then becomes many facets that
are not quite coplanar. A convex dome against a plane touches at a point no
matter how well aligned it is, and two point contacts give a flat slab nothing
to resist rotation about the line joining them -- which is the failure A01
shows, starting 30-50 steps into the lift with the grip otherwise intact.

Measured: for the hull facets whose normal is within 10 deg of the grip
direction, the deviation of their vertices from a best-fit plane, and how much
of that lies OUTWARD (the dome). A flat face gives microns; a dome gives enough
to explain the patch.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh

PKG = Path("/root/asset_packages")


def face_report(hull: trimesh.Trimesh, u: np.ndarray, tol_deg=10.0) -> dict | None:
    n = np.asarray(hull.face_normals)
    sel = np.degrees(np.arccos(np.clip(n @ u, -1, 1))) < tol_deg
    if sel.sum() == 0:
        return None
    verts = np.unique(np.asarray(hull.faces)[sel].ravel())
    p = np.asarray(hull.vertices)[verts]
    c = p.mean(axis=0)
    # best-fit plane through the patch
    _, _, vt = np.linalg.svd(p - c)
    nrm = vt[2]
    if np.dot(nrm, u) < 0:
        nrm = -nrm
    d = (p - c) @ nrm
    extent = float(np.linalg.norm(np.ptp(p - np.outer(d, nrm), axis=0)))
    return {"facets": int(sel.sum()), "vertices": int(len(p)),
            "patch_extent_mm": extent * 1000,
            "dome_mm": float(d.max() - d.min()) * 1000,
            "outward_mm": float(d.max()) * 1000,
            "rms_mm": float(np.sqrt((d ** 2).mean())) * 1000}


def main() -> int:
    out = []
    for asset in ("A01", "A04", "A07"):
        pkg = json.loads((PKG / asset / "package.json").read_text())
        hulls = [trimesh.load(h["path"], process=False, force="mesh")
                 for h in pkg["physics"]["collision_hulls"]]
        for name, u in (("+x", np.array([1.0, 0, 0])), ("-x", np.array([-1.0, 0, 0])),
                        ("+y", np.array([0, 1.0, 0]))):
            best = None
            for i, h in enumerate(hulls):
                r = face_report(h, u)
                if r and (best is None or r["patch_extent_mm"] > best[1]["patch_extent_mm"]):
                    best = (i, r)
            if best is None:
                continue
            i, r = best
            print(f"{asset} face{name}  hull{i}  facets={r['facets']:4d} "
                  f"verts={r['vertices']:4d}  nominal patch {r['patch_extent_mm']:6.1f} mm  "
                  f"dome {r['dome_mm']:6.3f} mm  outward {r['outward_mm']:6.3f} mm  "
                  f"rms {r['rms_mm']:6.3f} mm")
            out.append({"asset": asset, "face": name, "hull": i, **r})
    Path("/root/face_flatness.json").write_text(json.dumps(out, indent=1))
    print("\nwrote /root/face_flatness.json")
    print("dome = peak-to-peak deviation from the best-fit plane over the patch")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
