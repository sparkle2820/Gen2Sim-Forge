"""Are the collision hulls wider than the visual mesh they approximate?

The wide_gap negative kept passing for A07 after three harness fixes.  The gap
is computed from the VISUAL mesh; the fingers collide with the HULLS.  A convex
decomposition of a curved shell bulges outward between its sample points, so the
collider can be wider than the surface it stands for -- which would mean the gap
is only "clear" of the thing the camera sees, not of the thing the hand hits.

That is a physics/appearance mismatch, not a harness detail, so it is measured
rather than worked around.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline")
sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline/assets")
import _modpath  # noqa: F401
_modpath.setup()
from asset_package import load_package  # noqa: E402

PKG = Path("/root/asset_packages")
print("%-6s %8s %12s %12s %12s %9s" % (
    "asset", "h-frac", "mesh width", "hull width", "excess", "excess %"))
out = {}
for asset in ("A01", "A04", "A07"):
    root = PKG / asset
    m = load_package(root / "package.json", expected_asset_id=asset)
    vis = Path(m["physics"]["canonical_mesh"]["path"])
    mesh = trimesh.load(vis, process=False, force="mesh")
    hulls = [trimesh.load(Path(h["path"]), process=False, force="mesh")
             for h in m["physics"]["collision_hulls"]]
    lo, hi = mesh.bounds
    height_z = float(hi[2] - lo[2])
    fh = max(height_z * 0.2, 0.008)
    rows = []
    for hf in (0.3, 0.5, 0.7):
        grasp_z = max(0.002 + height_z * hf, fh + 0.003)
        z_mesh = grasp_z - (-float(lo[2]) + 0.002)
        worst = None
        for az in (0.0, 30.0, 60.0, 90.0, 120.0, 150.0):
            u = np.array([math.cos(math.radians(az)), math.sin(math.radians(az)), 0.0])

            def extent(vertices):
                sel = np.abs(vertices[:, 2] - z_mesh) <= fh
                pts = vertices[sel] if sel.sum() >= 8 else vertices
                proj = pts @ u
                return float(proj.max() - proj.min())

            mw = extent(mesh.vertices)
            hw = max(extent(h.vertices) for h in hulls)
            allv = np.vstack([h.vertices for h in hulls])
            hw = max(hw, extent(allv))
            if worst is None or (hw - mw) > worst[2]:
                worst = (az, mw, hw - mw, hw)
        az, mw, excess, hw = worst
        rows.append({"height_fraction": hf, "azimuth_deg": az,
                     "mesh_width_m": mw, "hull_width_m": hw,
                     "excess_m": excess,
                     "excess_pct": 100.0 * excess / mw if mw > 0 else float("nan")})
        print("%-6s %8.1f %12.4f %12.4f %12.4f %8.1f%%" % (
            asset, hf, mw, hw, excess, rows[-1]["excess_pct"]))
    out[asset] = rows
Path("/root/grasp_acceptance/hull_vs_mesh_width.json").write_text(
    json.dumps(out, indent=2))
print("\nexcess = how much wider the COLLIDER is than the surface, at the worst")
print("azimuth for each height.  The grip gap was computed from the mesh, so an")
print("excess above ~0.02 m explains a 'clear' gap still touching the hulls.")
