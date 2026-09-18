#!/usr/bin/env python3
"""H1b-3 D: where does 048_hammer's collision AABB exceed its visual AABB?"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO = Path("<lxc>/cwmj-horizontal")
sys.path.insert(0, str(REPO / "results" / "horizontal"
                      / "h1c2-20260916T133438Z-6154469-distance-metric-fix"))
sys.path.insert(0, str(REPO / "results" / "horizontal"
                      / "h1c1-20260916T130518Z-28d5e5a-thin-wall-metrics"))

import numpy as np          # noqa: E402
import trimesh              # noqa: E402
import mjcf_surfaces as MS  # noqa: E402

AXES = ("x", "y", "z")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mjcf", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    surf = MS.surfaces_from_mjcf(Path(args.mjcf))
    visual, parts = surf["visual"], surf["parts"]
    vlo, vhi = np.asarray(visual.bounds[0]), np.asarray(visual.bounds[1])

    rows, totals = [], np.zeros(3)
    for i, part in enumerate(parts):
        plo, phi = np.asarray(part.bounds[0]), np.asarray(part.bounds[1])
        low = np.maximum(vlo - plo, 0.0)
        high = np.maximum(phi - vhi, 0.0)
        excess = low + high
        totals += excess
        rows.append({
            "part": i,
            "volume_mm3": float(part.volume) * 1e9,
            "excess_x_mm": excess[0] * 1000,
            "excess_y_mm": excess[1] * 1000,
            "excess_z_mm": excess[2] * 1000,
            "excess_total_mm": float(excess.sum()) * 1000,
            "axis": AXES[int(np.argmax(excess))] if excess.max() > 0 else "",
            "direction": ("-" if low.max() > high.max() else "+") if excess.max() > 0 else "",
            "visual_bbox_mm": ((vhi - vlo) * 1000).tolist(),
            "collision_bbox_mm": ((phi - plo) * 1000).tolist(),
        })

    with (out / "hammer_parts.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    worst = max(rows, key=lambda r: r["excess_total_mm"])
    total_excess = float(sum(r["excess_total_mm"] for r in rows))
    axis_totals = {AXES[i]: float(totals[i]) * 1000 for i in range(3)}
    v_total = float(np.linalg.norm(vhi - vlo)) * 1000
    c_all = trimesh.util.concatenate(parts)
    c_total = float(np.linalg.norm(np.asarray(c_all.bounds[1])
                                   - np.asarray(c_all.bounds[0]))) * 1000
    diag = {
        "mjcf": str(args.mjcf),
        "parts": len(parts),
        "visual_bbox_mm": ((vhi - vlo) * 1000).tolist(),
        "collision_bbox_mm": ((np.asarray(c_all.bounds[1])
                               - np.asarray(c_all.bounds[0])) * 1000).tolist(),
        "axis_absdiff_mm": (np.abs(np.asarray(c_all.bounds[1])
                                   - np.asarray(c_all.bounds[0]) - (vhi - vlo))
                            * 1000).tolist(),
        "excess_by_axis_mm": axis_totals,
        "excess_total_mm": total_excess,
        "worst_part": worst,
        "worst_share": worst["excess_total_mm"] / total_excess if total_excess else None,
        "D-H1": bool(total_excess > 0 and
                     max(axis_totals.values()) > 0.5 * total_excess),
        "D-H2": bool(total_excess > 0 and worst["excess_total_mm"] >= 0.5 * total_excess),
    }
    (out / "hammer_bbox.json").write_text(json.dumps(diag, indent=2, ensure_ascii=False))
    print(json.dumps(diag, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
