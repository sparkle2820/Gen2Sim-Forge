#!/usr/bin/env python3
"""F0 D 节：纵向 CPU 版基准——`grasp_harness.sweep()` 的完整 18 位姿。

本文件只调用 `grasp_harness`，不复制任何代码；输出列与 `probe_batch.py` 对齐，
方便逐位姿对照。
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "vendored"))

import grasp_harness as GH  # noqa: E402
import probe_batch as PB  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--derived-root", default="<relay>/embodied-data/derived/ycb")
    ap.add_argument("--assets", nargs="+", required=True)
    ap.add_argument("--condim", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = []
    for spec in args.assets:
        parts = spec.split(":")
        asset = PB.load_asset(args.derived_root, parts[0], parts[1],
                              parts[2] if len(parts) > 2 else None)
        t0 = time.perf_counter()
        result = GH.sweep(asset["visual"], asset["hulls"], asset["mesh"],
                          asset["inertial"], args.condim)
        wall = time.perf_counter() - t0
        print(json.dumps({"asset": asset["asset"], "wall_s": round(wall, 2),
                          "poses_passed": result["poses_passed"],
                          "negatives": {k: v["verdict"]
                                        for k, v in result["negatives"].items()},
                          "non_discriminating": result["non_discriminating_negatives"]},
                         ensure_ascii=False), flush=True)
        for p in result["poses"]:
            m = p.get("measured", {})
            rows.append({
                "asset": asset["asset"], "version": asset["version"],
                "n_hulls": asset["n_hulls"], "condim": args.condim,
                "pose_id": f"az{p['azimuth_deg']:g}_h{p['height_fraction']:g}",
                "azimuth": p["azimuth_deg"], "height_fraction": p["height_fraction"],
                "outcome": p["verdict"],
                "lift_height_m": m.get("object_rise_m"),
                "hand_lift_m": m.get("hand_lift_m"),
                "slip_m": m.get("slip_m"),
                "penetration_m": m.get("penetration_m"),
                "contacts_at_close": p.get("contacts_at_close"),
                "contacts_at_end": p.get("contacts_at_end"),
                "dropped_after_grip": p.get("dropped_after_grip"),
                "width_m": p.get("width_m"), "close_x_m": p.get("close_x_m"),
                "steps": sum((GH.SETTLE, GH.CLOSE, GH.LIFT, GH.HOLD)),
                "engine": "cpu_mujoco", "reason": p.get("reason", ""),
            })
        # 负对照也留档（sweep 的一部分，不参与逐位姿对照）
        for variant, r in result["negatives"].items():
            rows.append({
                "asset": asset["asset"], "version": asset["version"],
                "n_hulls": asset["n_hulls"], "condim": args.condim,
                "pose_id": f"negative_{variant}", "azimuth": r.get("azimuth_deg"),
                "height_fraction": r.get("height_fraction"),
                "outcome": r["verdict"],
                "lift_height_m": r.get("measured", {}).get("object_rise_m"),
                "hand_lift_m": r.get("measured", {}).get("hand_lift_m"),
                "slip_m": r.get("measured", {}).get("slip_m"),
                "penetration_m": r.get("measured", {}).get("penetration_m"),
                "contacts_at_close": r.get("contacts_at_close"),
                "contacts_at_end": r.get("contacts_at_end"),
                "dropped_after_grip": r.get("dropped_after_grip"),
                "width_m": r.get("width_m"), "close_x_m": r.get("close_x_m"),
                "steps": sum((GH.SETTLE, GH.CLOSE, GH.LIFT, GH.HOLD)),
                "engine": "cpu_mujoco", "reason": r.get("reason", ""),
            })
    with open(args.out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
