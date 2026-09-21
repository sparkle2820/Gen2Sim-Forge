#!/usr/bin/env python3
"""F0 D 节：CPU 版与批量版的逐位姿对照（D-H1 / D-H2 / D-H3）。"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter


def load(path, engine=None):
    rows = []
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["pose_id"].startswith("negative_"):
                continue
            if engine and r.get("engine") != engine:
                continue
            for key in ("lift_height_m", "slip_m", "penetration_m", "azimuth",
                        "height_fraction"):
                try:
                    r[key] = float(r[key]) if r[key] not in (None, "", "None") else None
                except ValueError:
                    r[key] = None
            rows.append(r)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", required=True)
    ap.add_argument("--batch", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tol-mm", type=float, default=5.0)
    args = ap.parse_args()

    cpu = {(r["asset"], r["pose_id"]): r for r in load(args.cpu, "cpu_mujoco")}
    batch = {(r["asset"], r["pose_id"]): r for r in load(args.batch)}
    keys = sorted(set(cpu) & set(batch))
    missing = sorted(set(cpu) ^ set(batch))

    rows, per_asset = [], {}
    for key in keys:
        c, b = cpu[key], batch[key]
        agree = c["outcome"] == b["outcome"]
        delta_mm = None
        if c["lift_height_m"] is not None and b["lift_height_m"] is not None:
            delta_mm = abs(c["lift_height_m"] - b["lift_height_m"]) * 1000.0
        rows.append({
            "asset": c["asset"], "pose_id": c["pose_id"],
            "azimuth": c["azimuth"], "height_fraction": c["height_fraction"],
            "cpu_outcome": c["outcome"], "batch_outcome": b["outcome"],
            "agree": agree,
            "cpu_lift_mm": None if c["lift_height_m"] is None else c["lift_height_m"] * 1000,
            "batch_lift_mm": None if b["lift_height_m"] is None else b["lift_height_m"] * 1000,
            "lift_delta_mm": delta_mm,
            "cpu_contacts_at_close": c["contacts_at_close"],
            "batch_contacts_at_close": b["contacts_at_close"],
            "cpu_reason": c.get("reason", ""), "batch_reason": b.get("reason", ""),
            "overflow": b.get("overflow"), "world": b.get("world"),
        })
        agg = per_asset.setdefault(c["asset"], {"agree": 0, "total": 0, "deltas": [],
                                                "pass_cpu": 0, "pass_batch": 0})
        agg["total"] += 1
        agg["agree"] += int(agree)
        agg["pass_cpu"] += int(c["outcome"] == "PASS")
        agg["pass_batch"] += int(b["outcome"] == "PASS")
        if agree and delta_mm is not None:
            agg["deltas"].append(delta_mm)

    with open(args.out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {}
    for asset, agg in per_asset.items():
        deltas = agg["deltas"]
        summary[asset] = {
            "poses": agg["total"], "agree": agg["agree"],
            "agree_ratio": round(agg["agree"] / agg["total"], 4),
            "cpu_pass": agg["pass_cpu"], "batch_pass": agg["pass_batch"],
            "lift_delta_max_mm": round(max(deltas), 4) if deltas else None,
            "lift_delta_mean_mm": round(sum(deltas) / len(deltas), 4) if deltas else None,
            "d_h1_ok": agg["agree"] >= 15,
            "d_h2_ok": bool(deltas) and max(deltas) < args.tol_mm,
        }
    print(json.dumps({"per_asset": summary,
                      "missing_pairs": missing,
                      "overall_agree": sum(a["agree"] for a in per_asset.values()),
                      "overall_poses": sum(a["total"] for a in per_asset.values())},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
