#!/usr/bin/env python3
"""F0 D1：难度扫描——成功率对方位角 / 对高度分数，给出 F1 的候选位姿区间。"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--out-png", required=True)
    ap.add_argument("--low", type=float, default=0.20)
    ap.add_argument("--high", type=float, default=0.80)
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.runs)))
    by_cell, by_az, by_hf, by_asset = (defaultdict(lambda: [0, 0]) for _ in range(4))
    for r in rows:
        az, hf = float(r["azimuth"]), float(r["height_fraction"])
        ok = r["outcome"] == "PASS"
        for key, store in (((az, hf), by_cell), (az, by_az), (hf, by_hf),
                           (r["asset"], by_asset)):
            store[key][1] += 1
            store[key][0] += int(ok)

    out = []
    for (az, hf), (ok, n) in sorted(by_cell.items()):
        out.append({"kind": "cell", "azimuth": az, "height_fraction": hf,
                    "asset": "*", "pass": ok, "n": n, "rate": round(ok / n, 4)})
    for az, (ok, n) in sorted(by_az.items()):
        out.append({"kind": "azimuth", "azimuth": az, "height_fraction": None,
                    "asset": "*", "pass": ok, "n": n, "rate": round(ok / n, 4)})
    for hf, (ok, n) in sorted(by_hf.items()):
        out.append({"kind": "height", "azimuth": None, "height_fraction": hf,
                    "asset": "*", "pass": ok, "n": n, "rate": round(ok / n, 4)})
    for asset, (ok, n) in sorted(by_asset.items()):
        out.append({"kind": "asset", "azimuth": None, "height_fraction": None,
                    "asset": asset, "pass": ok, "n": n, "rate": round(ok / n, 4)})
    with open(args.out_csv, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
        writer.writeheader()
        writer.writerows(out)

    azs = sorted(by_az)
    cells = sorted({(float(r["azimuth"]), float(r["height_fraction"])) for r in rows})
    hfs = sorted({c[1] for c in cells})
    grid = {(float(r["azimuth"]), float(r["height_fraction"])): (r["outcome"] == "PASS")
            for r in rows}

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    axes[0].bar([str(int(a)) for a in azs], [by_az[a][0] / by_az[a][1] for a in azs],
                color="#4c78a8")
    axes[0].axhspan(args.low, args.high, color="#54a24b", alpha=0.15)
    axes[0].set_ylim(0, 1.05); axes[0].set_xlabel("azimuth deg")
    axes[0].set_ylabel("success rate"); axes[0].set_title("by azimuth (all assets)")
    axes[1].bar([str(h) for h in hfs], [by_hf[h][0] / by_hf[h][1] for h in hfs],
                color="#f58518")
    axes[1].axhspan(args.low, args.high, color="#54a24b", alpha=0.15)
    axes[1].set_ylim(0, 1.05); axes[1].set_xlabel("height fraction")
    axes[1].set_title("by height fraction (all assets)")
    matrix = [[sum(1 for r in rows if float(r["azimuth"]) == a
                   and float(r["height_fraction"]) == h and r["outcome"] == "PASS") /
               max(1, sum(1 for r in rows if float(r["azimuth"]) == a
                          and float(r["height_fraction"]) == h))
               for a in azs] for h in hfs]
    im = axes[2].imshow(matrix, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
    axes[2].set_xticks(range(len(azs)), [str(int(a)) for a in azs], fontsize=6)
    axes[2].set_yticks(range(len(hfs)), [str(h) for h in hfs])
    axes[2].set_xlabel("azimuth deg"); axes[2].set_ylabel("height fraction")
    axes[2].set_title("cell success rate")
    fig.colorbar(im, ax=axes[2], fraction=0.046)
    fig.tight_layout()
    fig.savefig(args.out_png, dpi=140)

    in_band = sorted([a for a in azs if args.low <= by_az[a][0] / by_az[a][1] <= args.high])
    cells_in_band = sorted([c for c in cells
                            if args.low <= sum(1 for r in rows
                                               if float(r["azimuth"]) == c[0]
                                               and float(r["height_fraction"]) == c[1]
                                               and r["outcome"] == "PASS")
                            / max(1, sum(1 for r in rows
                                         if float(r["azimuth"]) == c[0]
                                         and float(r["height_fraction"]) == c[1]))
                            <= args.high])
    summary = {
        "assets": sorted(by_asset),
        "cells": len(cells), "trials": len(rows),
        "overall_rate": round(sum(1 for r in rows if r["outcome"] == "PASS") / len(rows), 4),
        "azimuth_in_band": in_band,
        "cells_in_band": [list(c) for c in cells_in_band],
        "by_asset_rate": {a: round(by_asset[a][0] / by_asset[a][1], 4) for a in sorted(by_asset)},
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
