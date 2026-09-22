#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""净空 vs 块数曲线。直接解析 cap_sweep.log（JSON 要整件跑完才写）。

结论先说：到 C2 用的 cap=42 已经回到（甚至略高于）原件，
所以净空解释不了 C2 的 −30 pp，只解释 C11（cap=5）的额外损伤。
"""
import re, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HDR = re.compile(r"^=== (\S+) ===\s+原件净空半径\s+([\d.]+) mm")
ROW = re.compile(r"^\s+(.+?)\s+thr=([\d.]+) cap=\s*(\d+) →\s*(\d+) 块\s+净空半径\s+([\d.]+) mm")
data, cur = {}, None
for line in open("/root/cap_sweep.log", errors="replace"):
    m = HDR.match(line)
    if m:
        cur = m.group(1); data[cur] = dict(orig=float(m.group(2)), rows=[]); continue
    m = ROW.match(line)
    if m and cur:
        data[cur]["rows"].append(dict(tag=m.group(1).strip(), cap=int(m.group(3)),
                                      hulls=int(m.group(4)), mm=float(m.group(5))))
data = {k: v for k, v in data.items() if v["rows"]}
print("解析到:", {k: len(v["rows"]) for k, v in data.items()})

LAB = {5: "C11\ncap 5", 10: "cap 10", 20: "cap 20",
       42: "C2 (factory)\ncap 42", 80: "cap 80", 150: "thin_wall\n0.01 / 150"}
n = len(data)
fig, axes = plt.subplots(1, max(1, n), figsize=(7.0*max(1, n), 5.0), dpi=170, squeeze=False)
axes = axes[0]
for ax, name in zip(axes, data):
    d = data[name]; orig = d["orig"]; rows = sorted(d["rows"], key=lambda r: r["hulls"])
    x = [r["hulls"] for r in rows]; y = [r["mm"] for r in rows]
    ax.axhline(orig, color="#111", ls="--", lw=1.6, zorder=1)
    ax.plot(x, y, "-", color="#3d6fb4", lw=2.2, zorder=2)
    for j, r in enumerate(rows):
        pct = 100*(r["mm"]-orig)/orig
        col = "#c9443a" if pct < -10 else ("#3f7f4c" if pct > -2 else "#c9743a")
        ax.plot([r["hulls"]], [r["mm"]], "o", color=col, ms=8, zorder=4)
        below = pct > -3                       # 已达标的点把标签放下方，避开基准线
        ax.annotate(f"{LAB.get(r['cap'], 'cap '+str(r['cap']))}\n{r['mm']:.1f} mm  {pct:+.1f}%",
                    (r["hulls"], r["mm"]), textcoords="offset points",
                    xytext=(0, -42 if below else 12), fontsize=8.2, color=col,
                    ha="center", zorder=5)
    ax.set_xscale("log"); ax.set_xlim(3.2, max(x)*3.2)
    ax.text(3.45, orig, f"hand-authored original {orig:.1f} mm",
            fontsize=8.8, ha="left", va="bottom", zorder=6)
    ax.set_xlabel("number of convex hulls  (log scale)", fontsize=9.6)
    ax.set_ylabel("usable interior clearance radius (mm)", fontsize=9.6)
    ax.set_title(f"{name}   (CoACD on the visual mesh, several profiles)", fontsize=11.2)
    ax.grid(alpha=0.25)
    lo, hi = min(min(y), orig), max(max(y), orig)
    ax.set_ylim(lo-(hi-lo)*0.42, hi+(hi-lo)*0.26)
fig.suptitle("Interior clearance recovers with hull count — and is already full at C2's cap = 42.\n"
             "So clearance explains C11's extra damage, NOT C2's −30 pp collider cost.",
             fontsize=12.4, y=1.10)
fig.tight_layout()
out = "/root/fig_cap_sweep.png"
fig.savefig(out, bbox_inches="tight", facecolor="white")
print("写出", out, os.path.getsize(out)//1024, "KB")
