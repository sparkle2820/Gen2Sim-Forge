#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""工厂口径图：单件耗时构成 / 件·小时 vs 批量 / 三层失败率漏斗。
标签 ASCII，避免箱子上缺 CJK 字体。
"""
import json, os, statistics as st
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = "/home/admin/repos/ConvexWarp-MJ/results/gen2sim2real_s1/w5g-20260920T170000Z-b2950ff-swap-machinery/data"
def j(n): return json.load(open(os.path.join(D, n), encoding="utf-8"))
shape = j("m1_ledger_18objects.json"); paint = j("m1_paint_ledger.json")
SH = st.median([x["sec"] for x in shape]); PT = st.median([x["seconds"] for x in paint["items"]])
LOAD = paint["load_seconds"]; CO = 900.0 / 18

fig = plt.figure(figsize=(15.2, 5.4), dpi=170)
gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 1.0, 1.25], wspace=0.34)

# A 单件耗时构成
ax = fig.add_subplot(gs[0])
cases = [("k=1, N=18", 1, 18), ("k=1, N=1000", 1, 1000),
         ("k=3, N=18", 3, 18), ("k=3, N=1000", 3, 1000)]
parts = [("shape (GPU)", "#3d6fb4"), ("paint (GPU)", "#e0913a"),
         ("paint weights, amortized", "#9aa7b8"), ("CoACD (CPU, overlaps)", "#6aa66a")]
y = np.arange(len(cases))[::-1]
left = np.zeros(len(cases))
vals = np.array([[SH * k, PT, LOAD / N, CO] for _, k, N in cases])
for c in range(4):
    ax.barh(y, vals[:, c], left=left, color=parts[c][1], height=0.6,
            label=parts[c][0], edgecolor="white", lw=0.7)
    left += vals[:, c]
for i, (lab, k, N) in enumerate(cases):
    gpu = vals[i, :3].sum()
    ax.text(left[i] + 8, y[i], f"{3600/gpu:.1f}/h", va="center", fontsize=9, weight="bold")
ax.set_yticks(y); ax.set_yticklabels([c[0] for c in cases], fontsize=9.5)
ax.set_xlabel("seconds per asset", fontsize=9.5)
ax.set_title("Per-asset cost by stage\n(throughput set by the GPU stages)", fontsize=10.5)
ax.legend(fontsize=7.7, loc="lower right", framealpha=0.95)
ax.set_xlim(0, 470); ax.grid(alpha=0.22, axis="x")

# B 件/小时 vs 批量
ax2 = fig.add_subplot(gs[1])
Ns = np.logspace(0.7, 3.2, 60)
for k, col, ls in ((1, "#3d6fb4", "-"), (3, "#b4443d", "-")):
    g = SH * k + PT + LOAD / Ns
    ax2.plot(Ns, 3600 / g, ls, color=col, lw=2.1, label=f"k={k} seed/asset, 1 GPU")
    ax2.plot(Ns, 7200 / g, "--", color=col, lw=1.4, alpha=0.65, label=f"k={k}, 2 GPU")
ax2.axvline(18, color="#666", ls=":", lw=1.4)
ax2.text(19, 3.0, "N=18\n(this round)", fontsize=8, color="#444")
ax2.set_xscale("log"); ax2.set_xlabel("batch size N (weight load amortized)", fontsize=9.5)
ax2.set_ylabel("assets / hour", fontsize=9.5)
ax2.set_title("Throughput vs batch size", fontsize=10.5)
ax2.legend(fontsize=7.6, loc="upper left"); ax2.grid(alpha=0.22)

# C 三层失败率
ax3 = fig.add_subplot(gs[2])
labels = ["boundary edges == 0\n(54 seeds)",
          "watertight AND euler==2\n(54 seeds)",
          "at least 1 clean seed\nof 3 (18 objects)",
          "settle gate, factory\ncolliders (18 objects)",
          "settle gate after\nre-routing (18 objects)",
          "POLICY: colliders only\n(30 episodes)",
          "POLICY: full generated\nasset (30 episodes)"]
vals3 = [100.0, 13/54*100, 8/18*100, 14/18*100, 100.0, 66.7, 36.7]
cols3 = ["#6aa66a", "#c9443a", "#c9443a", "#e0913a", "#6aa66a", "#8d3a8d", "#8d3a8d"]
y3 = np.arange(len(labels))[::-1]
ax3.barh(y3, vals3, color=cols3, height=0.62)
for i, v in enumerate(vals3):
    ax3.text(v + 1.5, y3[i], f"{v:.1f}%", va="center", fontsize=8.8, weight="bold")
ax3.axvline(96.7, color="#111", ls="--", lw=1.4)
ax3.text(95.4, -0.72, "baseline policy 96.7%", fontsize=7.8, ha="right", color="#111")
ax3.set_yticks(y3); ax3.set_yticklabels(labels, fontsize=8.0)
ax3.set_xlim(0, 118); ax3.set_xlabel("pass rate (%)", fontsize=9.5)
ax3.set_title("Three layers of 'failure rate' -- only the\nbottom two are the delivered cost", fontsize=10.5)
ax3.grid(alpha=0.22, axis="x")

fig.suptitle("Asset factory scorecard: throughput and cost are NOT the bottleneck -- "
             "the downstream policy cost is", fontsize=12.4, y=1.035)
out = "/root/fig_factory_scorecard.png"
fig.savefig(out, bbox_inches="tight", facecolor="white")
print("写出", out, os.path.getsize(out)//1024, "KB")
