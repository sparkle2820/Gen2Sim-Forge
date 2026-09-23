#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""剂量-反应 v2：仅碰撞体 vs 全量生成件两条线。

结论先说：两条都按件累积（(1-q)^k 成立），但全量件的 q 是碰撞体的 ~4 倍，
所以「换少数件就没事」只对仅碰撞体成立。
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

M = json.load(open("/root/paired_matrix.json"))
SUB = json.load(open("/root/dose_subsets.json"))
DQ = json.load(open("/root/d2a_q.json"))
Q3 = json.load(open("/root/d3a_q.json"))
kA = np.array(SUB["k_D2a"]); kF = np.array(SUB["k_full"]); B = M["baseline"]

fig = plt.figure(figsize=(15.0, 5.4), dpi=170)
gs = fig.add_gridspec(1, 3, width_ratios=[1.18, 1.18, 0.92], wspace=0.32)

ks = np.linspace(0, 9, 200)
PANELS = [
    ("colliders only", DQ["C2"], [("baseline", np.zeros(10), "#111111", "o", "baseline (k=0)"),
                                  ("D2a", kA, "#c9743a", "s", "D2a  6 of 18"),
                                  ("C2",  kF, "#c9443a", "^", "C2  all 18")], "#3d6fb4"),
    ("full generated asset", Q3["C6"], [("baseline", np.zeros(10), "#111111", "o", "baseline (k=0)"),
                                        ("D3a", kA, "#8d5aa8", "s", "D3a  6 of 18"),
                                        ("C6",  kF, "#6b2d8d", "^", "C6  all 18")], "#6b2d8d"),
]
rng = np.random.default_rng(1)
for col, (title, qq, series, curve_col) in enumerate(PANELS):
    ax = fig.add_subplot(gs[col])
    q, lo, hi = qq[0], qq[1], qq[2]
    ax.plot(ks, (1-q)**ks*100, "-", color=curve_col, lw=2.2, label=f"$(1-q)^k$,  q={q:.3f}")
    ax.fill_between(ks, (1-hi)**ks*100, (1-lo)**ks*100, color=curve_col, alpha=0.14)
    for cond, kv, c, mk, lab in series:
        if cond not in M: continue
        xs = [kv[i] + rng.uniform(-0.12, 0.12) for i in range(10)]
        ys = [sum(M[cond][e] for e in (3*i, 3*i+1, 3*i+2))/3*100 for i in range(10)]
        ax.scatter(xs, ys, c=c, marker=mk, s=58, alpha=0.85, edgecolor="white", lw=0.8,
                   zorder=3, label=lab)
    ax.set_xlabel("objects replaced in that task's scene  (k)", fontsize=9.4)
    if col == 0: ax.set_ylabel("task success rate (%)", fontsize=9.4)
    ax.set_title(title, fontsize=11.4)
    ax.set_ylim(-6, 108); ax.set_xlim(-0.4, 8.8)
    ax.legend(fontsize=8.0, loc="lower left"); ax.grid(alpha=0.25)

ax3 = fig.add_subplot(gs[2])
ROWS = [("D2a\ncolliders only\n6 objects", DQ["D2a"], "#c9743a"),
        ("C2\ncolliders only\n18 objects", DQ["C2"], "#c9443a"),
        ("D3a\nfull asset\n6 objects", Q3["D3a"], "#8d5aa8"),
        ("C6\nfull asset\n18 objects", Q3["C6"], "#6b2d8d")]
y = np.arange(len(ROWS))[::-1]
for i, (lab, qq, c) in enumerate(ROWS):
    ax3.plot([qq[1], qq[2]], [y[i], y[i]], color=c, lw=2.8, solid_capstyle="round")
    ax3.plot([qq[0]], [y[i]], "o", color=c, ms=9, zorder=3)
    ax3.text(qq[2]+0.015, y[i], f"{qq[0]:.3f}", va="center", fontsize=9.2, weight="bold")
ax3.set_yticks(y); ax3.set_yticklabels([r[0] for r in ROWS], fontsize=8.4)
ax3.set_xlim(0, 0.62); ax3.grid(alpha=0.25, axis="x")
ax3.set_xlabel("per-object damage probability  q", fontsize=9.4)
ax3.set_title("Same 6 objects: full asset costs\n~4x more per object than collider alone",
              fontsize=10.6)

fig.suptitle("Both accumulate per object — but the factory's real product (full generated asset) "
             "costs ~4x more per object.\n"
             "\"Replace only a few objects\" is safe for colliders alone, NOT for full assets.",
             fontsize=11.8, y=1.10)
out = "/root/fig_dose_response2.png"
fig.savefig(out, bbox_inches="tight", facecolor="white")
print("写出", out, os.path.getsize(out)//1024, "KB")
