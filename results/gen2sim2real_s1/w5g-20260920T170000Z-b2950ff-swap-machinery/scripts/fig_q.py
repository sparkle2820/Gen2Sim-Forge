#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""单件损伤概率 q 的交付图：估计+区间、独立交叉验证、(1-q)^k 曲线。"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

Q = json.load(open("/root/perobj_q.json"))
ROWS = [("C10", "C10  selective planarization", "#3d6fb4"),
        ("C2",  "C2   factory colliders",       "#3d6fb4"),
        ("C9",  "C9   all-OBB colliders",       "#3d6fb4"),
        ("C6",  "C6   geometry + texture + collider", "#8d3a8d"),
        ("C3",  "C3   ONE object, full  (tomato_sauce)", "#c9743a"),
        ("C5",  "C5   ONE object, full  (milk)",         "#c9743a")]
ROWS = [r for r in ROWS if r[0] in Q]

fig = plt.figure(figsize=(14.6, 5.2), dpi=170)
gs = fig.add_gridspec(1, 2, width_ratios=[1.28, 1], wspace=0.3)

ax = fig.add_subplot(gs[0])
y = np.arange(len(ROWS))[::-1]
for k, (c, lab, col) in enumerate(ROWS):
    d = Q[c]
    ax.plot([d["lo"], d["hi"]], [y[k], y[k]], color=col, lw=2.6, solid_capstyle="round")
    ax.plot([d["q"]], [y[k]], "o", color=col, ms=8, zorder=3)
    ax.text(d["hi"] + 0.012, y[k], f'{d["q"]:.3f}', va="center", fontsize=8.8, weight="bold")
ax.set_yticks(y); ax.set_yticklabels([r[1] for r in ROWS], fontsize=9, family="monospace")
ax.set_xlabel("q  =  probability that replacing ONE object breaks a task that uses it", fontsize=9.4)
ax.set_xlim(0, 0.82); ax.grid(alpha=0.25, axis="x")
ax.set_title("Per-object damage probability, with 95% profile-likelihood intervals\n"
             "orange rows are fit on SINGLE-object conditions -- independent of the purple row",
             fontsize=10.4, pad=8)
if "C6" in Q and "C3" in Q and "C5" in Q:
    i6 = [r[0] for r in ROWS].index("C6")
    ax.axvline(Q["C6"]["q"], color="#8d3a8d", ls=":", lw=1.5, alpha=0.8)
    ax.text(Q["C6"]["q"] + 0.008, y[i6] - 1.9,
            "C6 lands between the two\nindependent single-object fits",
            fontsize=8.1, color="#8d3a8d", va="top")

ax2 = fig.add_subplot(gs[1])
ks = np.arange(0, 13)
for c, lab, col, ls in (("C2", "colliders only", "#3d6fb4", "-"),
                        ("C6", "full generated asset", "#8d3a8d", "-")):
    if c not in Q: continue
    d = Q[c]
    ax2.plot(ks, (1-d["q"])**ks * 100, ls, color=col, lw=2.2, label=f'{lab}  (q={d["q"]:.3f})')
    ax2.fill_between(ks, (1-d["hi"])**ks*100, (1-d["lo"])**ks*100, color=col, alpha=0.16)
ax2.axhline(96.7, color="#111", ls="--", lw=1.3)
ax2.text(12, 98, "baseline 96.7%", fontsize=8, ha="right")
for k, lab in ((1, "1"), (3, "3"), (8, "8 (basket scene)")):
    ax2.axvline(k, color="#999", ls=":", lw=1)
ax2.set_xlabel("number of replaced objects in the scene  (k)", fontsize=9.4)
ax2.set_ylabel("expected task success (%)", fontsize=9.4)
ax2.set_title("Success falls as $(1-q)^k$\nThe factory can ship at small k long before q is fixed",
              fontsize=10.4, pad=8)
ax2.set_ylim(0, 105); ax2.set_xlim(0, 12)
ax2.legend(fontsize=8.4, loc="lower left"); ax2.grid(alpha=0.25)

fig.suptitle("Failure rate in the factory's own unit: per-object, not per-suite",
             fontsize=12.4, y=1.04)
out = "/root/fig_perobj_q.png"
fig.savefig(out, bbox_inches="tight", facecolor="white")
print("写出", out, os.path.getsize(out)//1024, "KB")
