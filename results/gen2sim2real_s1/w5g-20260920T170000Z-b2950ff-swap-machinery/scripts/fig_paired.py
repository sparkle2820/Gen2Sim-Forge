#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把配对分析画出来：11 条件 × 30 集的逐集成败矩阵 + 检出下限曲线。
矩阵能让「C10 不是整体改善而是任务间洗牌」一眼可见。
标签用 ASCII，避免箱子上无 CJK 字体导致豆腐块。
"""
import json, os
from math import comb
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle

M = json.load(open("/root/paired_matrix.json"))
ORDER = [k for k in ["baseline", "C8", "C3", "C5", "C10", "C2", "C4", "C9", "C1b", "C6", "C7"] if k in M]
LBL = {
    "baseline": "baseline      orig/orig/orig",
    "C8":       "C8   gen texture only",
    "C3":       "C3   1 obj (tomato)",
    "C5":       "C5   1 obj (milk)",
    "C10":      "C10  planarized colliders",
    "C2":       "C2   factory colliders",
    "C4":       "C4   +thin_wall routing",
    "C9":       "C9   all-OBB colliders",
    "C1b":      "C1b  early collider build",
    "C6":       "C6   gen geom + texture",
    "C7":       "C7   gen main part only",
}
TASK_SHORT = ["alph+tom", "cream+but", "stove+moka", "bowl->draw", "mug+L.plate",
              "book->cmpt", "mug+choc", "alph+cream", "2 moka", "mug->micro"]

A = np.array([[1 if M[k][i] else 0 for i in range(30)] for k in ORDER])

fig = plt.figure(figsize=(15.5, 8.0), dpi=170)
gs = fig.add_gridspec(2, 2, height_ratios=[2.55, 1], width_ratios=[1.35, 1],
                      hspace=0.5, wspace=0.42)

ax = fig.add_subplot(gs[0, :])
ax.imshow(A, cmap=ListedColormap(["#c9443a", "#3f7f4c"]), aspect="auto",
          vmin=0, vmax=1, extent=[0, 30, len(ORDER), 0], interpolation="nearest")
for i in range(1, 10):
    ax.axvline(i * 3, color="white", lw=2.4)
for j in range(1, len(ORDER)):
    ax.axhline(j, color="white", lw=0.9)
ax.set_yticks(np.arange(len(ORDER)) + 0.5)
ax.set_yticklabels([LBL[k] + "   " + str(sum(M[k])) + "/30" for k in ORDER],
                   fontsize=9.3, family="monospace")
ax.set_xticks(np.arange(10) * 3 + 1.5)
ax.set_xticklabels(TASK_SHORT, fontsize=8.6, rotation=22, ha="right")
ax.set_xlabel("30 episodes, frozen init states, grouped by task (3 each)", fontsize=9.6)
ax.set_title("Per-episode outcomes. Same 30 initial states in every condition, so conditions are PAIRED."
             "    green = success, red = failure", fontsize=11, pad=9)

i10, i2 = ORDER.index("C10"), ORDER.index("C2")
for e in range(30):
    if M["C10"][e] != M["C2"][e]:
        for r in (i10, i2):
            ax.add_patch(Rectangle((e, r), 1, 1, fill=False, ec="#f2c200", lw=2.3))
for e in [e for e in range(30) if not M["baseline"][e]]:
    ax.add_patch(Rectangle((e, 0), 1, 1, fill=False, ec="#111111", lw=2.3))
ax.text(30.3, 0.5, "black box: baseline's", fontsize=8.2, va="bottom")
ax.text(30.3, 0.5, "only failure", fontsize=8.2, va="top")
ax.text(30.3, i10 + 0.1, "yellow boxes: the 7", fontsize=8.2, va="bottom", color="#8a6d00")
ax.text(30.3, i10 + 0.55, "C2/C10 flips -- 5 better,", fontsize=8.2, va="bottom", color="#8a6d00")
ax.text(30.3, i10 + 1.0, "2 worse, p = 0.45", fontsize=8.2, va="bottom", color="#8a6d00")

ax2 = fig.add_subplot(gs[1, 0])
ks = np.arange(1, 13)
ps = [2.0 / 2 ** k for k in ks]
ax2.plot(ks, ps, "o-", color="#26456e", lw=1.9, ms=5)
ax2.axhline(0.05, color="#c9443a", ls="--", lw=1.5)
ax2.text(1.2, 0.058, "p = 0.05", color="#c9443a", fontsize=8.6, ha="left", va="bottom")
ax2.axvline(6, color="#3f7f4c", ls=":", lw=1.8)
ax2.text(6.35, 1.6, "6 flips = 20.0 pp", fontsize=8.6, color="#3f7f4c", va="top")
ax2.text(6.35, 0.75, "smallest detectable", fontsize=8.6, color="#3f7f4c", va="top")
ax2.text(6.35, 0.35, "effect at n = 30", fontsize=8.6, color="#3f7f4c", va="top")
ax2.set_yscale("log"); ax2.set_ylim(8e-4, 3.5)
ax2.set_xlabel("one-directional flips out of 30 episodes", fontsize=9)
ax2.set_ylabel("McNemar exact p", fontsize=9)
ax2.set_title("Detection floor of the 30-episode protocol", fontsize=10)
ax2.grid(alpha=0.25)

ax3 = fig.add_subplot(gs[1, 1])
def mc(a, b):
    w = sum(1 for x, y in zip(M[a], M[b]) if x and not y)
    g = sum(1 for x, y in zip(M[a], M[b]) if y and not x)
    n = w + g
    p = 1.0 if n == 0 else min(1.0, sum(comb(n, i) for i in range(min(w, g) + 1)) / 2 ** n * 2)
    return w, g, p
CMP = [("baseline", "C2", "colliders (factory)"),
       ("C2", "C6", "generated geometry"),
       ("baseline", "C10", "colliders (planarized)"),
       ("C10", "C9", "planarized vs all-OBB"),
       ("C2", "C10", "planarization GAIN"),
       ("C6", "C7", "main part only"),
       ("baseline", "C8", "TEXTURE"),
       ("C2", "C9", "mesh vs OBB")]
labs, pv, cols = [], [], []
for a, b, lab in CMP:
    w, g, p = mc(a, b)
    labs.append(lab + "  (" + str(w) + ":" + str(g) + ")")
    pv.append(max(p, 1e-3))
    cols.append("#3f7f4c" if p < 0.05 else "#b8b8b8")
y = np.arange(len(labs))[::-1]
ax3.barh(y, pv, color=cols, height=0.62)
ax3.axvline(0.05, color="#c9443a", ls="--", lw=1.5)
ax3.set_xscale("log"); ax3.set_xlim(8e-4, 2.6)
ax3.set_yticks(y); ax3.set_yticklabels(labs, fontsize=8.2)
ax3.set_xlabel("McNemar exact p   (label = worse:better flip counts)", fontsize=8.6)
ax3.set_title("Green = resolvable. Grey = below the floor.", fontsize=10)
ax3.grid(alpha=0.25, axis="x")

fig.suptitle("Paired re-analysis of 11 LIBERO evaluations: texture (6.7 pp) and "
             "planarization gain (10 pp) are both below the protocol's detection floor",
             fontsize=12.2, y=0.985)
out = "/root/fig_paired_reanalysis.png"
fig.savefig(out, bbox_inches="tight", facecolor="white")
print("写出", out, os.path.getsize(out) // 1024, "KB")
