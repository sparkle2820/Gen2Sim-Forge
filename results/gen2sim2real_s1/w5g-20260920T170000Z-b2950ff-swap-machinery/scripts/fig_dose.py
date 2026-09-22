#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""剂量-反应图：把所有条件的 (场景内被替换件数 k, 该任务成功率) 汇到一起，
叠上 (1-q)^k 曲线。D2a 是决定性的一局——同样的任务，k 从 8 降到 1，
成功率从 1/6 回到 5/6。
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

M = json.load(open("/tmp/paired_matrix.json"))
SUB = json.load(open("/tmp/dose_subsets.json"))
JQ = json.load(open("/tmp/joint_q.json"))
DQ = json.load(open("/tmp/d2a_q.json"))
kF = np.array(SUB["k_full"]); kA = np.array(SUB["k_D2a"])
B = M["baseline"]

fig = plt.figure(figsize=(14.4, 5.4), dpi=170)
gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1], wspace=0.28)

# A 剂量-反应散点 + 曲线
ax = fig.add_subplot(gs[0])
q, lo, hi = DQ["C2"]
ks = np.linspace(0, 9, 200)
ax.plot(ks, (1-q)**ks*100, "-", color="#26456e", lw=2.2,
        label=f"$(1-q)^k$ fitted on C2  (q={q:.3f})")
ax.fill_between(ks, (1-hi)**ks*100, (1-lo)**ks*100, color="#26456e", alpha=0.14)

rng = np.random.default_rng(1)
SER = [("baseline", np.zeros(10), "#111111", "o", "baseline  (k=0)"),
       ("D2a", kA, "#c9743a", "s", "D2a  (6 of 18 objects replaced)"),
       ("C2", kF, "#c9443a", "^", "C2  (all 18 replaced)")]
for cond, kv, col, mk, lab in SER:
    if cond not in M: continue
    xs, ys = [], []
    for i in range(10):
        eps = (3*i, 3*i+1, 3*i+2)
        xs.append(kv[i] + rng.uniform(-0.12, 0.12))
        ys.append(sum(M[cond][e] for e in eps)/3*100)
    ax.scatter(xs, ys, c=col, marker=mk, s=62, alpha=0.85, edgecolor="white",
               lw=0.8, zorder=3, label=lab)
ax.set_xlabel("objects replaced in that task's scene  (k)", fontsize=9.6)
ax.set_ylabel("task success rate (%)", fontsize=9.6)
ax.set_title("Dose–response: success falls with HOW MANY objects are replaced,\n"
             "not with which scene. Each point is one task (3 episodes).", fontsize=10.8)
ax.set_ylim(-6, 108); ax.set_xlim(-0.4, 8.8)
ax.legend(fontsize=8.2, loc="lower left"); ax.grid(alpha=0.25)

# B 决定性对照：同样两个任务，k=8 vs k=1
ax2 = fig.add_subplot(gs[1])
t12 = [e for i in (0, 1) for e in (3*i, 3*i+1, 3*i+2)]
vals = [sum(B[e] for e in t12), sum(M["C2"][e] for e in t12), sum(M["D2a"][e] for e in t12)]
labs = ["baseline\nk = 0", "C2\nk = 8", "D2a\nk = 1"]
cols = ["#111111", "#c9443a", "#c9743a"]
x = np.arange(3)
ax2.bar(x, [v/6*100 for v in vals], color=cols, width=0.58)
for i, v in enumerate(vals):
    ax2.text(i, v/6*100 + 3, f"{v}/6", ha="center", fontsize=11, weight="bold")
ax2.axhline(5.4/6*100, color="#3f7f4c", ls="--", lw=1.6)
ax2.text(2.46, 5.4/6*100 + 2, "pre-registered:\nper-object → 5.4/6", fontsize=8.2,
         color="#3f7f4c", ha="right")
ax2.axhline(1/6*100, color="#8d3a8d", ls=":", lw=1.6)
ax2.text(2.46, 1/6*100 + 2, "pre-registered:\n\"living room is hard\" → 1/6", fontsize=8.2,
         color="#8d3a8d", ha="right")
ax2.set_xticks(x); ax2.set_xticklabels(labs, fontsize=9.4)
ax2.set_ylabel("success on the two living-room basket tasks (%)", fontsize=9.4)
ax2.set_ylim(0, 118)
ax2.set_title("The decisive comparison: same two tasks,\nonly the number of replaced objects differs",
              fontsize=10.8)
ax2.grid(alpha=0.25, axis="y")

fig.suptitle("D2a: replacing 6 of 18 objects gives 27/30 — indistinguishable from baseline (p=0.63), "
             "significantly better than replacing all 18 (p=0.016)", fontsize=12.0, y=1.045)
out = "/tmp/fig_dose_response.png"
fig.savefig(out, bbox_inches="tight", facecolor="white")
print("写出", out, os.path.getsize(out)//1024, "KB")
