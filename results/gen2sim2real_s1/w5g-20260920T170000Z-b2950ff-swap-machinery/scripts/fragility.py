#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""逐集脆性：每一集在多少个条件下偏离基线。

问题：若翻转集中在少数几集，有效样本远小于 30，
检出下限就比 §33 算的 20 pp 还要差（那里假设每集等权）。
判据：与均匀分布比（置换检验），看集中度是否超出随机。
"""
import json
import numpy as np

M = json.load(open("/root/paired_matrix.json"))
B = M["baseline"]
CONDS = [c for c in M if c not in ("baseline",)]
print("参与条件:", ", ".join(CONDS), f"（{len(CONDS)} 个）")

dev = np.array([sum(1 for c in CONDS if M[c][e] != B[e]) for e in range(30)])
print()
print(f"{'集':>4s} {'任务':>5s} {'偏离条件数':>10s}  {'条':30s}")
TASKS = ["alph+tom", "cream+but", "stove+moka", "bowl->draw", "mug+L.plate",
         "book->cmpt", "mug+choc", "alph+cream", "2 moka", "mug->micro"]
for e in range(30):
    bar = "█" * dev[e]
    print(f"{e+1:4d} {TASKS[e//3][:9]:>10s} {dev[e]:10d}  {bar}")

print()
print(f"合计偏离 {dev.sum()}   中位 {np.median(dev):.1f}   最大 {dev.max()}   为 0 的集 {(dev==0).sum()}/30")
top = np.argsort(-dev)[:5]
print(f"最脆的 5 集贡献 {dev[top].sum()}/{dev.sum()} = {dev[top].sum()/dev.sum()*100:.0f}% 的偏离")

# 置换检验：把每个条件的偏离集随机重排，看集中度（Gini）是否超出随机
def gini(x):
    x = np.sort(x.astype(float)); n = len(x)
    if x.sum() == 0: return 0.0
    return (2*np.arange(1, n+1) - n - 1).dot(x) / (n * x.sum())
g0 = gini(dev)
rng = np.random.default_rng(0)
cnt = 0; N = 20000
per_cond = [sum(1 for e in range(30) if M[c][e] != B[e]) for c in CONDS]
for _ in range(N):
    d = np.zeros(30, int)
    for k in per_cond:
        d[rng.choice(30, size=k, replace=False)] += 1
    if gini(d) >= g0: cnt += 1
p = (cnt + 1) / (N + 1)
print(f"\n集中度 Gini = {g0:.3f}，随机重排下 p = {p:.4f}")
if p < 0.05:
    print("  → **翻转显著集中**：有效样本小于 30，检出下限比 20 pp 更差。")
else:
    print("  → 集中度未超出随机 ⇒ 各集大致等权，§33 的 20 pp 下限成立。")

# 逐任务
print()
print(f"{'任务':14s} {'偏离合计':>8s} {'基线':>5s}")
for t in range(10):
    print(f"{TASKS[t]:14s} {dev[3*t:3*t+3].sum():8d} {sum(B[e] for e in (3*t,3*t+1,3*t+2)):4d}/3")
