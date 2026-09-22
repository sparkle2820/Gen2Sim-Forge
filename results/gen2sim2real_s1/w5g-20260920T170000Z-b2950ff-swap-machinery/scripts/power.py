#!/usr/bin/env python3
# 配对检验的样本量：n 由翻转数决定，不由总集数决定。
from math import comb
import json, random

M = json.load(open("/root/paired_matrix.json"))

def mcnemar_p(bb, cc):
    n = bb + cc
    if n == 0: return 1.0
    k = min(bb, cc)
    return min(1.0, sum(comb(n, i) for i in range(k + 1)) / 2 ** n * 2)

print("=" * 76)
print("1. 各对比的翻转率与达到 p<0.05 所需的集数")
print("=" * 76)
print(f"{'对比':26s} {'翻转/30':>8s} {'退:改':>7s} {'翻转率':>7s} {'需总集数':>9s}")

def need_n(worse, better, n_obs=30):
    """保持观测到的翻转比例与翻转率，问需要多少集才能 p<0.05。"""
    f = (worse + better) / n_obs          # 每集翻转率
    if worse + better == 0: return None
    r = better / (worse + better)          # 改善占翻转的比例
    if abs(r - 0.5) < 1e-9: return None    # 方向完全平衡，永远不显著
    for N in range(n_obs, 4001, 1):
        tot = f * N
        b2 = round(tot * r); w2 = round(tot * (1 - r))
        if b2 + w2 < 1: continue
        if mcnemar_p(w2, b2) < 0.05:
            return N
    return None

CASES = [
    ("纹理 baseline→C8", "baseline", "C8"),
    ("平面化增益 C2→C10", "C2", "C10"),
    ("C10→C9", "C10", "C9"),
    ("C6→C7", "C6", "C7"),
    ("碰撞体 baseline→C2", "baseline", "C2"),
]
for label, x, y in CASES:
    a, b = M[x], M[y]
    w = sum(1 for p, q in zip(a, b) if p and not q)
    g = sum(1 for p, q in zip(a, b) if q and not p)
    N = need_n(w, g)
    rate = (w + g) / 30
    sN = "已显著" if mcnemar_p(w, g) < 0.05 else (f"{N}" if N else "方向平衡·不可达")
    print(f"{label:26s} {w+g:>8d} {str(w)+':'+str(g):>7s} {rate:>7.2f} {sN:>9s}")

print()
print("=" * 76)
print("2. 机时代价（单条件 30 集 ≈ 22 min，实测 C10 11:47→12:09）")
print("=" * 76)
for label, x, y in CASES[:2]:
    a, b = M[x], M[y]
    w = sum(1 for p, q in zip(a, b) if p and not q)
    g = sum(1 for p, q in zip(a, b) if q and not p)
    N = need_n(w, g)
    if N:
        mins = N / 30 * 22 * 2   # 两个条件都要跑
        print(f"{label:26s} 需 {N:4d} 集/条件 × 2 条件 = {mins/60:5.1f} 小时")
    else:
        print(f"{label:26s} 方向近乎平衡，加样本也证不出方向")

print()
print("=" * 76)
print("3. 目前 30 集能分辨多大的配对效应？（全部单向翻转的最小值）")
print("=" * 76)
for k in range(3, 11):
    p = mcnemar_p(k, 0)
    mark = " ←最小可显著" if p < 0.05 and mcnemar_p(k-1, 0) >= 0.05 else ""
    print(f"  单向翻转 {k:2d} 集 = {k/30*100:5.1f} pp   p={p:.4f}{mark}")
print()
print("  即：30 集只能检出**全部单向**的 ≥5 集（16.7 pp）效应。")
print("  任何有双向翻转的效应，门槛更高。")
