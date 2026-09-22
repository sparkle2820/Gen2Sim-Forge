#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""联合拟合 q_A（D2a 的 6 件）与 q_B（其余 12 件），用 D2a + C2 两批共 60 集。

目的：补掉 §42 弱点 2——若所选 6 件恰好偏「无害」，单看 q̂(D2a) 会偏低，
方向与「客厅难」相同故分不开。联合拟合能分开：
  D2a：只有 A 被换 → P(失败) = 1 − (1−q_A)^kA
  C2 ：全换        → P(失败) = 1 − (1−q_A)^kA · (1−q_B)^kB，kB = k_full − kA
两个参数、60 集，可解。q_A ≈ q_B ⇒ 所选 6 件不特殊，D2a 的结论可推广。
"""
import json
import numpy as np

M = json.load(open("/root/paired_matrix.json"))
SUB = json.load(open("/root/dose_subsets.json"))
kA = np.array(SUB["k_D2a"], float)
kF = np.array(SUB["k_full"], float)
kB = kF - kA
B = M["baseline"]
assert "D2a" in M, "matrix 里没有 D2a"

def ll(qa, qb):
    t = 0.0
    for i in range(10):
        pfD = 1 - (1-qa)**kA[i]
        pfC = 1 - ((1-qa)**kA[i]) * ((1-qb)**kB[i])
        for e in (3*i, 3*i+1, 3*i+2):
            if not B[e]: continue
            for cond, pf in (("D2a", pfD), ("C2", pfC)):
                p = min(max(pf, 1e-9), 1-1e-9)
                t += np.log(1-p) if M[cond][e] else np.log(p)
    return t

g = np.linspace(1e-4, 0.6, 320)
L = np.array([[ll(a, b) for b in g] for a in g])
ia, ib = np.unravel_index(np.argmax(L), L.shape)
qa, qb = g[ia], g[ib]
# profile 区间
pa = L.max(axis=1); pb = L.max(axis=0)
def ci(pr, grid):
    k = int(np.argmax(pr))
    lo = grid[np.argmax(pr >= pr[k]-1.92)]
    hi = grid[len(pr)-1-np.argmax(pr[::-1] >= pr[k]-1.92)]
    return float(lo), float(hi)
loa, hia = ci(pa, g); lob, hib = ci(pb, g)

print("=== 联合拟合（D2a + C2，共 60 集，两个参数）===")
print(f"  q_A（D2a 的 6 件：{', '.join(SUB['D2a'])}）")
print(f"      q̂ = {qa:.3f}  [{loa:.3f}, {hia:.3f}]")
print(f"  q_B（其余 12 件）")
print(f"      q̂ = {qb:.3f}  [{lob:.3f}, {hib:.3f}]")
print()
ov = not (loa > hib or lob > hia)
if ov:
    print("  → **两组区间重叠** ⇒ 所选 6 件不特殊，§42 弱点 2 解除，D2a 的结论可推广。")
else:
    hi_, lo_ = ("A", "B") if qa > qb else ("B", "A")
    print(f"  → **区间不重叠** ⇒ 两组件的损伤性确有差别（{hi_} 组更伤）。")
    print("     这意味着 §40 的「各件 q 相同」假设不成立，q̂ 是平均值、不能用来挑件；")
    print("     但也说明**可以按件筛**——把最伤的几件挑出来单独处理，回报可能很高。")
print()
print(f"{'':5s} {'kA':>4s} {'kB':>4s} {'基线':>5s} {'D2a':>5s} {'C2':>5s}")
for i in range(10):
    eps = (3*i, 3*i+1, 3*i+2)
    print(f"T{i+1:<4d} {int(kA[i]):4d} {int(kB[i]):4d} {sum(B[e] for e in eps):4d}/3 "
          f"{sum(M['D2a'][e] for e in eps):4d}/3 {sum(M['C2'][e] for e in eps):4d}/3")
json.dump(dict(qA=[qa, loa, hia], qB=[qb, lob, hib], overlap=bool(ov)),
          open("/root/joint_q.json", "w"))
