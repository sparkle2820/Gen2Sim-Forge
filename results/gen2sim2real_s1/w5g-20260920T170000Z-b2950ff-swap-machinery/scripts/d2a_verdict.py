#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""D2a 判读：主判据是用 D2a 自己的被替换件数重新拟合 q（见 §42 预先登记）。

q̂(D2a) 区间与 C2 的 [0.052, 0.183] 重叠 → 代价按件累积，q 模型成立；
q̂(D2a) 显著高于 C2 → D2a 用更少的件造成同等损伤，按件累积被推翻。
（§42 弱点 2：q̂ 偏低无法区分两种解释，只有显著偏高才是有力反证。）
"""
import re, glob, json, sys
import numpy as np
from math import comb

PAT = re.compile(r"episode=(\d+)--success=(True|False)--task=([A-Za-z0-9_]+)")
def parse(p):
    out = {}
    for line in open(p, errors="replace"):
        for m in PAT.finditer(line):
            out[int(m.group(1))] = m.group(2) == "True"
    return out

logs = sorted(glob.glob("/root/m2_d2a_*.log"))
if not logs: sys.exit("未找到 D2a 日志")
d = parse(logs[-1])
if len(d) != 30:
    print(f"⚠ 只解析到 {len(d)} 集，未跑完")
v = [d[e] for e in sorted(d)]

M = json.load(open("/root/paired_matrix.json")); M["D2a"] = v
json.dump(M, open("/root/paired_matrix.json", "w"))
SUB = json.load(open("/root/dose_subsets.json"))
K_D2A = np.array(SUB["k_D2a"]); K_FULL = np.array(SUB["k_full"])
B = M["baseline"]

def mc(a, b):
    w = sum(1 for x, y in zip(a, b) if x and not y)
    g = sum(1 for x, y in zip(a, b) if y and not x)
    n = w + g
    p = 1.0 if n == 0 else min(1.0, sum(comb(n, i) for i in range(min(w, g)+1)) / 2**n * 2)
    return w, g, p

print(f"D2a = {sum(v)}/30 = {sum(v)/30*100:.1f} %")
print(f"  （§42 登记预测：按件累积 ≈ 25/30；客厅难 ≈ 20/30。C2 实测 20/30，基线 29/30）")
print()
print("=== 配对检验 ===")
for o in ("baseline", "C2", "C10", "C11"):
    if o not in M: continue
    w, g, p = mc(M[o], v)
    print(f"  {o+' → D2a':18s} {sum(v)-sum(M[o]):+3d}  退 {w} 改 {g}  翻转 {w+g}  p={p:.4f}"
          f"  {'显著' if p < 0.05 else '不可分辨'}")

def fit(vec, kvec):
    qs = np.linspace(1e-4, 0.999, 4000)
    ll = []
    for q in qs:
        t = 0.0
        for i in range(10):
            pf = min(max(1 - (1-q)**kvec[i], 1e-9), 1-1e-9)
            for e in (3*i, 3*i+1, 3*i+2):
                if not B[e]: continue
                t += np.log(1-pf) if vec[e] else np.log(pf)
        ll.append(t)
    ll = np.array(ll); k = int(np.argmax(ll))
    lo = qs[np.argmax(ll >= ll[k]-1.92)]
    hi = qs[len(ll)-1-np.argmax(ll[::-1] >= ll[k]-1.92)]
    return float(qs[k]), float(lo), float(hi)

qd, lod, hid = fit(v, K_D2A)
qc, loc, hic = fit(M["C2"], K_FULL)
print()
print("=== 主判据：用各自的被替换件数拟合 q ===")
print(f"  C2  （全量 18 件） q̂ = {qc:.3f}  [{loc:.3f}, {hic:.3f}]")
print(f"  D2a （只换 6 件）  q̂ = {qd:.3f}  [{lod:.3f}, {hid:.3f}]")
overlap = not (lod > hic or loc > hid)
print()
if overlap and qd <= hic:
    print("  → **区间重叠** ⇒ 代价确实按件累积，q 模型成立，§39/§40 的共线担忧解除。")
elif qd > hic:
    print("  → **q̂(D2a) 显著高于 C2** ⇒ 更少的件造成同等损伤，**按件累积被推翻**，")
    print("     §39/§40 的相关多半来自「客厅任务本来就难」。")
else:
    print("  → q̂(D2a) 偏低。按 §42 弱点 2，这与「所选 6 件偏无害」同向，**无法区分两种解释**。")

print()
print("=== 次判据（描述性）===")
t12 = [e for i in (0, 1) for e in (3*i, 3*i+1, 3*i+2)]
print(f"  T1+T2（客厅篮子，D2a 只换 1 件/场景，全量是 8 件）:")
print(f"    基线 {sum(B[e] for e in t12)}/6   C2 {sum(M['C2'][e] for e in t12)}/6   "
      f"**D2a {sum(v[e] for e in t12)}/6**")
print(f"    登记预测：按件累积 ≈ 5.4/6；客厅难 ≈ 1/6")
print()
print(f"{'':5s} {'全量件数':>6s} {'D2a件数':>7s} {'基线':>5s} {'C2':>5s} {'D2a':>5s}")
for i in range(10):
    eps = (3*i, 3*i+1, 3*i+2)
    print(f"T{i+1:<4d} {K_FULL[i]:6d} {K_D2A[i]:7d} {sum(B[e] for e in eps):4d}/3 "
          f"{sum(M['C2'][e] for e in eps):4d}/3 {sum(v[e] for e in eps):4d}/3")
json.dump(dict(D2a=[qd, lod, hid], C2=[qc, loc, hic], n=sum(v)),
          open("/root/d2a_q.json", "w"))
