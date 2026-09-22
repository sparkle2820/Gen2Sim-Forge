#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""D3a 判读。登记预测：按件累积 ≈ 21/30；不累积 ≈ 11/30（同 C6）。"""
import re, glob, json, sys
import numpy as np
from math import comb

PAT = re.compile(r"episode=(\d+)--success=(True|False)")
logs = sorted(glob.glob("/root/m2_d3a_*.log"))
if not logs: sys.exit("未找到 D3a 日志")
d = {}
for line in open(logs[-1], errors="replace"):
    for m in PAT.finditer(line):
        d[int(m.group(1))] = m.group(2) == "True"
if len(d) != 30: print(f"⚠ 只解析到 {len(d)} 集")
v = [d[e] for e in sorted(d)]
M = json.load(open("/root/paired_matrix.json")); M["D3a"] = v
json.dump(M, open("/root/paired_matrix.json", "w"))
SUB = json.load(open("/root/dose_subsets.json"))
kA = np.array(SUB["k_D2a"], float); kF = np.array(SUB["k_full"], float)
B = M["baseline"]

def mc(a, b):
    w = sum(1 for x, y in zip(a, b) if x and not y)
    g = sum(1 for x, y in zip(a, b) if y and not x)
    n = w + g
    p = 1.0 if n == 0 else min(1.0, sum(comb(n, i) for i in range(min(w, g)+1)) / 2**n * 2)
    return w, g, p

print(f"D3a = {sum(v)}/30 = {sum(v)/30*100:.1f} %")
print("  登记预测：按件累积 ≈ 21/30；不累积 ≈ 11/30（同 C6）")
print()
print("=== 配对检验 ===")
for o in ("baseline", "D2a", "C2", "C6"):
    if o not in M: continue
    w, g, p = mc(M[o], v)
    print(f"  {o+' → D3a':16s} {sum(v)-sum(M[o]):+3d}  退 {w} 改 {g}  翻转 {w+g}  p={p:.4f}"
          f"  {'显著' if p < 0.05 else '不可分辨'}")

def fit(vec, kvec):
    qs = np.linspace(1e-4, 0.999, 4000); ll = []
    for q in qs:
        t = 0.0
        for i in range(10):
            pf = min(max(1-(1-q)**kvec[i], 1e-9), 1-1e-9)
            for e in (3*i, 3*i+1, 3*i+2):
                if not B[e]: continue
                t += np.log(1-pf) if vec[e] else np.log(pf)
        ll.append(t)
    ll = np.array(ll); k = int(np.argmax(ll))
    return float(qs[k]), float(qs[np.argmax(ll >= ll[k]-1.92)]), \
           float(qs[len(ll)-1-np.argmax(ll[::-1] >= ll[k]-1.92)])

q3 = fit(v, kA); q6 = fit(M["C6"], kF) if "C6" in M else None
qd = fit(M["D2a"], kA) if "D2a" in M else None
print()
print("=== 主判据：用各自的被替换件数拟合 q ===")
if q6: print(f"  C6  （全量 18 件，几何+贴图+碰撞） q̂ = {q6[0]:.3f}  [{q6[1]:.3f}, {q6[2]:.3f}]")
print(f"  D3a （只 6 件，几何+贴图+碰撞）     q̂ = {q3[0]:.3f}  [{q3[1]:.3f}, {q3[2]:.3f}]")
if qd: print(f"  D2a （同 6 件，**仅碰撞体**）       q̂ = {qd[0]:.3f}  [{qd[1]:.3f}, {qd[2]:.3f}]")
print()
if q6 and (q3[0] <= q6[2] and q6[0] <= q3[2]):
    print("  → **与 C6 区间重叠** ⇒ 全量生成件的代价同样按件累积。")
elif q6 and q3[0] > q6[2]:
    print("  → **q̂(D3a) 显著高于 C6** ⇒ 全量件的损伤不是按件来的。")
else:
    print("  → q̂(D3a) 偏低，按同样的逻辑无法区分（见 §42 弱点 2）。")
print()
print(f"{'':5s} {'k':>3s} {'基线':>5s} {'D2a':>5s} {'D3a':>5s} {'C6':>5s}")
for i in range(10):
    eps = (3*i, 3*i+1, 3*i+2)
    print(f"T{i+1:<4d} {int(kA[i]):3d} {sum(B[e] for e in eps):4d}/3 "
          f"{sum(M['D2a'][e] for e in eps) if 'D2a' in M else 0:4d}/3 "
          f"{sum(v[e] for e in eps):4d}/3 {sum(M['C6'][e] for e in eps) if 'C6' in M else 0:4d}/3")
json.dump(dict(D3a=list(q3), C6=list(q6) if q6 else None,
               D2a=list(qd) if qd else None, n=sum(v)),
          open("/root/d3a_q.json", "w"))
