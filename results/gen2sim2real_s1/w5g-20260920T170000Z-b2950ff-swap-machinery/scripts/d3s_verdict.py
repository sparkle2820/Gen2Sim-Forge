#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""D3s 判读（§59 预先登记，参照改为 D3t：两者都用修后贴图）：同 6 张输入图、同一新管线，只把生成器换成 Seed3D 2.0。

登记：结论不依赖生成器 ⇒ q̂(D3s) 区间含 q̂(D3t)，且 D3t→D3s 单向翻转 < 6；
Seed3D 更差 ⇒ q̂(D3s) 区间在 q̂(D3t) 之上。10 个任务都含被换件，没有「不受影响任务」的确定性核对。
"""
import re, glob, json, sys
import numpy as np
from math import comb

PAT = re.compile(r"episode=(\d+)--success=(True|False)")
logs = sorted(glob.glob("/root/m2_d3s_*.log"))
if not logs: sys.exit("未找到 D3s 日志")
d = {}
for line in open(logs[-1], errors="replace"):
    for m in PAT.finditer(line):
        d[int(m.group(1))] = m.group(2) == "True"
if len(d) != 30:
    sys.exit(f"只解析到 {len(d)} 集，评测不完整：不写矩阵、不判读")
v = [d[e] for e in sorted(d)]
M = json.load(open("/root/paired_matrix.json")); M["D3s"] = v
json.dump(M, open("/root/paired_matrix.json", "w"))
kA = np.array(json.load(open("/root/dose_subsets.json"))["k_D2a"], float)
B = M["baseline"]

def mc(a, b):
    w = sum(1 for x, y in zip(a, b) if x and not y)
    g = sum(1 for x, y in zip(a, b) if y and not x)
    n = w + g
    p = 1.0 if n == 0 else min(1.0, sum(comb(n, i) for i in range(min(w, g)+1)) / 2**n * 2)
    return w, g, p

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

print(f"D3s = {sum(v)}/30 = {sum(v)/30*100:.1f} %")
print("  登记：不依赖生成器 ⇒ q̂(D3s) 区间含 q̂(D3t) 且 D3t→D3s 单向翻转 < 6")
print()
print("=== 配对检验 ===")
for o in ("baseline", "D2a", "D3h", "D3t"):
    w, g, p = mc(M[o], v)
    print(f"  {o+' → D3s':16s} {sum(v)-sum(M[o]):+3d}  退 {w} 改 {g}  翻转 {w+g}  p={p:.4f}")
q = {k: fit(M[k], kA) for k in ("D2a", "D3h", "D3t")}; q["D3s"] = fit(v, kA)
print()
print("=== 单件 q̂（同一子集、同一 k）===")
for k, (a, lo, hi) in q.items():
    print(f"  {k:4s} q̂ = {a:.3f}  [{lo:.3f}, {hi:.3f}]")
w, g, _ = mc(M["D3t"], v); REF = q["D3t"][0]
lo, hi = q["D3s"][1], q["D3s"][2]
print()
if lo <= REF <= hi and max(w, g) < 6:
    print("  → q̂ 区间含 q̂(D3t)、单向翻转 < 6 ⇒ **结论不依赖生成器**（30 集协议下）。")
elif lo > REF:
    print("  → q̂ 区间在 q̂(D3t) 之上 ⇒ **Seed3D 在这 6 件上更伤**，结论依赖生成器。")
else:
    print("  → 两条判据不同向，按逐任务读，不强行下结论。")
print()
print(f"{'':5s} {'k':>3s} {'基线':>5s} {'D2a':>5s} {'D3h':>5s} {'D3t':>5s} {'D3s':>5s}")
for i in range(10):
    e3 = (3*i, 3*i+1, 3*i+2)
    print(f"T{i+1:<4d} {int(kA[i]):3d} " + " ".join(
        f"{sum(M[c][e] for e in e3):4d}/3" for c in ("baseline", "D2a", "D3h", "D3t"))
        + f" {sum(v[e] for e in e3):4d}/3")
json.dump(dict(q={k: list(x) for k, x in q.items()}, n=sum(v), log=logs[-1]),
          open("/root/d3s_q.json", "w"))
