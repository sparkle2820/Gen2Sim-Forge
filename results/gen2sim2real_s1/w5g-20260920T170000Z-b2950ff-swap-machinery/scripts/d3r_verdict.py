#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""D3r 判读（§53 预先登记）。

登记预测：摆放是主因 ⇒ 靠近 D2a（27/30，q̂≈0.081）；生成内容是主因 ⇒ 靠近 D3a（19/30，q̂≈0.331）。
主判据：q̂(D3r) 的 95 % 区间与两个参照值的关系；辅判据：D3a→D3r 配对 McNemar。
"""
import re, glob, json, sys
import numpy as np
from math import comb

PAT = re.compile(r"episode=(\d+)--success=(True|False)")
logs = sorted(glob.glob("/root/m2_d3r_*.log"))
if not logs: sys.exit("未找到 D3r 日志")
d = {}
for line in open(logs[-1], errors="replace"):
    for m in PAT.finditer(line):
        d[int(m.group(1))] = m.group(2) == "True"
if len(d) != 30: print(f"⚠ 只解析到 {len(d)} 集——结论不可用")
v = [d[e] for e in sorted(d)]
M = json.load(open("/root/paired_matrix.json")); M["D3r"] = v
json.dump(M, open("/root/paired_matrix.json", "w"))
SUB = json.load(open("/root/dose_subsets.json"))
kA = np.array(SUB["k_D2a"], float)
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

print(f"D3r = {sum(v)}/30 = {sum(v)/30*100:.1f} %")
print("  登记预测：摆放是主因 ≈ 27/30（同 D2a）；生成内容是主因 ≈ 19/30（同 D3a）")
print()
print("=== 配对检验 ===")
for o in ("baseline", "D2a", "D3a", "C6", "D4c"):
    if o not in M: continue
    w, g, p = mc(M[o], v)
    print(f"  {o+' → D3r':16s} {sum(v)-sum(M[o]):+3d}  退 {w} 改 {g}  翻转 {w+g}  p={p:.4f}"
          f"  {'显著' if p < 0.05 else '不可分辨'}")

qr = fit(v, kA); qa = fit(M["D3a"], kA); qd = fit(M["D2a"], kA)
print()
print("=== 主判据：同一子集、同一 k 下的单件 q̂ ===")
print(f"  D2a （仅碰撞体）                 q̂ = {qd[0]:.3f}  [{qd[1]:.3f}, {qd[2]:.3f}]")
print(f"  D3a （全量，旧摆放）             q̂ = {qa[0]:.3f}  [{qa[1]:.3f}, {qa[2]:.3f}]")
print(f"  D3r （全量，新摆放）             q̂ = {qr[0]:.3f}  [{qr[1]:.3f}, {qr[2]:.3f}]")
has_d, has_a = qr[1] <= qd[0] <= qr[2], qr[1] <= qa[0] <= qr[2]
print()
if has_d and not has_a:
    print("  → 区间含 D2a 的 q̂、不含 D3a 的 ⇒ **D3a 的超额损伤主要来自摆放**。")
elif has_a and not has_d:
    print("  → 区间含 D3a 的 q̂、不含 D2a 的 ⇒ **摆放不是主因，损伤在生成内容**。")
elif has_a and has_d:
    print("  → 区间同时含两个参照 ⇒ 本协议分不开，不强行读（§50 同款弱点）。")
else:
    print("  → 区间两个都不含 ⇒ 登记框架不成立，按逐任务重读（§51 的教训）。")
print()
print(f"{'':5s} {'k':>3s} {'基线':>5s} {'D2a':>5s} {'D3a':>5s} {'D3r':>5s}")
for i in range(10):
    eps = (3*i, 3*i+1, 3*i+2)
    print(f"T{i+1:<4d} {int(kA[i]):3d} {sum(B[e] for e in eps):4d}/3 "
          f"{sum(M['D2a'][e] for e in eps):4d}/3 {sum(M['D3a'][e] for e in eps):4d}/3 "
          f"{sum(v[e] for e in eps):4d}/3")
json.dump(dict(D3r=list(qr), D3a=list(qa), D2a=list(qd), n=sum(v), log=logs[-1]),
          open("/root/d3r_q.json", "w"))
