#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""D4c 判读。登记预测：碰撞体侧 → ≈19/30（同 D3a）；感知侧 → ≈27/30（同 D2a）。"""
import re, glob, json, sys
import numpy as np
from math import comb
PAT = re.compile(r"episode=(\d+)--success=(True|False)")
logs = sorted(glob.glob("/root/m2_d4c_*.log"))
if not logs: sys.exit("未找到 D4c 日志")
d = {}
for line in open(logs[-1], errors="replace"):
    for m in PAT.finditer(line): d[int(m.group(1))] = m.group(2) == "True"
if len(d) != 30: print(f"⚠ 只解析到 {len(d)} 集")
v = [d[e] for e in sorted(d)]
M = json.load(open("/root/paired_matrix.json")); M["D4c"] = v
json.dump(M, open("/root/paired_matrix.json", "w"))
SUB = json.load(open("/root/dose_subsets.json")); kA = np.array(SUB["k_D2a"], float)
B = M["baseline"]
def mc(a, b):
    w=sum(1 for x,y in zip(a,b) if x and not y); g=sum(1 for x,y in zip(a,b) if y and not x)
    n=w+g; return w,g,(1.0 if n==0 else min(1.0,sum(comb(n,i) for i in range(min(w,g)+1))/2**n*2))
print(f"D4c = {sum(v)}/30 = {sum(v)/30*100:.1f} %")
print("  登记预测：碰撞体侧 ≈ 19/30（同 D3a）；感知侧 ≈ 27/30（同 D2a）")
print()
print("=== 配对检验 ===")
for o in ("baseline", "D2a", "D3a", "C2"):
    if o not in M: continue
    w,g,p = mc(M[o], v)
    print(f"  {o+' → D4c':16s} {sum(v)-sum(M[o]):+3d}  退 {w} 改 {g}  翻转 {w+g}  p={p:.4f}"
          f"  {'显著' if p<0.05 else '不可分辨'}")
def fit(vec, kvec):
    qs=np.linspace(1e-4,0.999,4000); ll=[]
    for q in qs:
        t=0.0
        for i in range(10):
            pf=min(max(1-(1-q)**kvec[i],1e-9),1-1e-9)
            for e in (3*i,3*i+1,3*i+2):
                if not B[e]: continue
                t += np.log(1-pf) if vec[e] else np.log(pf)
        ll.append(t)
    ll=np.array(ll); k=int(np.argmax(ll))
    return float(qs[k]), float(qs[np.argmax(ll>=ll[k]-1.92)]), float(qs[len(ll)-1-np.argmax(ll[::-1]>=ll[k]-1.92)])
q4=fit(v,kA); q2=fit(M["D2a"],kA); q3=fit(M["D3a"],kA)
print()
print("=== 主判据：同一子集、同一 k，三个条件的 q ===")
print(f"  D2a（碰撞体源＝**原**几何，视觉原） q̂ = {q2[0]:.3f}  [{q2[1]:.3f}, {q2[2]:.3f}]")
print(f"  D4c（碰撞体源＝**生成**几何，视觉原） q̂ = {q4[0]:.3f}  [{q4[1]:.3f}, {q4[2]:.3f}]")
print(f"  D3a（全量：视觉也换生成）           q̂ = {q3[0]:.3f}  [{q3[1]:.3f}, {q3[2]:.3f}]")
print()
near3 = abs(q4[0]-q3[0]) < abs(q4[0]-q2[0])
if q4[0] > q2[2] and near3:
    print("  → **D4c 靠近 D3a** ⇒ 损伤主要在**碰撞体侧**（从生成几何分解出的那一份）。")
    print("     修法在分解/几何清理，不必先改生成器的外观。")
elif q4[2] >= q2[0] and not near3:
    print("  → **D4c 靠近 D2a** ⇒ 碰撞体不是主因，损伤在**策略看到的画面**。")
    print("     修法在生成器侧（几何保真/外观），调分解无用。")
else:
    print("  → 落在两者之间，区间重叠，**本协议分不开**——需要更大样本或分层配额（§45）。")
print()
print(f"{'':5s} {'k':>3s} {'基线':>5s} {'D2a':>5s} {'D4c':>5s} {'D3a':>5s}")
for i in range(10):
    eps=(3*i,3*i+1,3*i+2)
    print(f"T{i+1:<4d} {int(kA[i]):3d} {sum(B[e] for e in eps):4d}/3 "
          f"{sum(M['D2a'][e] for e in eps):4d}/3 {sum(v[e] for e in eps):4d}/3 "
          f"{sum(M['D3a'][e] for e in eps):4d}/3")
json.dump(dict(D4c=list(q4), D2a=list(q2), D3a=list(q3), n=sum(v)), open("/root/d4c_q.json","w"))
