#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""D3h 判读（§55 预先登记）。

登记：缺把手是 T10 的原因 ⇒ T10 ≥ 2/3、总体 ≈ 26–27/30；不是 ⇒ T10 0/3、≈ 24/30。
确定性核对：不含两只杯子的 6 个任务（T1–T4、T8、T9）应与 D3r 逐集相同。
"""
import re, glob, json, sys
import numpy as np
from math import comb

PAT = re.compile(r"episode=(\d+)--success=(True|False)")
logs = sorted(glob.glob("/root/m2_d3h_*.log"))
if not logs: sys.exit("未找到 D3h 日志")
d = {}
for line in open(logs[-1], errors="replace"):
    for m in PAT.finditer(line):
        d[int(m.group(1))] = m.group(2) == "True"
if len(d) != 30:
    # 第一次 D3h 因显存不足 0 集，旧写法仍把空列表写进了矩阵（§55 程序修订）
    sys.exit(f"只解析到 {len(d)} 集，评测不完整：不写矩阵、不判读")
v = [d[e] for e in sorted(d)]
M = json.load(open("/root/paired_matrix.json")); M["D3h"] = v
json.dump(M, open("/root/paired_matrix.json", "w"))
kA = np.array(json.load(open("/root/dose_subsets.json"))["k_D2a"], float)
B = M["baseline"]; R = M["D3r"]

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

print(f"D3h = {sum(v)}/30 = {sum(v)/30*100:.1f} %")
print("  登记预测：缺把手是 T10 的原因 ⇒ T10 ≥ 2/3、≈ 26–27/30；不是 ⇒ T10 0/3、≈ 24/30")
NOMUG = [0, 1, 2, 3, 7, 8]          # T1–T4、T8、T9
eps = [e for i in NOMUG for e in (3*i, 3*i+1, 3*i+2)]
diff = [e + 1 for e in eps if v[e] != R[e]]
print()
print(f"=== 确定性核对：无杯任务 18 集与 D3r {'逐集相同' if not diff else '**不同**，集号 ' + str(diff)} ===")
print()
print("=== 配对检验 ===")
for o in ("baseline", "D2a", "D3a", "D3r"):
    w, g, p = mc(M[o], v)
    print(f"  {o+' → D3h':16s} {sum(v)-sum(M[o]):+3d}  退 {w} 改 {g}  翻转 {w+g}  p={p:.4f}")
q = {k: fit(M[k], kA) for k in ("D2a", "D3a", "D3r")}; q["D3h"] = fit(v, kA)
print()
print("=== 单件 q̂（同一子集、同一 k；只作描述）===")
for k, (a, lo, hi) in q.items():
    print(f"  {k:4s} q̂ = {a:.3f}  [{lo:.3f}, {hi:.3f}]")
t10 = sum(v[e] for e in (27, 28, 29))
print()
print(f"  → T10 = {t10}/3：" + ("**命中「缺把手是原因」的登记预测**（还须抽帧看是否捏杯把）"
                                if t10 >= 2 else "未命中，T10 另有原因"))
print()
print(f"{'':5s} {'k':>3s} {'基线':>5s} {'D2a':>5s} {'D3a':>5s} {'D3r':>5s} {'D3h':>5s}")
for i in range(10):
    e3 = (3*i, 3*i+1, 3*i+2)
    print(f"T{i+1:<4d} {int(kA[i]):3d} " + " ".join(
        f"{sum(M[c][e] for e in e3):4d}/3" for c in ("baseline", "D2a", "D3a", "D3r"))
        + f" {sum(v[e] for e in e3):4d}/3")
json.dump(dict(q={k: list(x) for k, x in q.items()}, n=sum(v), t10=t10,
               determinism_diff=diff, log=logs[-1]), open("/root/d3h_q.json", "w"))
