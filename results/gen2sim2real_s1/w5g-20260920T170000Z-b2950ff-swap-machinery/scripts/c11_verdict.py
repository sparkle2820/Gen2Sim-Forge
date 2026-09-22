#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""C11 判读：配对检验 + 对 §36 预先登记预测的检验。

预测（写于评测之前，decision.md §36）：
  内部净空 basket 64.6 -> 47.5 mm（内切直径 129.2 -> 95.0）；
  三个篮子任务并排需宽 T1 124.6、T8 105.1、T2 82.2 mm。
  → C11 应在 T1 与 T8 上掉，在 T2 上不掉。
检验力只在方向：逐任务 3 集远在 20 pp 检出下限以下（§33）。
"""
import re, glob, json, sys
from math import comb

PAT = re.compile(r"episode=(\d+)--success=(True|False)--task=([A-Za-z0-9_]+)")
def parse(p):
    out = {}
    for line in open(p, errors="replace"):
        for m in PAT.finditer(line):
            out[int(m.group(1))] = (m.group(2) == "True", m.group(3))
    return out

def mcnemar(a, b):
    w = sum(1 for x, y in zip(a, b) if x and not y)
    g = sum(1 for x, y in zip(a, b) if y and not x)
    n = w + g
    p = 1.0 if n == 0 else min(1.0, sum(comb(n, i) for i in range(min(w, g)+1)) / 2**n * 2)
    return w, g, p

M = json.load(open("/root/paired_matrix.json"))
logs = sorted(glob.glob("/root/m2_c11_*.log"))
if not logs:
    sys.exit("未找到 C11 日志")
d = parse(logs[-1])
if len(d) != 30:
    print(f"⚠ C11 只解析到 {len(d)} 集，未跑完？")
v11 = [d[e][0] for e in sorted(d)]
M["C11"] = v11
json.dump(M, open("/root/paired_matrix.json", "w"))

print(f"C11 = {sum(v11)}/30 = {sum(v11)/30*100:.1f} %")
print()
print("=== 配对检验 ===")
print(f"{'对比':22s} {'差值':>6s} {'退':>4s} {'改':>4s} {'翻转':>5s} {'p':>8s}  判定")
for other in ("baseline", "C2", "C10", "C9"):
    if other not in M: continue
    w, g, p = mcnemar(M[other], v11)
    sig = "显著" if p < 0.05 else ("边缘" if p < 0.10 else "不可分辨")
    print(f"{other+' → C11':22s} {sum(v11)-sum(M[other]):+6d} {w:4d} {g:4d} {w+g:5d} {p:8.4f}  {sig}")

print()
print("=== §36 预先登记预测的检验 ===")
TASKS = [("T1", "alph+tom -> basket", 124.6, "掉"), ("T2", "cream+butter -> basket", 82.2, "不掉"),
         ("T3", "stove + moka", None, None), ("T4", "bowl -> drawer", None, None),
         ("T5", "2 mugs -> 2 plates", None, None), ("T6", "book -> caddy", None, None),
         ("T7", "mug + choc", None, None), ("T8", "alph+cream -> basket", 105.1, "掉"),
         ("T9", "2 moka pots", None, None), ("T10", "mug -> microwave", None, None)]
print(f"{'':5s} {'任务':24s} {'需宽mm':>7s} {'预测':>5s} {'基线':>6s} {'C2':>6s} {'C10':>6s} {'C11':>6s}  结果")
hit = miss = 0
for i, (tid, nm, need, pred) in enumerate(TASKS):
    eps = [3*i, 3*i+1, 3*i+2]
    b = sum(1 for e in eps if M["baseline"][e]); c2 = sum(1 for e in eps if M["C2"][e])
    c10 = sum(1 for e in eps if M["C10"][e]); c11 = sum(1 for e in eps if v11[e])
    res = ""
    if pred == "掉":
        ok = c11 < b
        res = "预测命中" if ok else "**预测落空**"
        hit += ok; miss += (not ok)
    elif pred == "不掉":
        ok = c11 >= b - 1
        res = "预测命中" if ok else "**预测落空**"
        hit += ok; miss += (not ok)
    print(f"{tid:5s} {nm:24s} {('%.1f'%need) if need else '—':>7s} {pred or '—':>5s} "
          f"{b:4d}/3 {c2:4d}/3 {c10:4d}/3 {c11:4d}/3  {res}")
print(f"\n三条登记预测：命中 {hit}/3，落空 {miss}/3")
print("注意：逐任务 3 集，单条方向不构成证据；三条同时命中才算与预测相容。")
