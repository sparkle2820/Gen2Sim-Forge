#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""为剂量-反应实验选替换子集。

目的：拆开 §39 的共线（场景件数 vs 房间类型）。
做法：跨全部场景替换一个子集，每个条件仍跑完整 30 集，
且**同一个场景会以不同的被替换件数出现** —— 共线因此被打破。

两个条件嵌套（D2a ⊂ D2b ⊂ 全量），构成干净的剂量序列：
  k=0（基线 29/30）→ D2a(6 件) → D2b(12 件) → C2(18 件, 20/30)
候选子集按「让各场景的被替换件数尽量分散」挑，不是纯随机。
"""
import os, re, glob, sys, json, itertools, random
import numpy as np
sys.path.insert(0, "/root")
from libero_swap import CATS

PAT = re.compile(r"episode=(\d+)--success=(True|False)--task=([A-Za-z0-9_]+)")
base = "/root/openvla-oft/experiments/logs/EVAL-libero_10-openvla-2026_09_20-17_30_35.txt"
order = {}
for line in open(base, errors="replace"):
    for m in PAT.finditer(line):
        order[int(m.group(1))] = m.group(3)
tasks = []
for e in range(1, 31):
    if order[e] not in tasks: tasks.append(order[e])
scenes = {}
for f in glob.glob("/root/openvla-oft/LIBERO/libero/libero/bddl_files/**/*.bddl", recursive=True):
    txt = open(f, errors="replace").read()
    m = re.search(r"\(:objects(.*?)\)\s*\(:", txt, re.S)
    body = m.group(1) if m else txt
    scenes[os.path.splitext(os.path.basename(f))[0]] = sorted(
        {c for c in CATS if re.search(r"\b"+re.escape(c)+r"\b", body)})
def match(t):
    c = [k for k in scenes if t.lower()[:40] in k.lower().replace("-", "_")]
    return sorted(c, key=len)[0] if c else None
TOBJ = [scenes.get(match(t), []) for t in tasks]
FULL = np.array([len(o) for o in TOBJ])

def spread(sub):
    """该子集下各任务的被替换件数；要的是分散度大且与 FULL 不成比例。"""
    k = np.array([len(set(o) & sub) for o in TOBJ], float)
    # 与全量件数的相关系数越低越好（共线被打破的程度）
    r = abs(np.corrcoef(k, FULL)[0, 1]) if k.std() > 0 else 1.0
    return k, k.std(), r

rng = random.Random(7)
best6 = best12 = None
for _ in range(60000):
    s6 = set(rng.sample(CATS, 6))
    k6, sd6, r6 = spread(s6)
    if k6.min() < 1:            # 每个场景至少换 1 件，否则该任务无信息
        continue
    score = sd6 - 1.4 * r6
    if best6 is None or score > best6[0]:
        best6 = (score, s6, k6, sd6, r6)
_, S6, K6, SD6, R6 = best6
for _ in range(60000):
    rest = [c for c in CATS if c not in S6]
    s12 = S6 | set(rng.sample(rest, 6))       # 嵌套
    k12, sd12, r12 = spread(s12)
    score = sd12 - 1.4 * r12
    if best12 is None or score > best12[0]:
        best12 = (score, s12, k12, sd12, r12)
_, S12, K12, SD12, R12 = best12

print("D2a（6 件）:", ", ".join(sorted(S6)))
print("D2b（12 件，含 D2a）:", ", ".join(sorted(S12)))
print()
print(f"{'':5s} {'场景':46s} {'全量':>5s} {'D2a':>5s} {'D2b':>5s}")
for i, t in enumerate(tasks):
    print(f"T{i+1:<4d} {(match(t) or t)[:46]:46s} {int(FULL[i]):5d} {int(K6[i]):5d} {int(K12[i]):5d}")
print()
print(f"与全量件数的相关：D2a r={R6:.3f}   D2b r={R12:.3f}  （越低越能拆开共线）")
print(f"分散度 std：全量 {FULL.std():.2f}   D2a {SD6:.2f}   D2b {SD12:.2f}")
q = 0.105
for nm, k in (("D2a", K6), ("D2b", K12), ("全量", FULL)):
    exp = sum(3 * (1-q)**x for x in k) * (29/30)
    print(f"  q=0.105 下 {nm} 预期成功 ≈ {exp:.1f}/30")
json.dump({"D2a": sorted(S6), "D2b": sorted(S12),
           "k_D2a": [int(x) for x in K6], "k_D2b": [int(x) for x in K12],
           "k_full": [int(x) for x in FULL]},
          open("/root/dose_subsets.json", "w"), ensure_ascii=False, indent=1)
