#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""免费的确定性检验：单件替换条件中，**未受影响的任务**必须与基线逐集相同。

C3 只换 tomato_sauce（只出现在 T1），C5 只换 milk。
若评测确定性，这些条件在不含该件的任务上应与基线逐集一致。
任何不一致 = 运行噪声，直接给出噪声底。
"""
import json
M = json.load(open("/root/paired_matrix.json"))
TASKS = ["alph+tom", "cream+but", "stove+moka", "bowl->draw", "mug+L.plate",
         "book->cmpt", "mug+choc", "alph+cream", "2 moka", "mug->micro"]
# 各条件改动的件 → 受影响的任务下标
AFFECT = {"C3": ([0], "tomato_sauce 只在 T1"),
          "C5": ([], "milk 不在 libero_10 任一任务中（待核）")}

for cond, (aff, note) in AFFECT.items():
    if cond not in M: continue
    b, c = M["baseline"], M[cond]
    print(f"=== {cond} vs baseline  （{note}）===")
    tot_un = dif_un = 0
    for t in range(10):
        eps = [3*t, 3*t+1, 3*t+2]
        d = [e for e in eps if b[e] != c[e]]
        tag = "受影响" if t in aff else "未受影响"
        if t not in aff:
            tot_un += 3; dif_un += len(d)
        mark = f"  ← 差 {len(d)} 集: {[e+1 for e in d]}" if d else ""
        print(f"  T{t+1:<2d} {TASKS[t]:12s} {tag:8s} 基线 {sum(b[e] for e in eps)}/3  "
              f"{cond} {sum(c[e] for e in eps)}/3{mark}")
    print(f"  → 未受影响的 {tot_un} 集中，有 {dif_un} 集不一致")
    if dif_un == 0:
        print(f"     **完全一致** → 该条件下评测可复现，未受影响任务无运行噪声")
    else:
        print(f"     **存在噪声** → 噪声底至少 {dif_un}/{tot_un} = {dif_un/tot_un*100:.1f}%")
    print()
