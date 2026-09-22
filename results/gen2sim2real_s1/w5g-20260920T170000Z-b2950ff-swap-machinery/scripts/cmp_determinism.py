#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""比对确定性重跑与原基线的逐集结果。30/30 一致则配对框架成立。"""
import re, sys, glob, json
PAT = re.compile(r"episode=(\d+)--success=(True|False)--task=([A-Za-z0-9_]+)")
def parse(p):
    out = {}
    for line in open(p, errors="replace"):
        for m in PAT.finditer(line):
            out[int(m.group(1))] = (m.group(2) == "True", m.group(3))
    return out

BASE = "/root/openvla-oft/experiments/logs/EVAL-libero_10-openvla-2026_09_20-17_30_35.txt"
new = sorted(glob.glob("/root/m2_d1_*.log"))
if not new:
    sys.exit("未找到 D1 日志")
a, b = parse(BASE), parse(new[-1])
common = sorted(set(a) & set(b))
diff = [e for e in common if a[e][0] != b[e][0]]
print(f"原基线 {sum(1 for e in a if a[e][0])}/{len(a)}   重跑 {sum(1 for e in b if b[e][0])}/{len(b)}")
print(f"可比集数 {len(common)}   不一致 {len(diff)}")
if diff:
    print("不一致的集:")
    for e in diff:
        print(f"  ep{e:2d} {a[e][1][:44]:46s} 原 {a[e][0]} → 新 {b[e][0]}")
    print("\n→ 评测**不可复现**：部分翻转是运行噪声，配对 p 值偏乐观，需要用重复运行估计噪声底。")
else:
    print("\n→ 评测**完全可复现**：条件之间的每一次翻转都是真实资产效应，配对框架成立，")
    print("   McNemar 作为对「抽到哪 30 个初始状态」的随机化检验仍然有效。")
json.dump(dict(base=[a[e][0] for e in common], rerun=[b[e][0] for e in common],
               n_diff=len(diff)), open("/root/determinism.json", "w"))
