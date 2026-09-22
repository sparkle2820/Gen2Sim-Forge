#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""免费确定性检验 v2：按**场景实际含有的物体**判定受影响任务。

v1 的错：bddl 文件字母序与评测任务序不同，且场景含任务名未提的干扰物。
本版从评测日志取任务序，从 bddl 取每个场景的物体清单，二者按场景名对应。
"""
import os, re, glob, json, sys
sys.path.insert(0, "/root")
from libero_swap import CATS

# 1) 评测任务序（取自基线日志的 MP4 文件名，每 3 集一个任务）
PAT = re.compile(r"episode=(\d+)--success=(True|False)--task=([A-Za-z0-9_]+)")
base = "/root/openvla-oft/experiments/logs/EVAL-libero_10-openvla-2026_09_20-17_30_35.txt"
order = {}
for line in open(base, errors="replace"):
    for m in PAT.finditer(line):
        order[int(m.group(1))] = m.group(3)
tasks = []
for e in range(1, 31):
    t = order[e]
    if t not in tasks: tasks.append(t)

# 2) 每个 bddl 的物体清单
BD = glob.glob("/root/openvla-oft/LIBERO/libero/libero/bddl_files/**/*.bddl", recursive=True)
scenes = {}
for f in BD:
    txt = open(f, errors="replace").read()
    m = re.search(r"\(:objects(.*?)\)\s*\(:", txt, re.S)
    body = m.group(1) if m else txt
    key = os.path.splitext(os.path.basename(f))[0]
    scenes[key] = sorted({c for c in CATS if re.search(r"\b" + re.escape(c) + r"\b", body)})

# 3) 用任务名（MP4 里的截断名）去匹配 bddl 名
def match(tname):
    cand = [k for k in scenes if tname.lower() in k.lower().replace("-", "_")]
    if cand: return sorted(cand, key=len)[0]
    # MP4 名被截断，改用前缀匹配
    cand = [k for k in scenes if k.lower().replace("-", "_").find(tname.lower()[:40]) >= 0]
    return sorted(cand, key=len)[0] if cand else None

M = json.load(open("/root/paired_matrix.json"))
print(f"{'评测序':6s} {'bddl 场景':52s} {'含 CATS 件'}")
print("-" * 118)
tobj = []
for i, t in enumerate(tasks):
    k = match(t)
    objs = scenes.get(k, [])
    tobj.append(objs)
    print(f"T{i+1:<5d} {(k or '未匹配: '+t)[:52]:52s} {', '.join(objs)}")

print()
for cond, changed in (("C3", "tomato_sauce"), ("C5", "milk")):
    if cond not in M: continue
    b, c = M["baseline"], M[cond]
    aff = [i for i in range(10) if changed in tobj[i]]
    un = [i for i in range(10) if changed not in tobj[i]]
    dif_un = sum(1 for i in un for e in (3*i, 3*i+1, 3*i+2) if b[e] != c[e])
    dif_af = sum(1 for i in aff for e in (3*i, 3*i+1, 3*i+2) if b[e] != c[e])
    print(f"=== {cond}：只换 {changed} ===")
    print(f"  受影响任务 T{[i+1 for i in aff]}（{len(aff)*3} 集）：差 {dif_af} 集")
    print(f"  未受影响任务 T{[i+1 for i in un]}（{len(un)*3} 集）：差 {dif_un} 集")
    print(f"  → {'**完全一致**' if dif_un == 0 else '**存在噪声**'}")
    print()
