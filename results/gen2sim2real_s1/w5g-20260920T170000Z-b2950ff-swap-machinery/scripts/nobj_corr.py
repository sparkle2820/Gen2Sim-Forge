#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""场景内被替换件数 与 成功率跌幅 的关系（置换检验）。

用已有数据即可测：全量替换条件下，场景含的 CATS 件越多 = 改动越多。
n=10 个任务，用置换检验而非正态假设。
注意混淆：客厅场景既物件多、又都涉及篮子。故这是相关不是因果。
"""
import json, re, os, glob, sys, itertools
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
        {c for c in CATS if re.search(r"\b" + re.escape(c) + r"\b", body)})
def match(t):
    cand = [k for k in scenes if t.lower()[:40] in k.lower().replace("-", "_")]
    return sorted(cand, key=len)[0] if cand else None

M = json.load(open("/root/paired_matrix.json"))
nobj = np.array([len(scenes.get(match(t), [])) for t in tasks], float)

def perm_r(x, y, n=200000, seed=0):
    r = np.corrcoef(x, y)[0, 1]
    rng = np.random.default_rng(seed)
    cnt = 0
    for _ in range(n):
        if abs(np.corrcoef(x, rng.permutation(y))[0, 1]) >= abs(r) - 1e-12:
            cnt += 1
    return r, (cnt + 1) / (n + 1)

print(f"{'':5s} {'场景件数':>6s}  " + "".join(f"{c:>8s}" for c in ("baseline", "C2", "C9", "C10", "C6")))
drops = {}
for c in ("C2", "C9", "C10", "C6"):
    drops[c] = []
for i, t in enumerate(tasks):
    eps = [3*i, 3*i+1, 3*i+2]
    b = sum(M["baseline"][e] for e in eps)
    row = f"T{i+1:<4d} {int(nobj[i]):6d}  {b:8d}"
    for c in ("C2", "C9", "C10", "C6"):
        v = sum(M[c][e] for e in eps); row += f"{v:8d}"
        drops[c].append(b - v)
    print(row)

print()
print(f"{'条件':6s} {'跌幅合计':>8s} {'Pearson r':>10s} {'置换 p':>9s}")
for c in ("C2", "C9", "C10", "C6"):
    d = np.array(drops[c], float)
    r, p = perm_r(nobj, d, n=50000)
    print(f"{c:6s} {int(d.sum()):8d} {r:10.3f} {p:9.4f}")
print()
print("场景件数:", [int(v) for v in nobj])
print("注：客厅场景既物件多、又都涉及篮子，二者混淆；这是相关不是因果。")
