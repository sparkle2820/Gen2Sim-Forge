#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""单件损伤概率 q 的最大似然拟合。

模型：各被替换件的损伤独立，场景含 n 件时 P(该集失败) = 1-(1-q)^n。
只在**基线成功**的集上统计（基线 29/30，去掉那 1 集）。
q 就是「每替换一件资产，下游任务失败概率增加多少」——正是交付口径里的失败率。

这不是因果证明：件数与房间类型共线（§39）。q 是在独立假设下的描述性拟合。
"""
import json, re, os, glob, sys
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
N = np.array([len(scenes.get(match(t), [])) for t in tasks])

M = json.load(open("/root/paired_matrix.json"))
B = M["baseline"]

def loglik(q, cond, nvec):
    ll = 0.0
    for i in range(10):
        n = nvec[i]
        pf = 1 - (1 - q) ** n
        pf = min(max(pf, 1e-9), 1 - 1e-9)
        for e in (3*i, 3*i+1, 3*i+2):
            if not B[e]: continue           # 只在基线成功的集上算
            ll += np.log(1 - pf) if M[cond][e] else np.log(pf)
    return ll

qs = np.linspace(1e-4, 0.999, 4000)
print(f"{'条件':6s} {'q̂':>7s} {'95% 区间':>16s} {'解读（单件损伤概率）'}")
print("-" * 76)
out = {}
for cond, label in (("C2", "仅换碰撞体"), ("C9", "全 OBB"), ("C10", "选择性平面化"),
                    ("C6", "几何+贴图+碰撞"), ("C3", "1 件全量(tomato)"), ("C5", "1 件全量(milk)")):
    if cond not in M: continue
    # C3/C5 只改了一件：场景里「被替换件数」是 0 或 1
    if cond == "C3":
        nv = np.array([1 if "tomato_sauce" in scenes.get(match(t), []) else 0 for t in tasks])
    elif cond == "C5":
        nv = np.array([1 if "milk" in scenes.get(match(t), []) else 0 for t in tasks])
    else:
        nv = N
    ll = np.array([loglik(q, cond, nv) for q in qs])
    k = int(np.argmax(ll)); qhat = qs[k]
    lo = qs[np.argmax(ll >= ll[k] - 1.92)]
    hi = qs[len(ll) - 1 - np.argmax(ll[::-1] >= ll[k] - 1.92)]
    out[cond] = dict(q=round(float(qhat), 4), lo=round(float(lo), 4), hi=round(float(hi), 4))
    print(f"{cond:6s} {qhat:7.3f} {('['+format(lo,'.3f')+', '+format(hi,'.3f')+']'):>16s}  {label}")

print()
print("对照：若 q 恒定，全量替换 18 件下各任务的预期成功率")
q = out["C2"]["q"]
print(f"  用 C2 的 q̂={q:.3f}：")
for i, t in enumerate(tasks):
    pf = 1 - (1 - q) ** N[i]
    obs = sum(M["C2"][e] for e in (3*i, 3*i+1, 3*i+2))
    b = sum(B[e] for e in (3*i, 3*i+1, 3*i+2))
    print(f"   T{i+1:<2d} n={N[i]}  预期成功 {b*(1-pf):.1f}/3   实测 {obs}/3")
json.dump(out, open("/root/perobj_q.json", "w"), indent=1)
