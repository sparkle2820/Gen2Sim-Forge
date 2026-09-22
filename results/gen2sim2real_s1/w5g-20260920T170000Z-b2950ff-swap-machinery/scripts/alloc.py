#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""分层配额能买到多少检出力。

§43 测到翻转集中。这里把「往脆任务挪」算成具体数字：
同样 30 局，按任务的偏离率 r_t 分配，比均匀分配多产生多少翻转。
翻转数越多，同样的真实效应越容易过 p<0.05，等效检出下限越低。
"""
import json
import numpy as np
from math import comb

M = json.load(open("/root/paired_matrix.json"))
B = M["baseline"]
CONDS = [c for c in M if c != "baseline"]
TASKS = ["alph+tom", "cream+but", "stove+moka", "bowl->draw", "mug+L.plate",
         "book->cmpt", "mug+choc", "alph+cream", "2 moka", "mug->micro"]
nC = len(CONDS)
r = np.array([sum(1 for c in CONDS for e in (3*t, 3*t+1, 3*t+2) if M[c][e] != B[e]) / (nC*3)
              for t in range(10)])

print(f"{'任务':14s} {'偏离率 r':>9s} {'均匀 3 局':>9s} {'按 r 分配':>9s} {'取整':>5s}")
n_unif = np.full(10, 3.0)
n_prop = 30 * r / r.sum()
n_int = np.floor(n_prop).astype(int)
while n_int.sum() < 30:            # 余数按小数部分补
    n_int[np.argmax(n_prop - n_int)] += 1
for t in range(10):
    print(f"{TASKS[t]:14s} {r[t]:9.3f} {n_unif[t]:9.1f} {n_prop[t]:9.1f} {n_int[t]:5d}")

f_unif = (n_unif * r).sum()
f_prop = (n_int * r).sum()
print()
print(f"每个条件的预期翻转数：均匀 {f_unif:.2f}   按 r 分配 {f_prop:.2f}   "
      f"提升 {f_prop/f_unif:.2f}×")
print(f"（实测校验：103 次偏离 / {nC} 个条件 = {103/nC:.2f}，与均匀预期 {f_unif:.2f} 吻合）")

def floor_flips(n):
    """n 局下，全部单向翻转需几集才能 p<0.05；返回该集数占 n 的比例。"""
    for k in range(1, n+1):
        if 2.0 / 2**k < 0.05:
            return k, k / n
    return None, None
k30, frac30 = floor_flips(30)
print()
print(f"30 局的检出下限：{k30} 集单向翻转 = {frac30*100:.1f} pp（§33）")
print(f"按 r 分配后，同一真实效应产生的翻转多 {f_prop/f_unif:.2f}×，")
print(f"等效检出下限约 {frac30*100/(f_prop/f_unif):.1f} pp。")
print()
print("⚠ 两条限制：")
print("  1. r_t 用的是同一批数据（过拟合），新条件的损伤未必落在同样的任务上；")
print("  2. 这样测的绝对成功率不再代表整个 suite，只能用于条件之间的比较。")
