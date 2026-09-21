# -*- coding: utf-8 -*-
"""墙钟代价到底来自哪里？

C5 换 1 件（9 块凸包）用了 19 分钟；C4 换 18 件（含 4 件 150 块）用了 24 分钟；
基线 7 分 09 秒。1 件 9 块 = 2.7x，18 件 458+ 块 = 3.4x——不成比例。
说明代价来源不是「凸包总数」。

候选：
  A. 只要场景里出现 type=mesh 的碰撞几何，MuJoCo 就走更贵的碰撞路径（阶跃而非渐变）
  B. 失败局跑满 max_steps（520 步）而成功局提前结束，所以墙钟随成功率下降而上升
B 很容易验：把各轮的成功局数与墙钟放一起看。
"""
import re, subprocess, sys

RUNS = [
    ("基线  libero_10", "/root/m2_smoke10_20260920_173024.log", 29),
    ("C1b  18件旧口径", "/root/m2_c1b_20260920_182257.log", 17),
    ("C2   18件协议",   "/root/m2_c2_20260921_034538.log", 20),
    ("C3   1件tomato",  "/root/m2_c3_20260921_042039.log", 28),
    ("C4   18件+分流",  "/root/m2_c4_20260921_062821.log", 20),
    ("C5   1件milk",    "/root/m2_c5_20260921_071429.log", 27),
]


def span(path):
    """日志首末时间戳之差（秒）。rich logger 写的是 MM/DD [HH:MM:SS]。"""
    try:
        txt = open(path, errors="ignore").read()
    except OSError:
        return None
    ts = re.findall(r"\d\d/\d\d \[(\d\d):(\d\d):(\d\d)\]", txt)
    if len(ts) < 2:
        return None
    to_s = lambda t: int(t[0]) * 3600 + int(t[1]) * 60 + int(t[2])
    a, b = to_s(ts[0]), to_s(ts[-1])
    if b < a:
        b += 24 * 3600
    return b - a


print(f"{'轮次':18s} {'成功':>5s} {'失败':>5s} {'墙钟 s':>8s} {'倍数':>6s} "
      f"{'每失败局增量 s':>14s}")
base_s = base_f = None
for label, path, succ in RUNS:
    sec = span(path)
    if sec is None:
        print(f"{label:18s} 日志不可读或无时间戳"); continue
    fail = 30 - succ
    if base_s is None:
        base_s, base_f = sec, fail
        print(f"{label:18s} {succ:5d} {fail:5d} {sec:8d} {'1.00x':>6s} {'—':>14s}")
        continue
    ratio = sec / base_s
    extra = (sec - base_s) / (fail - base_f) if fail != base_f else float("nan")
    print(f"{label:18s} {succ:5d} {fail:5d} {sec:8d} {ratio:5.2f}x {extra:14.1f}")
