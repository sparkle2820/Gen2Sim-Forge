#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""只读备份，验证 c11_gate 的解析器与空腔判据。
判据本身的检验：basket 原始碰撞体是 1 底 + 4 墙的开口件（用户已指出），
若量出 ~0% 空腔，就是解析器错了，不是资产错了。
"""
import os, sys, glob
sys.path.insert(0, "/root")
import importlib.util
spec = importlib.util.spec_from_file_location("cg", "/root/c11_gate.py")
# 直接 import 会跑主循环，改为只取函数
src = open("/root/c11_gate.py").read()
src = src.split("rows = []")[0]
ns = {}
exec(compile(src, "c11_gate", "exec"), ns)
collider_meshes, cavity = ns["collider_meshes"], ns["cavity"]
from libero_swap import CATS, object_dir, ASSETS, BACKUP

print(f"{'对象':26s} {'块数':>5s} {'空腔%':>7s} {'高度mm':>8s}  构成")
print("-" * 70)
for name in CATS:
    xs = sorted(glob.glob(os.path.join(object_dir(name), "*.xml")))
    if not xs: continue
    bx = os.path.join(BACKUP, os.path.relpath(xs[0], ASSETS))
    try:
        ms = collider_meshes(bx)
    except Exception as e:
        print(f"{name:26s} 解析失败 {type(e).__name__}: {e}"); continue
    f, h, ns_ = cavity(ms)
    if f is None:
        print(f"{name:26s} {len(ms):5d}   无法判定"); continue
    print(f"{name:26s} {len(ms):5d} {f*100:6.1f}% {h*1000:7.1f}   实体采样 {ns_}/400")
print("-" * 70)
print("自检要点：basket 应有明显空腔（1 底 + 4 墙）；butter 是单个实心 box，应 ~0%。")
