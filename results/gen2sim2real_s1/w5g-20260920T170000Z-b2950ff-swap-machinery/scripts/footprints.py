#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""量篮子任务里各物体的底面外接尺寸，与篮子内切直径对照。
预测：T1/T2/T8 都是「把**两件**东西放进篮子」，
若两件的底面宽度之和 > 篮子内切直径，就放不下两个。
"""
import os, sys, glob
import numpy as np
sys.path.insert(0, "/root")
src = open("/root/c11_gate.py").read().split("rows = []")[0]
ns = {}; exec(compile(src, "c11_gate", "exec"), ns)
collider_meshes = ns["collider_meshes"]
from libero_swap import object_dir, ASSETS, BACKUP

OBJS = ["alphabet_soup", "tomato_sauce", "cream_cheese", "butter"]
print(f"{'对象':18s} {'底面 X×Y (mm)':>18s} {'外接圆直径':>10s}")
print("-" * 52)
d = {}
for name in OBJS:
    x = sorted(glob.glob(os.path.join(object_dir(name), "*.xml")))[0]
    bx = os.path.join(BACKUP, os.path.relpath(x, ASSETS))
    ms = collider_meshes(bx)
    lo = np.min([m.bounds[0] for m in ms], axis=0)
    hi = np.max([m.bounds[1] for m in ms], axis=0)
    w, h = (hi[0]-lo[0])*1000, (hi[1]-lo[1])*1000
    dia = float(np.hypot(w, h))
    d[name] = (w, h, dia)
    print(f"{name:18s} {w:7.1f} × {h:7.1f} {dia:10.1f}")

print()
print("篮子内切直径：原始 129.2 mm    C11 95.0 mm")
print()
PAIRS = [("T1", "alphabet_soup", "tomato_sauce"),
         ("T2", "cream_cheese", "butter"),
         ("T8", "alphabet_soup", "cream_cheese")]
print(f"{'任务':5s} {'两件':34s} {'宽度和(取较小边)':>16s} {'原始129':>9s} {'C11 95':>8s}")
print("-" * 80)
for t, a, b in PAIRS:
    # 并排放置所需宽度：各取其较小的底面边（可旋转摆放）
    wa = min(d[a][0], d[a][1]); wb = min(d[b][0], d[b][1])
    s = wa + wb
    print(f"{t:5s} {a+' + '+b:34s} {s:16.1f} "
          f"{'放得下' if s < 129.2 else '放不下':>9s} {'放得下' if s < 95.0 else '**放不下**':>8s}")
