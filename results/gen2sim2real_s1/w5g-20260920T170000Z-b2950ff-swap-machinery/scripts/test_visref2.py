#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用 v2 判据重测：视觉网格 vs 原件碰撞体。
要点检验：alphabet_soup（密封罐）两边都该 ~0；basket/bowl/plate 两边该接近。
"""
import os, sys, glob
import numpy as np
sys.path.insert(0, "/root")
import libero_collision as LC
from libero_swap import object_dir, ASSETS, BACKUP
from clearance2 import clearance
_src = open("/root/c11_gate.py").read().split("rows = []")[0]
_ns = {}; exec(compile(_src, "c11_gate", "exec"), _ns)
collider_meshes = _ns["collider_meshes"]

print(f"{'对象':22s} {'视觉净空':>9s} {'可达%':>6s}  {'原件碰撞净空':>12s} {'可达%':>6s} {'差':>8s}")
print("-" * 74)
for name in ["basket", "akita_black_bowl", "plate", "white_yellow_mug",
             "red_coffee_mug", "porcelain_mug", "chefmate_8_frypan", "moka_pot",
             "butter", "alphabet_soup", "wine_bottle"]:
    x = sorted(glob.glob(os.path.join(object_dir(name), "*.xml")))[0]
    bx = os.path.join(BACKUP, os.path.relpath(x, ASSETS))
    vis = LC.visual_mesh_of(bx)
    if vis is None: print(f"{name:22s} 无视觉"); continue
    cv, rv = clearance([vis]); co, ro = clearance(collider_meshes(bx))
    print(f"{name:22s} {cv*1000:8.1f} mm {rv*100:5.0f}%  {co*1000:11.1f} mm {ro*100:5.0f}% "
          f"{(cv-co)*1000:+7.1f}")
