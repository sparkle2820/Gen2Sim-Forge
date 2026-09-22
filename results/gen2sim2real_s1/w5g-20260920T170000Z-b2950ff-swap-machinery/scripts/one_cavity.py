#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""单件空腔检查（构建仍在跑时只看已完成的件）。"""
import os, sys, glob
sys.path.insert(0, "/root")
src = open("/root/c11_gate.py").read().split("rows = []")[0]
ns = {}
exec(compile(src, "c11_gate", "exec"), ns)
collider_meshes, cavity = ns["collider_meshes"], ns["cavity"]
from libero_swap import object_dir, ASSETS, BACKUP

for name in sys.argv[1:]:
    xs = sorted(glob.glob(os.path.join(object_dir(name), "*.xml")))
    if not xs:
        print(f"{name}: 无 xml"); continue
    x = xs[0]; bx = os.path.join(BACKUP, os.path.relpath(x, ASSETS))
    mo = collider_meshes(bx); mc = collider_meshes(x)
    fo, ho, so = cavity(mo); fc, hc, sc = cavity(mc)
    vo = sum(float(m.volume) for m in mo) * 1e6
    vc = sum(float(m.volume) for m in mc) * 1e6
    print(f"{name}")
    print(f"  原始  {len(mo):3d} 块  空腔 {fo*100:5.1f}%  体积和 {vo:8.1f} cm3  实体采样 {so}/400")
    print(f"  C11   {len(mc):3d} 块  空腔 {fc*100:5.1f}%  体积和 {vc:8.1f} cm3  实体采样 {sc}/400")
    if fo > 0.05 and fc < fo * 0.5:
        print(f"  → **空腔被填死**（{fo*100:.1f}% → {fc*100:.1f}%）")
    elif fo > 0.05 and fc < fo * 0.8:
        print(f"  → 空腔变浅（{fo*100:.1f}% → {fc*100:.1f}%）")
    else:
        print(f"  → 空腔保住")
