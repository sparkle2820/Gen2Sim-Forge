# -*- coding: utf-8 -*-
"""LIBERO 手工碰撞体 vs CoACD 分解的块数分布。

C9 否定了几何类型（mesh vs box），但它用的块数与 CoACD 相同（457 个）。
块数这个维度还没测过。LIBERO 手工碰撞体的块数直觉上少得多，
而多而碎的块会产生大量接触点——这本身可能就是那 30 pp 的来源。
"""
import glob, os, sys, statistics as st
import numpy as np, mujoco
sys.path.insert(0, "/root")
from libero_swap import CATS, object_dir, BACKUP

ASSETS = "/root/openvla-oft/LIBERO/libero/libero/assets"

print(f"{'对象':22s} {'原件块数':>8s} {'类型':>12s} {'CoACD块数':>9s} {'倍数':>6s}")
print("-" * 64)
orig, coacd = [], []
# CoACD 块数取自本轮 standard 档实测（c9_build 日志里的数）
COACD = {"akita_black_bowl": 42, "alphabet_soup": 42, "basket": 42, "black_book": 13,
         "butter": 1, "chefmate_8_frypan": 20, "chocolate_pudding": 2,
         "cream_cheese": 2, "ketchup": 2, "milk": 18, "moka_pot": 20,
         "orange_juice": 9, "plate": 21, "porcelain_mug": 42, "red_coffee_mug": 42,
         "tomato_sauce": 42, "white_yellow_mug": 42, "wine_bottle": 2}
for name in CATS:
    xml = os.path.join(BACKUP, os.path.relpath(
        os.path.join(object_dir(name), name + ".xml"), ASSETS))
    if not os.path.exists(xml):
        continue
    try:
        m = mujoco.MjModel.from_xml_path(xml)
    except Exception:
        continue
    types = {}
    n = 0
    for g in range(m.ngeom):
        if m.geom_group[g] != 0:
            continue
        n += 1
        t = int(m.geom_type[g])
        tn = {6: "box", 7: "mesh", 3: "cyl", 2: "sphere"}.get(t, str(t))
        types[tn] = types.get(tn, 0) + 1
    c = COACD.get(name, 0)
    orig.append(n); coacd.append(c)
    tdesc = ",".join(f"{k}x{v}" for k, v in sorted(types.items()))
    print(f"{name:22s} {n:8d} {tdesc:>12s} {c:9d} {c/max(n,1):5.1f}x")
print("-" * 64)
print(f"{'原件':22s} 中位 {st.median(orig):.0f}  合计 {sum(orig)}")
print(f"{'CoACD':22s} 中位 {st.median(coacd):.0f}  合计 {sum(coacd)}")
print(f"\n块数比（CoACD/原件）中位 "
      f"{st.median([c/max(o,1) for o, c in zip(orig, coacd)]):.1f}x")
