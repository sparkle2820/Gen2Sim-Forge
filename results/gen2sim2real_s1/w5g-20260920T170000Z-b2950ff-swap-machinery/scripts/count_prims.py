#!/usr/bin/env python3
# 逐件统计原始碰撞体的基元构成，对照工厂 CoACD 的凸包数。
# "542 box / 18 件 ≈ 30 个/件" 是平均数；已知 butter 原始只有 1 个 box，
# 分布若极不均匀，C11 的设计依据就要改。
import os, sys, glob, statistics as st
import xml.etree.ElementTree as ET
sys.path.insert(0, "/root")
from libero_swap import CATS, object_dir, ASSETS, BACKUP

def count(xml_path):
    t = ET.parse(xml_path); r = t.getroot()
    kinds = {}
    for g in r.iter("geom"):
        grp = g.get("group"); cls = g.get("class") or ""
        if grp == "1" or "visual" in cls:
            continue
        if grp == "0" or "collision" in cls:
            k = g.get("type") or "mesh"
            kinds[k] = kinds.get(k, 0) + 1
    return kinds, sum(kinds.values())

print(f"{'对象':26s} {'原始碰撞体构成':30s} {'总数':>5s}  {'活':>4s} 状态")
print("-" * 78)
tot = {}; counts = []; diff = 0
for name in CATS:
    d = object_dir(name)
    xmls = sorted(glob.glob(os.path.join(d, "*.xml")))
    if not xmls:
        print(f"{name:26s} （无 xml）"); continue
    x = xmls[0]
    bx = os.path.join(BACKUP, os.path.relpath(x, ASSETS))
    if not os.path.exists(bx):
        print(f"{name:26s} （备份缺 {os.path.relpath(x, ASSETS)}）"); continue
    kinds, n = count(bx)
    lk, ln = count(x)
    same = "还原" if (kinds == lk) else "**未还原**"
    if kinds != lk: diff += 1
    desc = " + ".join(f"{v}×{k}" for k, v in sorted(kinds.items(), key=lambda kv: -kv[1]))
    print(f"{name:26s} {desc:30s} {n:5d}  {ln:4d} {same}")
    counts.append((name, n))
    for k, v in kinds.items(): tot[k] = tot.get(k, 0) + v

print("-" * 78)
print(f"{'合计':26s} {' + '.join(f'{v}×{k}' for k,v in sorted(tot.items(), key=lambda kv:-kv[1])):30s} {sum(tot.values()):5d}")
v = sorted(n for _, n in counts)
print(f"\n逐件基元数（升序）: {v}")
print(f"  中位 {st.median(v):.1f}   均值 {st.mean(v):.1f}   最小 {min(v)}   最大 {max(v)}")
print(f"  ≤3 个: {sum(1 for x in v if x<=3)}/{len(v)}    ≤6 个: {sum(1 for x in v if x<=6)}/{len(v)}    ≥20 个: {sum(1 for x in v if x>=20)}/{len(v)}")
print(f"\n资产状态: {len(counts)-diff}/{len(counts)} 件与备份一致" + ("" if diff == 0 else f"  ← {diff} 件未还原，必须先 restore"))
print("\n逐件明细（升序）:")
for nm, n in sorted(counts, key=lambda t: t[1]):
    print(f"  {n:4d}  {nm}")
