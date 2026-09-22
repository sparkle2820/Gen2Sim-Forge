#!/usr/bin/env python3
# 查 "542 box + 14 mesh" 是统计了什么：18 件？全部 object xml？还是含场景家具？
import os, glob, sys
import xml.etree.ElementTree as ET
sys.path.insert(0, "/root")
from libero_swap import CATS, object_dir, ASSETS, BACKUP

def count(p):
    try: t = ET.parse(p)
    except Exception: return {}
    k = {}
    for g in t.getroot().iter("geom"):
        if g.get("group") == "1" or "visual" in (g.get("class") or ""): continue
        if g.get("group") == "0" or "collision" in (g.get("class") or ""):
            ty = g.get("type") or "mesh"; k[ty] = k.get(ty, 0) + 1
    return k

def agg(paths, label):
    tot = {}; n = 0
    for p in paths:
        c = count(p)
        if not c: continue
        n += 1
        for a, b in c.items(): tot[a] = tot.get(a, 0) + b
    s = " + ".join(f"{v}×{a}" for a, v in sorted(tot.items(), key=lambda kv: -kv[1]))
    print(f"{label:44s} 文件 {n:3d}   {s}   合计 {sum(tot.values())}")
    return tot

# A. 我的 18 件
a = [sorted(glob.glob(os.path.join(object_dir(n), "*.xml")))[0]
     for n in CATS if glob.glob(os.path.join(object_dir(n), "*.xml"))]
agg([os.path.join(BACKUP, os.path.relpath(p, ASSETS)) for p in a], "A. CATS 18 件（备份）")

# B. assets 下所有 xml
allx = sorted(glob.glob(os.path.join(BACKUP, "**", "*.xml"), recursive=True))
agg(allx, "B. 备份里所有 xml")

# C. 按目录分组，看家具/固定件占多少
groups = {}
for p in allx:
    rel = os.path.relpath(p, BACKUP)
    top = rel.split(os.sep)[0]
    groups.setdefault(top, []).append(p)
print()
for top in sorted(groups):
    t = {}
    for p in groups[top]:
        for k2, v in count(p).items(): t[k2] = t.get(k2, 0) + v
    if sum(t.values()) == 0: continue
    print(f"   {top:40s} {sum(t.values()):5d}  ({len(groups[top])} xml)")
