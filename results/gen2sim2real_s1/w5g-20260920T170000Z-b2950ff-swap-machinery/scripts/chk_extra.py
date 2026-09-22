import os, sys, glob
import xml.etree.ElementTree as ET
sys.path.insert(0, "/root")
from libero_swap import object_dir, ASSETS, BACKUP
def cnt(p):
    t = ET.parse(p); k = {}
    for g in t.getroot().iter("geom"):
        if g.get("group") == "1" or "visual" in (g.get("class") or ""): continue
        if g.get("group") == "0" or "collision" in (g.get("class") or ""):
            ty = g.get("type") or "mesh"; k[ty] = k.get(ty, 0) + 1
    return k
for obj, fn in [("moka_pot", "moka_pot.xml"), ("moka_pot", "moka_pot_handle.xml"),
                ("wine_bottle", "wine_bottle.xml"), ("wine_bottle", "wine_bottle_red_main.xml")]:
    x = os.path.join(object_dir(obj), fn)
    bx = os.path.join(BACKUP, os.path.relpath(x, ASSETS))
    if not os.path.exists(bx):
        print(f"{fn:28s} 备份缺失"); continue
    k = cnt(bx)
    print(f"{fn:28s} 原始碰撞 {sum(k.values()):3d}  {k}")
