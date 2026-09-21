# -*- coding: utf-8 -*-
"""把碰撞体改写后的质量钉回原值（D8：LIBERO 已有类目沿用其值）。

为什么需要：CoACD 凸包把薄壁器皿的中空处填实，density=100 不变则
mass = density x 体积 随之暴涨（akita_black_bowl 2.29x、porcelain_mug 2.23x）。
不修正的话 C1 同时改了形状和质量两个变量，跌幅无法归因。

做法：只缩放碰撞 geom 的 density，视觉 geom 不动
（robosuite 建场景时会剥掉视觉几何的质量，动它没有意义还会污染 standalone 口径）。
缩放而非写死 <inertial>：保留 CoACD 凸包自身的质量分布，只改总量。
"""
import glob, json, os, sys
import xml.etree.ElementTree as ET
sys.path.insert(0, "/root"); sys.path.insert(0, "/root/cw_pipeline")
from libero_asset_mass import simulated_mass_kg
from libero_swap import CATS, object_dir, BACKUP

LIVE = {"wine_bottle": "wine_bottle.xml", "moka_pot": "moka_pot.xml"}
ASSETS = "/root/openvla-oft/LIBERO/libero/libero/assets"


def collision_geoms(root):
    return [g for b in root.iter("body") for g in b.findall("geom")
            if g.get("group") == "0"]


def fix(xml, target, tol=1e-4, iters=4):
    """按 target/current 缩放碰撞 density。迭代是因为 MuJoCo 的网格体积算法
    才是唯一真源，不能用自己算的体积去推。"""
    for _ in range(iters):
        cur = simulated_mass_kg(xml)["mass_kg"]
        if cur <= 0:
            return None, None
        k = target / cur
        if abs(k - 1.0) < tol:
            break
        tree = ET.parse(xml); root = tree.getroot()
        for g in collision_geoms(root):
            g.set("density", f"{float(g.get('density', '100')) * k:.6f}")
        tree.write(xml, encoding="utf-8", xml_declaration=True)
    return simulated_mass_kg(xml)["mass_kg"], k


out = {}
print(f"{'对象':22s} {'目标 kg':>9s} {'修正后':>9s} {'残差':>9s}")
for name in CATS:
    xmls = sorted(glob.glob(os.path.join(object_dir(name), "*.xml")))
    if name in LIVE:
        xmls = [x for x in xmls if os.path.basename(x) == LIVE[name]]
    for xml in xmls:
        rel = os.path.relpath(xml, ASSETS)
        try:
            target = simulated_mass_kg(os.path.join(BACKUP, rel))["mass_kg"]
            got, _ = fix(xml, target)
        except Exception as e:
            print(f"{name:22s} 跳过: {str(e)[:60]}"); continue
        if got is None:
            print(f"{name:22s} 无碰撞质量，跳过"); continue
        print(f"{name:22s} {target:9.5f} {got:9.5f} {abs(got/target-1)*100:8.3f}%")
        out[rel] = dict(target=target, got=got)
json.dump(out, open("/root/mass_preserve.json", "w"), indent=1)
print("\n写入 /root/mass_preserve.json")
