# -*- coding: utf-8 -*-
"""按形状类目汇总 54 个 seed——「哪类对象生成得好」是工厂该有的先验。

前四片已经看出规律：扁平/薄壁/多孔的差，紧凑实体的好。这里用全量数据验证，
并给出每件的干净率，供 M1.2 的拒收原因台账与类目先验表使用。
"""
import json, statistics as st
from collections import defaultdict

rows = json.load(open("/root/m1_ledger.json", encoding="utf-8"))

# 形状分类：按几何性质，不按语义。依据是本轮实测的规律。
SHAPE = {
    "紧凑实体": ["butter", "cream_cheese", "chocolate_pudding", "alphabet_soup",
                 "tomato_sauce", "ketchup", "milk", "orange_juice", "black_book"],
    "薄壁容器": ["akita_black_bowl", "basket", "porcelain_mug", "red_coffee_mug",
                 "white_yellow_mug", "plate", "chefmate_8_frypan"],
    "带柄多孔": ["moka_pot", "wine_bottle"],
}
cat_of = {o: c for c, objs in SHAPE.items() for o in objs}

per_obj = defaultdict(list)
for r in rows:
    per_obj[r["obj"]].append(r)

print(f"{'类目':10s} {'对象':20s} {'干净':>5s} {'面数中位':>10s} {'euler':>16s}")
print("-" * 70)
cat_clean = defaultdict(lambda: [0, 0])
for cat in SHAPE:
    for obj in sorted(SHAPE[cat]):
        rs = per_obj.get(obj)
        if not rs:
            continue
        clean = sum(1 for r in rs if r["watertight"] and r["euler"] == 2)
        cat_clean[cat][0] += clean
        cat_clean[cat][1] += len(rs)
        eulers = ",".join(str(r["euler"]) for r in rs)
        print(f"{cat:10s} {obj:20s} {clean}/{len(rs):<3d} "
              f"{int(st.median(r['faces'] for r in rs)):10,d} {eulers:>16s}")
print("-" * 70)
for cat, (c, n) in cat_clean.items():
    print(f"{cat:10s} 合计 {c}/{n} = {c/n*100:.0f}% 首过干净")

bad = [o for o, rs in per_obj.items()
       if not any(r["watertight"] and r["euler"] == 2 for r in rs)]
print(f"\n三个 seed 全部不干净的对象（{len(bad)} 件）: {sorted(bad)}")
print("注：视觉网格水密性记为数据不设门（LIBERO 自己 47 件也都不水密）；")
print("    真正判死的是碰撞件与八道门禁。此表用于类目先验与拒收原因分析。")
