# -*- coding: utf-8 -*-
"""从横向的 41 资产统一扫描表里取每件的最优阈值（minimum_hausdorff_threshold）。
程序读取而非手抄——18 个浮点数手抄一定会错一个。
"""
import csv, json, sys
CATS = """akita_black_bowl alphabet_soup basket black_book butter chefmate_8_frypan
chocolate_pudding cream_cheese ketchup milk moka_pot orange_juice plate
porcelain_mug red_coffee_mug tomato_sauce white_yellow_mug wine_bottle""".split()
out, miss = {}, []
with open("/home/admin/h3_ship/asset_summary.csv", newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        if row["asset"] in CATS:
            out[row["asset"]] = float(row["minimum_hausdorff_threshold"])
miss = [c for c in CATS if c not in out]
json.dump(out, open("/home/admin/h3_ship/thresholds_horizontal.json", "w"), indent=1)
for k, v in sorted(out.items()):
    print(f"  {k:22s} {v:g}")
print("覆盖", len(out), "/", len(CATS), "缺:", miss or "无")
