#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""D2a：只替换 6 件的碰撞体，档位与 C2 完全相同（standard, thr=0.05, cap=42）。

唯一变量是「换哪些件」，不是怎么换。
子集由 pick_subset.py 选出，使各场景的被替换件数与全量件数的相关降到 r=0.039,
从而拆开 §39 的共线（场景件数 vs 房间类型）。
"""
import os, sys, glob, json, time
if os.environ.get("OMP_NUM_THREADS") != "1":
    sys.exit("必须 OMP_NUM_THREADS=1")
sys.path.insert(0, "/root")
import libero_collision as LC
from libero_swap import object_dir

SUB = json.load(open("/root/dose_subsets.json"))["D2a"]
print("D2a 子集:", ", ".join(SUB))
rows = []; t0 = time.time()
for name in SUB:
    for x in sorted(glob.glob(os.path.join(object_dir(name), "*.xml"))):
        t1 = time.time()
        n = LC.rewrite(x, threshold=0.05, seed=0, dry=False)
        print(f"  ↳ {os.path.basename(x):28s} {n} 块  {time.time()-t1:.0f}s", flush=True)
        rows.append(dict(xml=os.path.basename(x), obj=name, hulls=n,
                         secs=round(time.time()-t1, 1)))
json.dump(rows, open("/root/d2a_build.json", "w"), ensure_ascii=False, indent=1)
print(f"\n总耗时 {time.time()-t0:.0f}s，替换 {len(rows)} 个 XML，凸包合计 {sum(r['hulls'] for r in rows)}")
