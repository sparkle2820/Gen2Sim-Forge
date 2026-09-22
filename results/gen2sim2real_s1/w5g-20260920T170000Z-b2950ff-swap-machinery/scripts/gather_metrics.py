#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import json, os, statistics as st
D = "/home/admin/repos/ConvexWarp-MJ/results/gen2sim2real_s1/w5g-20260920T170000Z-b2950ff-swap-machinery/data"
def j(n): return json.load(open(os.path.join(D, n), encoding="utf-8"))

print("=== 形状阶段 (m1_ledger_18objects, 54 seed) ===")
a = j("m1_ledger_18objects.json")
sec = [x["sec"] for x in a]
print(f"  秒/seed  中位 {st.median(sec):.1f}  均值 {st.mean(sec):.1f}  跨度 {min(sec):.1f}–{max(sec):.1f}  合计 {sum(sec)/60:.1f} min")
wt = sum(1 for x in a if x.get("watertight"))
e2 = sum(1 for x in a if x.get("euler") == 2)
b0 = sum(1 for x in a if x.get("boundary") == 0)
nm0 = sum(1 for x in a if x.get("nonmanifold") == 0)
print(f"  watertight {wt}/54   euler==2 {e2}/54   boundary==0 {b0}/54   nonmanifold==0 {nm0}/54")
print(f"  watertight AND euler==2: {sum(1 for x in a if x.get('watertight') and x.get('euler')==2)}/54")
# 逐件：三个 seed 里至少一个干净
byobj = {}
for x in a: byobj.setdefault(x["obj"], []).append(x)
ok = sum(1 for o, v in byobj.items() if any(z.get("watertight") and z.get("euler") == 2 for z in v))
print(f"  逐件「3 seed 中至少 1 个 watertight+euler2」: {ok}/{len(byobj)}")
print("  未达标的件:", ", ".join(sorted(o for o, v in byobj.items()
      if not any(z.get("watertight") and z.get("euler") == 2 for z in v))))
print(f"  面数 中位 {st.median([x['faces'] for x in a]):,.0f}")

print("\n=== 贴图阶段 ===")
p = j("m1_paint_ledger.json"); it = p["items"]
s2 = [x["seconds"] for x in it]
print(f"  权重加载一次性 {p['load_seconds']:.1f}s = {p['load_seconds']/60:.1f} min")
print(f"  秒/件 中位 {st.median(s2):.1f}  均值 {st.mean(s2):.1f}  合计 {sum(s2)/60:.1f} min  成功 {sum(1 for x in it if x.get('ok'))}/{len(it)}")
c8 = j("c8_paint_ledger.json"); s3 = [x["seconds"] for x in c8]
print(f"  C8 重跑：中位 {st.median(s3):.1f}s  成功 {sum(1 for x in c8 if x.get('ok'))}/{len(c8)}")

print("\n=== 落定门禁 ===")
g = j("gate_candidates_box.json")
newfail = [k for k, v in g.items() if not v["new"].get("settled_tight")]
oldfail = [k for k, v in g.items() if not v["old"].get("settled_tight")]
print(f"  原件通过 {len(g)-len(oldfail)}/{len(g)}   工厂件通过 {len(g)-len(newfail)}/{len(g)}")
print(f"  工厂件未过: {', '.join(sorted(newfail)) if newfail else '（无）'}")
rr = j("route_retry.json")
print(f"  分流重试 {len(rr)} 件: {', '.join(sorted(rr))}")
for k, v in rr.items():
    good = [r for r, d in v["rungs"].items() if d.get("settled_tight")]
    print(f"    {k:16s} 目标 {v.get('protocol_target'):14s} 救回于 {good[0] if good else '未救回'}")
