import json, os, statistics as st
D = "/home/admin/repos/ConvexWarp-MJ/results/gen2sim2real_s1/w5g-20260920T170000Z-b2950ff-swap-machinery/data"

def j(n): return json.load(open(os.path.join(D, n), encoding="utf-8"))

print("=== m1_ledger_18objects（形状阶段）===")
a = j("m1_ledger_18objects.json")
print(" 类型", type(a).__name__, "条数", len(a))
k = a[0] if isinstance(a, list) else list(a.values())[0]
print(" 首条:", json.dumps(k, ensure_ascii=False)[:400])

print("\n=== m1_paint_ledger（贴图阶段）===")
p = j("m1_paint_ledger.json")
print(" load_seconds:", p.get("load_seconds"))
it = p["items"]
print(" items 条数", len(it), "首条:", json.dumps(it[0] if isinstance(it, list) else list(it.items())[0], ensure_ascii=False)[:300])

print("\n=== c8_ledger / c8_paint_ledger ===")
for n in ("c8_ledger.json", "c8_paint_ledger.json", "c6_swap_ledger.json"):
    d = j(n)
    print(f" {n}: {type(d).__name__} len={len(d)}")
    s = json.dumps(d, ensure_ascii=False)
    print("   ", s[:300])

print("\n=== gate_candidates_box（门禁）===")
g = j("gate_candidates_box.json")
print(" 类型", type(g).__name__, "len", len(g))
print("  ", json.dumps(g if isinstance(g, dict) else g[0], ensure_ascii=False)[:400])

print("\n=== route_retry ===")
print("  ", json.dumps(j("route_retry.json"), ensure_ascii=False)[:400])
