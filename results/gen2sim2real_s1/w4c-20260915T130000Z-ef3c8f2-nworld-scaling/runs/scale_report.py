import json
d = json.load(open("/root/scale/scale_n.json"))
rows = [r for r in d["rows"] if "ms_per_control_chunk" in r]
keys = ["1_step", "6_gs_roundtrip", "7_composite", "4_raster", "5_readback",
        "3_transform", "2_state"]
print(f"{'N':>3} {'peak MiB':>9} {'Δpeak':>7} | " + " ".join(f"{k.split('_',1)[1][:9]:>10}" for k in keys) + f" {'total':>9}")
for r in rows:
    m = r["ms_per_control_chunk"]; tot = sum(m.get(k, 0) for k in keys)
    print(f"{r['N']:>3} {r['vram_mib']['peak']:>9} {r['vram_mib']['delta_peak_over_baseline']:>7} | "
          + " ".join(f"{m.get(k,0):>10.1f}" for k in keys) + f" {tot:>9.1f}")
print("\n--- scaling from N=1, per stage (time(N) / time(1)) ---")
base = rows[0]["ms_per_control_chunk"]; n0 = rows[0]["N"]
print(f"{'N':>3} " + " ".join(f"{k.split('_',1)[1][:9]:>10}" for k in keys))
for r in rows:
    m = r["ms_per_control_chunk"]
    print(f"{r['N']:>3} " + " ".join(
        f"{(m.get(k,0)/base[k]):>10.2f}" if base.get(k) else f"{'-':>10}" for k in keys))
print("\n--- per-world cost, ms per control chunk per world ---")
for r in rows:
    m = r["ms_per_control_chunk"]; n = r["N"]
    print(f"N={n:>3}  step/world={m['1_step']/n:8.2f}  gs/world={m['6_gs_roundtrip']/n:8.2f}  "
          f"composite/world={m['7_composite']/n:7.2f}  raster/world={m['4_raster']/n:6.2f}")
print("\n--- where the wall is ---")
for r in rows:
    m = r["ms_per_control_chunk"]
    top = max(((k, m.get(k, 0)) for k in keys), key=lambda kv: kv[1])
    tot = sum(m.get(k, 0) for k in keys)
    print(f"N={r['N']:>3}  dominant={top[0]:<15} {top[1]:8.1f} ms = {100*top[1]/tot:4.1f}% of {tot:.0f} ms")
