import json
d = json.load(open("/root/scale/scale_n.json"))
rows = [r for r in d["rows"] if "ms_per_control_chunk" in r]
print("Splitting the gs round trip into the service's own rasterisation and the rest")
print(f"{'N':>3} {'roundtrip':>10} {'gs_render':>10} {'transmit':>10} {'renders':>8} {'ms/render':>10} {'transmit%':>10}")
for r in rows:
    rt = r["ms_per_control_chunk"]["6_gs_roundtrip"]
    # service totals are cumulative over the whole run (warmup included)
    svc_total = r.get("gs_service_render_ms_total", 0.0)
    n_rend = r.get("gs_renders", 0)
    steps = r["steps"]
    # per control chunk: service render ms attributable to the timed steps
    per_chunk = svc_total / max(1, (steps + 2)) if n_rend else 0.0
    print(f"{r['N']:>3} {rt:>10.1f} {per_chunk:>10.1f} {rt-per_chunk:>10.1f} {n_rend:>8} "
          f"{(svc_total/n_rend if n_rend else 0):>10.2f} {100*(rt-per_chunk)/rt:>9.1f}%")
print("\nnote: service totals cover warmup chunks too, so per-chunk is an upper-bounded share")
print("\n--- VRAM baseline caveat ---")
for r in rows:
    v = r["vram_mib"]
    print(f"N={r['N']:>3} baseline={v['baseline']:>6} after_build={v['after_model_build']:>6} "
          f"after_reset={v['after_reset']:>6} after_rc={v['after_render_ctx']:>6} peak={v['peak']:>6}")
