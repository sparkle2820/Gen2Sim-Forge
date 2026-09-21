# -*- coding: utf-8 -*-
"""M1.2 生产台账：直接读每件的 generate.json，不解析日志。

第一版按日志文本归属对象，第二片起日志里四件的 seed 行连在一起没有分隔标记，
归属失败。generate.json 是生成器自己写的结构化产物，比解析日志稳——
这条教训在本轮已经以别的形式出现过（用 rich logger 换行截断的数字当结果）。

口径：视觉网格的水密性**记为数据而不设门**——LIBERO 自己 47 件视觉网格也都不水密
（横向 asset_gates.py：「gating the VISUAL mesh would reject the entire baseline」）。
"""
import glob, json, os, statistics as st

rows = []
for gj in sorted(glob.glob("/root/m1_slice/*/generate.json")):
    obj = os.path.basename(os.path.dirname(gj))
    try:
        d = json.load(open(gj))
    except Exception as e:
        print(f"{obj}: 读失败 {e}"); continue
    seeds = d.get("seeds") or d.get("runs") or []
    if isinstance(seeds, dict):
        seeds = list(seeds.values())
    for s in seeds:
        rows.append(dict(obj=obj, seed=s.get("seed"), sec=s.get("seconds") or s.get("elapsed_s"),
                         faces=s.get("faces"), watertight=s.get("watertight"),
                         euler=s.get("euler_number", s.get("euler")),
                         boundary=s.get("boundary_edges", s.get("boundary")),
                         nonmanifold=s.get("nonmanifold_edges", s.get("nonmanifold"))))

if not rows:
    # generate.json 结构未知时，打印一份出来看
    g = sorted(glob.glob("/root/m1_slice/*/generate.json"))
    if g:
        print("generate.json 结构:")
        print(json.dumps(json.load(open(g[0])), indent=1, ensure_ascii=False)[:900])
    raise SystemExit(0)

json.dump(rows, open("/root/m1_ledger.json", "w"), indent=1, ensure_ascii=False)
print(f"{'对象':20s} {'seed':>5s} {'秒':>6s} {'面数':>9s} {'水密':>5s} "
      f"{'euler':>6s} {'边界':>5s} {'非流形':>6s}")
for r in rows:
    print(f"{r['obj']:20s} {str(r['seed']):>5s} "
          f"{(r['sec'] or 0):6.1f} {(r['faces'] or 0):9d} "
          f"{'是' if r['watertight'] else '否':>5s} {str(r['euler']):>6s} "
          f"{str(r['boundary']):>5s} {str(r['nonmanifold']):>6s}")
objs = {r['obj'] for r in rows}
secs = [r['sec'] for r in rows if r['sec']]
faces = [r['faces'] for r in rows if r['faces']]
clean = sum(1 for r in rows if r['watertight'] and r['euler'] == 2)
print(f"\n共 {len(rows)} 个 seed，{len(objs)} 件对象")
if secs:  print(f"  形状耗时 中位 {st.median(secs):.1f} s")
if faces: print(f"  面数 中位 {int(st.median(faces)):,}  最大 {max(faces):,}")
print(f"  水密且 euler=2: {clean}/{len(rows)}（参考值，不是拒收率）")
print(f"  边界边全为 0: {all((r['boundary'] or 0) == 0 for r in rows)}")
