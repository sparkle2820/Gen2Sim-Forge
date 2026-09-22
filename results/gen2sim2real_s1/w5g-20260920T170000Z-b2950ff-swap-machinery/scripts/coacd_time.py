#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从 CoACD 日志时间戳提取逐件凸分解耗时。
rewrite() 本身不打时间，但 CoACD 每行都带 [YYYY-MM-DD HH:MM:SS.mmm]，
用「本件第一条 CoACD 行」到「本件 '凸包 N 块' 行之前最后一条 CoACD 行」的跨度。
"""
import re, sys, json
from datetime import datetime

TS = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+)\]")
DONE = re.compile(r"^\s+(\S+): 视觉 (\d+) 面 → 凸包 (\d+) 块")

def parse(path):
    rows = []
    cur_start = None
    last_ts = None
    for line in open(path, errors="replace"):
        m = TS.match(line)
        if m:
            t = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S.%f")
            if cur_start is None:
                cur_start = t
            last_ts = t
            continue
        d = DONE.match(line)
        if d and cur_start is not None:
            rows.append(dict(obj=d.group(1), faces=int(d.group(2)), hulls=int(d.group(3)),
                             sec=round((last_ts - cur_start).total_seconds(), 1)))
            cur_start = None
    return rows

for p in sys.argv[1:]:
    r = parse(p)
    if not r: 
        print(f"{p}: 无可解析条目"); continue
    import statistics as st
    v = [x["sec"] for x in r]
    print(f"\n=== {p.split('/')[-1]}  {len(r)} 件 ===")
    print(f"{'对象':26s} {'面数':>8s} {'凸包':>5s} {'秒':>7s}")
    for x in sorted(r, key=lambda z: -z["sec"]):
        print(f"{x['obj']:26s} {x['faces']:8d} {x['hulls']:5d} {x['sec']:7.1f}")
    print(f"  中位 {st.median(v):.1f}s  均值 {st.mean(v):.1f}s  合计 {sum(v):.0f}s = {sum(v)/60:.1f} min")
    json.dump(r, open("/root/coacd_time_" + p.split("/")[-1].split("_")[0] + ".json", "w"),
              ensure_ascii=False, indent=1)
