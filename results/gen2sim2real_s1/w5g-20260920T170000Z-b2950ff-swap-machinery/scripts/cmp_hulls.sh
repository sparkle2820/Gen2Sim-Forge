#!/bin/bash
echo "=== C2（8 线程）逐件凸包数 vs D2a（1 线程）==="
python3 - <<'PY'
import re, json
C2 = {}
for line in open("/root/collision_standard_20260921_012546.log", errors="replace"):
    m = re.match(r"\s+(\S+): 视觉 (\d+) 面 → 凸包 (\d+) 块", line)
    if m: C2[m.group(1)] = int(m.group(3))
D = {}
for line in open("/root/d2a_build.log", errors="replace"):
    m = re.match(r"\s+(\S+): 视觉 (\d+) 面 → 凸包 (\d+) 块", line)
    if m: D[m.group(1)] = int(m.group(3))
print(f"{'件':26s} {'C2(8线程)':>10s} {'D2a(1线程)':>11s} {'差':>5s}")
same = diff = 0
for k in sorted(D):
    c = C2.get(k)
    if c is None:
        print(f"{k:26s} {'—':>10s} {D[k]:11d}"); continue
    d = D[k] - c
    same += (d == 0); diff += (d != 0)
    print(f"{k:26s} {c:10d} {D[k]:11d} {d:+5d}")
print(f"\n块数相同 {same}/{same+diff}，不同 {diff}")
PY
