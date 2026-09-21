# -*- coding: utf-8 -*-
"""按 LIBERO 基线分布重新标定落定门禁阈值。

横向 asset_gates.py 的门禁哲学：阈值要么是 BINARY，要么
「MEASURED on the LIBERO baseline population, because LIBERO is this pipeline's
canonical baseline *and* its interface standard」。
按我先拍的阈值，**原始碰撞体自己有 7/18 被拒**——拒掉基线的阈值必然是错的。

这里从原碰撞体的实测分布反推阈值：取各项的最大值（18 件全过），
再留一点余量。同时把「投放测试固有的效应」与「碰撞体的效应」分开：
moka_pot 在新旧两侧都倒（倾角 91 度），那是 5 cm 投放 + 3 度倾斜这个装置的性质，
不是碰撞体的缺陷，所以倾角项不能按单一阈值一刀切，改为**相对基线**判。
"""
import json
import numpy as np

r = json.load(open("/root/settle_gate_report.json", encoding="utf-8"))
names = sorted(r)
old = {k: r[k]["old"] for k in names}
new = {k: r[k]["new"] for k in names}

print("=== 原碰撞体（基线）实测分布 ===")
for f, unit in (("linear_mps", "m/s"), ("angular_dps", "deg/s"),
                ("drift_mm", "mm"), ("tilt_deg", "deg")):
    v = np.array([old[k][f] for k in names])
    print(f"  {f:12s} 中位 {np.median(v):8.3f}  95% {np.percentile(v,95):8.3f}  "
          f"最大 {v.max():8.3f} {unit}   最大者 {names[int(v.argmax())]}")

print("\n=== 按基线最大值取阈值（留 20% 余量），使 18/18 基线全过 ===")
th = {}
for f in ("linear_mps", "angular_dps", "drift_mm"):
    v = np.array([old[k][f] for k in names])
    th[f] = float(v.max() * 1.2)
    print(f"  {f:12s} = {th[f]:.4f}")

print("\n=== 倾角改为相对基线判（同一投放装置下，比基线多倒多少）===")
print(f"  {'对象':22s} {'原倾角':>8s} {'新倾角':>8s} {'增量':>8s}")
regress = []
for k in names:
    do, dn = old[k]["tilt_deg"], new[k]["tilt_deg"]
    delta = dn - do
    flag = ""
    if delta > 20:
        flag = "  <== 实质倒退"
        regress.append((k, do, dn))
    print(f"  {k:22s} {do:8.1f} {dn:8.1f} {delta:+8.1f}{flag}")

print("\n=== 用新阈值重判 ===")
def verdict(d):
    return all(d[f] < th[f] for f in th)
no = sum(1 for k in names if verdict(old[k]))
nn = sum(1 for k in names if verdict(new[k]))
print(f"  原碰撞体通过 {no}/{len(names)}   新碰撞体通过 {nn}/{len(names)}")
fails = [k for k in names if not verdict(new[k])]
print(f"  新碰撞体未过: {fails or '无'}")
print(f"  倾角实质倒退: {[k for k,_,_ in regress] or '无'}")
json.dump({"thresholds": th, "regressions": regress},
          open("/root/settle_gate_calibrated.json", "w"), indent=1, ensure_ascii=False)
