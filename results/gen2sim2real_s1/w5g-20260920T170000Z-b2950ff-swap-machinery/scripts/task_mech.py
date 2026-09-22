#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""逐任务成功率 × 两个候选机制的交叉对照。

机制 A「篮子内部净空」：T1/T2/T8 是「把**两件**放进篮子」，
  需并排宽度 T1 124.6、T2 82.2、T8 105.1 mm；原始篮内切直径 129.2 mm。
机制 B「落定门禁失败」：butter、cream_cheese、ketchup、moka_pot 四件
  在工厂碰撞体下落定不稳；C4 把它们分流到 thin_wall@0.01 后全部救回。

若 A 成立：篮子净空越小，T1 先掉、T8 次之、T2 最后。
若 B 成立：含 butter/cream_cheese/moka_pot 的任务在 C2 掉、在 C4 回来。
"""
import json
M = json.load(open("/root/paired_matrix.json"))
TASKS = [
    ("T1",  "alph+tom -> basket",        ["alphabet_soup", "tomato_sauce"], 124.6),
    ("T2",  "cream+butter -> basket",    ["cream_cheese", "butter"],         82.2),
    ("T3",  "stove + moka pot",          ["moka_pot"],                       None),
    ("T4",  "black bowl -> drawer",      ["akita_black_bowl"],               None),
    ("T5",  "2 mugs -> 2 plates",        ["white_yellow_mug", "porcelain_mug", "plate"], None),
    ("T6",  "book -> caddy",             ["black_book"],                     None),
    ("T7",  "mug + choc -> plate",       ["porcelain_mug", "chocolate_pudding", "plate"], None),
    ("T8",  "alph+cream -> basket",      ["alphabet_soup", "cream_cheese"], 105.1),
    ("T9",  "2 moka pots -> stove",      ["moka_pot"],                       None),
    ("T10", "mug -> microwave",          ["white_yellow_mug"],               None),
]
SETTLE_FAIL = {"butter", "cream_cheese", "ketchup", "moka_pot"}
CONDS = ["baseline", "C2", "C4", "C9", "C10", "C6"]

print(f"{'':5s} {'任务':26s} {'需宽mm':>7s} {'落定失败件':>12s} " + "".join(f"{c:>9s}" for c in CONDS))
print("-" * 104)
for i, (tid, nm, objs, need) in enumerate(TASKS):
    eps = [3*i, 3*i+1, 3*i+2]
    sf = [o for o in objs if o in SETTLE_FAIL]
    line = f"{tid:5s} {nm:26s} {('%.1f' % need) if need else '—':>7s} {(','.join(x[:9] for x in sf) or '—'):>12s} "
    for c in CONDS:
        s = sum(1 for e in eps if M[c][e])
        line += f"{s:>7d}/3"
    print(line)

print()
print("机制 A 检验（只看三个篮子任务，按所需宽度排序）:")
for tid, nm, objs, need in sorted([t for t in TASKS if t[3]], key=lambda t: -t[3]):
    i = [t[0] for t in TASKS].index(tid); eps = [3*i, 3*i+1, 3*i+2]
    print(f"  {tid} 需 {need:6.1f} mm   " + "  ".join(
        f"{c} {sum(1 for e in eps if M[c][e])}/3" for c in ("baseline", "C2", "C10")))
print("  → 若净空是机制，需宽越大的任务应越早掉。")

print()
print("机制 B 检验（含落定失败件的任务，C2 → C4 是否回来）:")
for i, (tid, nm, objs, need) in enumerate(TASKS):
    sf = [o for o in objs if o in SETTLE_FAIL]
    if not sf: continue
    eps = [3*i, 3*i+1, 3*i+2]
    b = sum(1 for e in eps if M["baseline"][e]); c2 = sum(1 for e in eps if M["C2"][e])
    c4 = sum(1 for e in eps if M["C4"][e])
    print(f"  {tid} {nm:26s} 含 {','.join(sf):26s} 基线 {b}/3  C2 {c2}/3  C4 {c4}/3  "
          f"{'← C4 救回' if c4 > c2 else ('← C4 未救回' if c4 <= c2 else '')}")
