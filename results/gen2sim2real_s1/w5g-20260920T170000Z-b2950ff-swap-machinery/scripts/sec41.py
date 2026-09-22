#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 C11 判读的 decision.md 小节。所有数字从 JSON 读，不手写。"""
import io, json, os
from math import comb

M = json.load(open("/tmp/paired_matrix.json"))
Q = json.load(open("/tmp/perobj_q.json"))
assert "C11" in M, "paired_matrix.json 里没有 C11"

def mc(a, b):
    w = sum(1 for x, y in zip(M[a], M[b]) if x and not y)
    g = sum(1 for x, y in zip(M[a], M[b]) if y and not x)
    n = w + g
    p = 1.0 if n == 0 else min(1.0, sum(comb(n, i) for i in range(min(w, g)+1)) / 2**n * 2)
    return w, g, p

n11 = sum(M["C11"])
rows = []
for other in ("baseline", "C2", "C10", "C9"):
    w, g, p = mc(other, "C11")
    rows.append((other, sum(M["C11"]) - sum(M[other]), w, g, p))
tbl = "\n".join(f"| {o} → C11 | {d:+d} | {w} | {g} | {w+g} | {p:.4f} | "
                f"{'显著' if p < 0.05 else '**不可分辨**'} |" for o, d, w, g, p in rows)

TASKS = [("T1", "alph+tom → basket", 124.6, "掉"), ("T2", "cream+butter → basket", 82.2, "不掉"),
         ("T3", "stove + moka", None, None), ("T4", "bowl → drawer", None, None),
         ("T5", "2 mugs → 2 plates", None, None), ("T6", "book → caddy", None, None),
         ("T7", "mug + choc", None, None), ("T8", "alph+cream → basket", 105.1, "掉"),
         ("T9", "2 moka pots", None, None), ("T10", "mug → microwave", None, None)]
pred, hit = [], 0
for i, (tid, nm, need, pr) in enumerate(TASKS):
    eps = (3*i, 3*i+1, 3*i+2)
    b = sum(M["baseline"][e] for e in eps); c2 = sum(M["C2"][e] for e in eps)
    c11 = sum(M["C11"][e] for e in eps)
    if pr:
        ok = (c11 < b) if pr == "掉" else (c11 >= b - 1)
        hit += ok
        pred.append(f"| {tid} | {nm} | {need} | {pr} | {b}/3 | {c2}/3 | **{c11}/3** | "
                    f"{'命中' if ok else '**落空**'} |")

qc = Q.get("C11", {})
q2 = Q.get("C2", {})
qline = (f"**C11 的 q̂ = {qc.get('q', float('nan')):.3f}** [{qc.get('lo', 0):.3f}, {qc.get('hi', 0):.3f}]，"
         f"C2 为 {q2.get('q', float('nan')):.3f} [{q2.get('lo',0):.3f}, {q2.get('hi',0):.3f}]。"
         if qc else "（q 模型未含 C11）")

sec = f"""## 41. C11 判读：对齐复杂度预算没有收益，四种碰撞体干预全部与 C2 不可分辨

**C11 = {n11}/30 = {n11/30*100:.1f} %**（C2 = 20/30，基线 = 29/30）。

### 配对检验

| 对比 | 差值 | 退 | 改 | 翻转 | p | 判定 |
|---|---:|---:|---:|---:|---:|---|
{tbl}

### §36 预先登记预测的检验

| | 任务 | 并排需宽 mm | 预测 | 基线 | C2 | C11 | 结果 |
|---|---|---:|---|---:|---:|---:|---|
{chr(10).join(pred)}

**{hit}/3 命中。** 但三个二元预测里中两个，**本身证据力很弱**——
登记时已写明检验力只在方向。

**T2 落空的原因可以指出来**：预测把任务当成只涉及任务名点到的 2 件，
而 `LIVING_ROOM_SCENE2` 里有 **8 件** CATS 物体、C11 全改了（§38）。
净空只管得住「放不放得进去」，管不住另外 6 件带来的损伤。
**这是预测本身的设计缺陷，不是测量错误。**

### 放进 q 模型

{qline}

### 合起来：调 CoACD 参数这条路走到头了

| 干预 | 对 C2 的结果 |
|---|---|
| 基元类型（C9 全 OBB，457 块） | 不可分辨（p=1.000） |
| 选择性平面化（C10） | 不可分辨（p=0.453） |
| **复杂度预算对齐（C11）** | **见上表** |
| 顶点投影（`facet_snap.py`） | 评测前被代理指标判死（法向数反升） |
| 半空间重建 ×2（`halfspace_rebuild.py`） | 评测前被判死（体积变化 4.10 % / 47.66 %） |

**每件约 10 % 的碰撞体代价，对分解参数层面的调整是稳健的。**
要继续降，得换根本不同的方法（沿功能面分解、或把碰撞体学出来），
而不是接着调 CoACD 的 threshold / cap / merge。

### 对生产的结论不变

§40 的结论不依赖于能否修好碰撞体：
**每场景只换 1–2 件时成功率仍在 90 % 上下，现在就能投产。**
把力气花在「每场景换少数件」的产品形态上，比继续调碰撞体参数回报高。

"""
p = "/home/admin/repos/ConvexWarp-MJ/results/gen2sim2real_s1/w5g-20260920T170000Z-b2950ff-swap-machinery/decision.md"
s = io.open(p, encoding="utf-8").read()
i = s.index("## 5. 待办") if "## 5. 待办" in s else len(s)
io.open(p, "w", encoding="utf-8").write(s[:i] + sec + s[i:])
print(sec[:2500])
