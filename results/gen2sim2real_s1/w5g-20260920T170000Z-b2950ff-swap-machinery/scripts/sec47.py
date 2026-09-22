#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 D2a 判读的 decision.md 小节。数字全部从 JSON 读，结论按判据自动选。"""
import io, json, os
from math import comb

M = json.load(open("/tmp/paired_matrix.json"))
DQ = json.load(open("/tmp/d2a_q.json"))
SUB = json.load(open("/tmp/dose_subsets.json"))
JQ = None
if os.path.exists("/tmp/joint_q.json"):
    JQ = json.load(open("/tmp/joint_q.json"))

def mc(a, b):
    w = sum(1 for x, y in zip(M[a], M[b]) if x and not y)
    g = sum(1 for x, y in zip(M[a], M[b]) if y and not x)
    n = w + g
    p = 1.0 if n == 0 else min(1.0, sum(comb(n, i) for i in range(min(w, g)+1)) / 2**n * 2)
    return w, g, p

n = sum(M["D2a"])
qd, lod, hid = DQ["D2a"]; qc, loc, hic = DQ["C2"]
kA, kF = SUB["k_D2a"], SUB["k_full"]
B = M["baseline"]

rows = []
for o in ("baseline", "C2", "C10", "C11"):
    if o not in M: continue
    w, g, p = mc(o, "D2a")
    rows.append(f"| {o} → D2a | {n-sum(M[o]):+d} | {w} | {g} | {w+g} | {p:.4f} | "
                f"{'显著' if p < 0.05 else '不可分辨'} |")

t12 = [e for i in (0, 1) for e in (3*i, 3*i+1, 3*i+2)]
b12, c12, d12 = (sum(B[e] for e in t12), sum(M["C2"][e] for e in t12), sum(M["D2a"][e] for e in t12))

if qd <= hic and qc <= hid:
    verdict = ("**区间重叠 ⇒ 代价确实按件累积。** §39 的共线担忧解除：\n"
               "换掉哪些件不重要，**换了几件**才重要。§40 的 q 模型与其生产结论站稳。")
elif qd > hic:
    verdict = ("**q̂(D2a) 显著高于 C2 ⇒ 按件累积被推翻。** 更少的件造成了同等损伤，\n"
               "§39 的相关多半来自「客厅任务本来就难」。§40 的 q 应改称「每条件」而非「每件」，\n"
               "「每场景只换 1–2 件就能投产」这条**必须收回**。")
else:
    verdict = ("**q̂(D2a) 偏低。** 按 §42 弱点 2，这与「所选 6 件恰好偏无害」同向，\n"
               "**单看这一条无法区分两种解释**——需要联合拟合（下节）才能分开。")

joint = ""
if JQ:
    qa, loa, hia = JQ["qA"]; qb, lob, hib = JQ["qB"]
    jv = ("**两组区间重叠 ⇒ 所选 6 件不特殊**，§42 弱点 2 解除，D2a 的结论可推广。"
          if JQ["overlap"] else
          f"**两组区间不重叠 ⇒ 两组件的损伤性确有差别**（{'A' if qa>qb else 'B'} 组更伤）。\n"
          "这意味着 §40 的「各件 q 相同」不成立，q̂ 是平均值、不能用来挑件；\n"
          "**但也说明可以按件筛**——把最伤的几件挑出来单独处理，回报可能很高。")
    joint = f"""
### 联合拟合：所选 6 件是否特殊

用 D2a + C2 两批共 60 集同时估两个参数
（D2a 只有 A 被换；C2 两组都被换，`kB = k_full − kA`）：

| 组 | 件 | q̂ | 95 % 区间 |
|---|---|---:|---|
| A | D2a 的 6 件 | **{qa:.3f}** | [{loa:.3f}, {hia:.3f}] |
| B | 其余 12 件 | **{qb:.3f}** | [{lob:.3f}, {hib:.3f}] |

{jv}
"""

sec = f"""## 47. D2a 判读：{'按件累积成立' if (qd <= hic and qc <= hid) else ('按件累积被推翻' if qd > hic else '尚不能区分')}

**D2a = {n}/30 = {n/30*100:.1f} %**
（§42 登记预测：按件累积 ≈ 25/30；客厅难 ≈ 20/30。C2 实测 20/30，基线 29/30。）

### 配对检验

| 对比 | 差值 | 退 | 改 | 翻转 | p | 判定 |
|---|---:|---:|---:|---:|---:|---|
{chr(10).join(rows)}

### 主判据：用各自的被替换件数拟合 q

| 条件 | 换了几件 | q̂ | 95 % 区间 |
|---|---|---:|---|
| C2 | 全部 18 件 | {qc:.3f} | [{loc:.3f}, {hic:.3f}] |
| **D2a** | **只 6 件** | **{qd:.3f}** | [{lod:.3f}, {hid:.3f}] |

{verdict}
{joint}
### 次判据（描述性，不作统计结论）

T1+T2 是客厅篮子场景：**全量换 8 件，D2a 只换 1 件**。

| | 基线 | C2 | **D2a** |
|---|---:|---:|---:|
| T1+T2（6 集） | {b12}/6 | {c12}/6 | **{d12}/6** |

登记预测：按件累积 ≈ 5.4/6；客厅难 ≈ 1/6。

### 逐任务

| | 全量件数 | D2a 件数 | 基线 | C2 | D2a |
|---|---:|---:|---:|---:|---:|
""" + "\n".join(
    f"| T{i+1} | {kF[i]} | {kA[i]} | {sum(B[e] for e in (3*i,3*i+1,3*i+2))}/3 | "
    f"{sum(M['C2'][e] for e in (3*i,3*i+1,3*i+2))}/3 | "
    f"**{sum(M['D2a'][e] for e in (3*i,3*i+1,3*i+2))}/3** |" for i in range(10)) + "\n\n"

p = "/home/admin/repos/ConvexWarp-MJ/results/gen2sim2real_s1/w5g-20260920T170000Z-b2950ff-swap-machinery/decision.md"
s = io.open(p, encoding="utf-8").read()
i = s.index("## 46. 待办") if "## 46. 待办" in s else len(s)
io.open(p, "w", encoding="utf-8").write(s[:i] + sec + s[i:])
print(sec)
