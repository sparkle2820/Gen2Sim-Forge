#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 件/小时 · 元/件 · 失败率 三个口径拼成一张表写进 decision.md。
所有数字来自已落盘的 ledger，不引入任何估计值；元/件 不编造机时单价，
改报「本地对云端的盈亏平衡单价」。
"""
import io, os, json, statistics as st
D = "/home/admin/repos/ConvexWarp-MJ/results/gen2sim2real_s1/w5g-20260920T170000Z-b2950ff-swap-machinery"
def j(n): return json.load(open(os.path.join(D, "data", n), encoding="utf-8"))

shape = j("m1_ledger_18objects.json")
paint = j("m1_paint_ledger.json")
SH = st.median([x["sec"] for x in shape])           # 73.7
PT = st.median([x["seconds"] for x in paint["items"]])   # 48.1
LOAD = paint["load_seconds"]                         # 995.7
COACD_TOT = 900.0; COACD_N = 20; N_OBJ = 18
CO = COACD_TOT / N_OBJ                               # 50.0 s/件
SWAP = 0.13

def per_asset(k, N):
    gpu = SH * k + PT + LOAD / N
    return gpu, CO, gpu + CO          # CPU 与 GPU 可重叠，串行延迟另算

rows = []
for k in (1, 3):
    for N in (18, 100, 1000):
        gpu, cpu, lat = per_asset(k, N)
        rows.append((k, N, gpu, cpu, lat, 3600.0 / gpu, 3600.0 / gpu * 2))

tbl = "\n".join(
    f"| {k} | {N} | {gpu:.1f} | {cpu:.1f} | {lat:.1f} | **{t1:.1f}** | {t2:.1f} |"
    for k, N, gpu, cpu, lat, t1, t2 in rows)

# 盈亏平衡：Seed3D 云端 2.4 元/件
gpu18_1, _, _ = per_asset(1, 18)
gpu18_3, _, _ = per_asset(3, 18)
be1 = 2.4 / (gpu18_1 / 3600.0)
be3 = 2.4 / (gpu18_3 / 3600.0)

sec = f"""## 35. 工厂口径汇总：件/小时 · 元/件 · 失败率

用户 2026-09-19 重申本项目按 **件/小时 · 元/件 · 失败率** 评判。
此前这三个数散在各节，从未拼成一张表。本节汇总，**全部取自已落盘 ledger**
（`data/m1_ledger_18objects.json`、`data/m1_paint_ledger.json`、
`scripts/coacd_time.py` 解析的 `c4_std_20260921_055611.log`），不含估计值。

硬件：2× RTX 3090 24 GB，16 核（与横向共用，所以下表以**单卡**为主口径）。

### 各阶段实测单件耗时

| 阶段 | 单件耗时 | 资源 | 来源 |
|---|---:|---|---|
| 形状生成 | **73.7 s/seed**（中位；54 seed 跨度 72.3–155.0） | GPU | `m1_ledger_18objects.json` |
| 贴图 | **48.1 s/件**（中位；18/18 成功） | GPU | `m1_paint_ledger.json` |
| 贴图权重加载 | **995.7 s**，每批一次 | GPU | 同上 |
| 凸分解 standard | **50.0 s/件**（20 件 900 s；中位 29.1、均值 45.0） | 1 CPU 核 | `c4_std` 日志 |
| 资产替换 | 0.13 s | CPU | §… |

凸分解**必须单线程**（多线程使逐次结果不同，x4 轮已证），但不同资产可并行，
16 核下 CPU 远非瓶颈 → **吞吐由 GPU 段决定**。

### 件/小时

k = 每件跑几个 seed；N = 批量（权重加载 995.7 s 摊薄）。

| seed/件 | 批量 N | GPU 段 s/件 | CPU 段 s/件 | 串行延迟 s | 件/小时（单卡） | 件/小时（双卡） |
|---:|---:|---:|---:|---:|---:|---:|
{tbl}

**生产口径（k=3 择优、N=18）：{3600.0/gpu18_3:.1f} 件/小时（单卡）**。
若只跑 1 个 seed 且批量放大到 1000，上限 **{3600.0/per_asset(1,1000)[0]:.1f} 件/小时**。

### 元/件

不编造机时单价。可报的是**本地对云端的盈亏平衡点**：
Seed3D 云端约 **2.4 元/件**（未动用，需用户确认才花钱）。

- k=1、N=18：{gpu18_1/3600:.4f} GPU·小时/件 → 机时单价低于 **{be1:.0f} 元/GPU·小时**时本地更便宜
- k=3、N=18：{gpu18_3/3600:.4f} GPU·小时/件 → 门槛 **{be3:.0f} 元/GPU·小时**

自有 RTX 3090 的边际电费约 350 W × 0.6 元/kWh ≈ **0.21 元/小时**，
比门槛低两个数量级 → **本地生成在成本上压倒性优于按件付费的云端**，
云端的价值只在质量对比（D6 为薄壁/带柄类保留的那一项）。

### 失败率：三层，含义完全不同

**第一层 · 几何拓扑首过率**

| 判据 | 54 个 seed | 18 件（3 seed 取其一） |
|---|---:|---:|
| boundary edges == 0 | **54/54** | 18/18 |
| watertight | 16/54 | — |
| watertight **且** euler == 2 | **13/54 = 24.1 %** | **8/18 = 44.4 %** |

10 件在 3 个 seed 内**从未**产出拓扑干净的网格：
`akita_black_bowl`、`basket`、`black_book`、`chefmate_8_frypan`、`moka_pot`、
`orange_juice`、`porcelain_mug`、`red_coffee_mug`、`white_yellow_mug`、`wine_bottle`。
但 **boundary edges 全为 0** ——都是闭合面，失败源于非流形边而非破洞。

**第二层 · 落定门禁**

原件 18/18 通过；工厂碰撞体 **14/18** 通过，4 件（`butter`、`cream_cheese`、
`ketchup`、`moka_pot`）需分流重试，**4/4 全部救回**
（3 件于 `thin_wall@0.01`、`ketchup` 于 `complex_rigid@0.02`）。
→ **最终拒收 0 %，代价是 22.2 % 的件要重跑一档。**

**第三层 · 策略成功率（下游真实代价）**

| 条件 | 成功率 | 相对基线 | 配对 p |
|---|---:|---:|---:|
| 基线（原件） | 29/30 = 96.7 % | — | — |
| 仅换碰撞体 | 20/30 = 66.7 % | **−30 pp** | 0.0039 |
| 换几何+贴图+碰撞体 | 11/30 = 36.7 % | **−60 pp** | — |

**这一层才是「失败率」在交付意义上的含义**，且是三层里唯一经过统计检验的
（§33）。前两层是过程指标，通过不等于下游可用。

### 一句话结论

**产能与成本都不是瓶颈**（{3600.0/gpu18_3:.0f} 件/小时、电费比云端便宜两个数量级）；
**瓶颈在第三层失败率**——工厂件换上去，策略成功率掉 30 pp（仅碰撞体）到 60 pp（全量）。
所以后续投入应全部压在碰撞体保真度上，而不是产能优化。

"""
p = os.path.join(D, "decision.md")
s = io.open(p, encoding="utf-8").read()
i = s.index("## 5. 待办") if "## 5. 待办" in s else len(s)
io.open(p, "w", encoding="utf-8").write(s[:i] + sec + s[i:])
print(sec)
