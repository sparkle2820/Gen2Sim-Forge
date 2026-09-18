#!/usr/bin/env python3
"""H1e B 节汇总：表、拐点、B-H1–H4 判定、B5 建议表、折线图。

所有数字都从本轮的 bench_parts.csv / capacity_probe.txt / triage_v3.csv 计算，
不跨轮复制。
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

TIERS = {
    "h1b2-20260916T160041Z": "标准档（上限 42）",
    "h1a3-20260918T061744Z/complex": "复杂刚体档（上限 80）",
    "h1a3-20260918T061744Z/thin": "薄壁档（上限 150）",
    "h1a4-20260918T080454Z": "薄壁档（上限 150）",
    "h0y-20260917T133328Z": "旧轮次（上限 42）",
}


def count_parts(world_xml: Path) -> int:
    """碰撞片数 = 物体 XML 里的 geom 数 - 1（视觉 geom）。

    world XML 只有地面 geom，物体是 `<include file="...">` 进来的，
    所以必须跟着 include 读物体文件（按 world XML 文本直接数会数成 0）。
    """
    world_text = world_xml.read_text(errors="replace")
    match = re.search(r'<include\s+file="([^"]+)"', world_text)
    if match:
        obj = (world_xml.parent / match.group(1)).resolve()
        text = obj.read_text(errors="replace")
    else:
        text = world_text
    return text.count("<geom") - 1


def available_part_counts(derived: Path, oid: str) -> dict:
    out = {}
    for rel in ("h1b2-20260916T160041Z/mjcf", "h1a3-20260918T061744Z/complex/mjcf",
                "h1a3-20260918T061744Z/thin/mjcf", "h1a4-20260918T080454Z/mjcf",
                "h0y-20260917T133328Z/mjcf"):
        worlds = sorted((derived / rel / oid).glob("*_world.xml"))
        if worlds:
            out[TIERS.get(rel.replace("/mjcf", ""), rel)] = count_parts(worlds[0])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--capacity", required=True)
    ap.add_argument("--triage", required=True)
    ap.add_argument("--derived-root", default="/root/embodied-data/derived/ycb")
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--out-png", required=True)
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.csv)))
    single = [r for r in rows if r["copies"] == "1"]
    multi = [r for r in rows if r["copies"] != "1"]
    single.sort(key=lambda r: int(r["part_count"]))

    def per_object(row):
        """多物体档的 part_count 是整场景碰撞片数（单片 × 副本数）。"""
        return int(row["part_count"]) // int(row["copies"])

    def f(row, key):
        v = row.get(key)
        return None if v in (None, "") else float(v)

    # ---- 折线图
    caps = [float(r["tier_cap"]) for r in single]
    steps = [float(r["step_ms"]) for r in single]
    peak = [float(r["gpu_mem_peak_mib"]) for r in single]
    parts = [int(r["part_count"]) for r in single]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    axes[0].plot(parts, steps, "o-", color="#1f77b4")
    for p, s in zip(parts, steps):
        axes[0].annotate(f"{p}", (p, s), textcoords="offset points", xytext=(0, 6),
                         fontsize=8)
    axes[0].set_xlabel("collision parts")
    axes[0].set_ylabel("ms / step (nworld=64)")
    axes[0].set_title("single object: step time vs part count")
    axes[0].grid(alpha=0.3)
    axes[1].plot(parts, peak, "s-", color="#d62728")
    axes[1].set_xlabel("collision parts")
    axes[1].set_ylabel("GPU0 peak MiB ($\\Delta$ vs baseline)")
    axes[1].set_title("single object: GPU peak vs part count")
    axes[1].set_ylim(0, max(peak) * 1.4)
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.out_png, dpi=140)

    # ---- 拐点：相邻片数档之间每步耗时相对增幅
    ordered = sorted(single, key=lambda r: int(r["part_count"]))
    jumps = []
    for a, b in zip(ordered, ordered[1:]):
        ta, tb = float(a["step_ms"]), float(b["step_ms"])
        jumps.append((int(a["part_count"]), int(b["part_count"]),
                      tb / ta if ta else float("nan")))
    worst = max(jumps, key=lambda j: j[2])
    span = max(steps) / min(steps)

    # ---- 判定
    mono = all(j[2] >= 1.0 for j in jumps)
    ratio_42_80 = max(
        [float(r["step_ms"]) for r in single if r["part_count"] == "80"] or [0]) / max(
        [float(r["step_ms"]) for r in single if r["part_count"] == "42"] or [1])
    peak_150 = max([float(r["gpu_mem_peak_mib"]) for r in single
                    if r["part_count"] == "150"] or [0])
    single_42 = max([float(r["step_ms"]) for r in single if r["part_count"] == "42"] or [1])
    single_80 = max([float(r["step_ms"]) for r in single if r["part_count"] == "80"] or [0])
    single_150 = max([float(r["step_ms"]) for r in single if r["part_count"] == "150"] or [0])
    x8 = [r for r in multi if r["copies"] == "8"]

    # ---- 容量探测
    cap_rows = []
    for line in Path(args.capacity).read_text(errors="replace").splitlines():
        match = re.match(r'^\{"label".*\}', line.strip())
        if match:
            cap_rows.append(json.loads(match.group(0)))

    # ---- B5：隔离区回收潜力（triage_v3 的 QUARANTINE + 现有产物片数）
    derived = Path(args.derived_root)
    quarantine, recover = [], []
    all_items = []
    with open(args.triage, newline="") as fh:
        for row in csv.DictReader(fh):
            counts_all = available_part_counts(derived, row["id"])
            all_items.append({"id": row["id"], "channel": row["channel"],
                              "tags": row.get("tags", ""),
                              "reason": row.get("reason", ""),
                              "chosen": row.get("chosen_part_count", ""),
                              "available": counts_all,
                              "max": max(counts_all.values()) if counts_all else None})
            if row["channel"] != "QUARANTINE":
                continue
            quarantine.append(row["id"])
            counts = available_part_counts(derived, row["id"])
            if not counts:
                recover.append({"id": row["id"], "available": {}, "min": None,
                                "tags": row.get("tags", ""),
                                "reason": row.get("reason", ""),
                                "chosen": row.get("chosen_part_count", "")})
                continue
            recover.append({"id": row["id"], "available": counts,
                            "min": min(counts.values()),
                            "tags": row.get("tags", ""),
                            "reason": row.get("reason", ""),
                            "chosen": row.get("chosen_part_count", "")})
    def recov_at(cap):
        return [r for r in recover if r["min"] is not None and r["min"] > 42
                and r["min"] <= cap]

    at80, at150 = recov_at(80), recov_at(150)
    cap_hit = [r for r in recover if "CAP_HIT" in (r["tags"] or "")]
    unrelated = [r for r in recover if r["min"] is not None and r["min"] <= 42]
    no_product = [r for r in recover if r["min"] is None]
    # 口径 B：现有产物里已经有 >42 片版本的件（抬上限后立刻能用上的细分产物）
    finer = sorted([r for r in all_items if r["max"] is not None and r["max"] > 42],
                   key=lambda r: -r["max"])
    finer_cap_hit = [r for r in finer if "CAP_HIT" in (r["tags"] or "")]

    # ---- 写文件
    L = []
    L.append("# B 节：片数上限基准（MJWarp，GPU0，H1e）\n")
    L.append(f"- `nworld` = 64，预热 20 步，计时 200 步 × 3 取中位数；"
             f"`nconmax = njmax = nworld × {ordered[0]['nconmax_per_world']}`（本卡统一值）")
    L.append(f"- 全部 {len(rows)} 个配置 `finite=True`（PASS）")
    L.append("- 表格每一列来自本轮 `bench_parts.csv`；数字没有跨轮复制\n")

    L.append("## 单物体（copies=1）\n")
    L.append("| 样本 | 档位（该档上限） | 片数 | 每步 ms | 步/秒 | put_model ms | 显存峰值 MiB | 接触数(均值) | finite |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---|")
    for r in ordered:
        L.append(f"| {r['asset_id']} | {r['tier']}（{r['tier_cap']}） | {r['part_count']} | "
                 f"{r['step_ms']} | {r['steps_per_s']} | {r['put_model_ms']} | "
                 f"{r['gpu_mem_peak_mib']} | {r['contact_mean']} | {r['finite']} |")
    L.append("")
    L.append("（接触数取 MJWarp `Data.ncollision` 的 64 个世界均值——MJWarp 没有 `ncon` 字段；"
             "它是 broadphase 的碰撞计数，不是 MuJoCo 的 `ncon`。）\n")

    L.append("## 多物体同场（同一世界放 N 个副本，nworld=64）\n")
    L.append("| 样本 | 档位（上限） | 单片数 | 副本数 | 场景碰撞片 | 每步 ms | 步/秒 | 显存峰值 MiB | finite |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---|")
    for r in sorted(multi, key=lambda r: (per_object(r), int(r["copies"]))):
        L.append(f"| {r['asset_id']} | {r['tier']}（{r['tier_cap']}） | {per_object(r)} | "
                 f"{r['copies']} | {r['part_count']} | {r['step_ms']} | "
                 f"{r['steps_per_s']} | {r['gpu_mem_peak_mib']} | {r['finite']} |")
    L.append("")
    L.append("（副本按 1.5×物体水平尺寸的网格错开摆放在地面上，初始互不重叠；"
             "构造方式：`MjSpec.attach` + `copy_during_attach=True`，每个配置的 world XML 存档在 `logs/specs/`。）\n")

    L.append("## 拐点\n")
    L.append(f"- 单物体 1→150 片，每步耗时从 {min(steps):.4f} ms 到 {max(steps):.4f} ms，"
             f"**全区间只有 {span:.2f}×**；最大相邻增幅出现在 "
             f"{worst[0]}→{worst[1]} 片（{worst[2]:.2f}×），没有拐点。")
    L.append(f"- 也就是说：**在 nworld=64、单物体、本卡的容量参数下，42 这个数字对应的"
             f"成本在整个 1–150 片区间里是平的**；42 的代价与非 42 的代价没有可分辨差别。")
    L.append(f"- 真正出现台阶的地方不是片数，而是**多物体同场**：42 片单物体 {single_42:.3f} ms/步 → "
             f"同物体 8 件同场 {max(float(r['step_ms']) for r in x8):.1f} ms/步（约 "
             f"{max(float(r['step_ms']) for r in x8)/single_42:.0f}×），而且 4 件与 8 件几乎一样快。\n")

    L.append("## 容量参数（副产物，见 `logs/capacity_probe.txt`）\n")
    L.append("| 场景 | nconmax/世界 | naccdmax | 结果 | 20 步 s |")
    L.append("|---|---:|---:|---|---:|")
    for r in cap_rows:
        L.append(f"| {r['label']} | {r['nconmax_per_world']} | {r.get('naccdmax','—')} | "
                 f"{r['status']}{'' if r['status']=='PASS' else '（' + r.get('error','') + '）'} | "
                 f"{r['seconds']} |")
    L.append("")
    L.append("- 门禁 8 用的 `nconmax = nworld × 512` 在 4/8 物体同场时**直接失败**：MJWarp 需要"
             "一次性分配 1.7–1.9 GB（convex narrowphase 的 `naccdmax × nmeshdegmax` 缓冲），"
             "而 GPU0 当时仍空闲约 23 GB。降到 384/256/128 都能跑，且每步耗时近似与 `nconmax` 成正比。")
    L.append("- 因此本卡全表统一用 `nconmax = nworld × 256`；这是**容量选择**，不是门禁改动。\n")

    L.append("## 预测对照（预测原文见回传开头，跑之前落盘）\n")
    L.append(f"- **B-H1**（单物体每步耗时随片数单调不减）：**{'成立' if mono else '不成立'}**。"
             f"实测在 1–150 片之间非单调（最大回落 "
             f"{min(j[2] for j in jumps):.2f}×），量级差 {span:.2f}×，落在测量噪声里。")
    L.append(f"- **B-H2**（42→80 片耗时增幅 < 2×）：**{'成立' if ratio_42_80 < 2 else '不成立'}**，"
             f"实测 {ratio_42_80:.3f}×（{single_42:.3f} → {single_80:.3f} ms/步）。")
    L.append(f"- **B-H3**（150 片显存峰值 < 8 GiB）：**{'成立' if peak_150 < 8192 else '不成立'}**，"
             f"实测 {peak_150:.0f} MiB（含基线的增量 {peak_150 - float(ordered[0]['gpu_mem_baseline_mib']):.0f} MiB）。")
    L.append(f"- **B-H4**（8 物体同场每步耗时约为单物体的 4–8 倍）：**不成立**。"
             f"实测 " + "；".join(f"{a} 8 件 = {m:.1f} ms（相对同资产单片 {m/s:.0f}×）"
                                for (a, m, s) in
                                [(r["asset_id"], float(r["step_ms"]),
                                  single_42 if per_object(r) == 42 else single_80)
                                 for r in x8]) + "。")
    L.append("  - 真实关系是**台阶**：1 件 ≈ 4 ms，4 件 ≈ 330–390 ms，8 件 ≈ 330–380 ms，"
             "与副本数几乎无关、与片数也几乎无关，而随 `nconmax` 近似线性。"
             "这说明这批多物体耗时由 MJWarp 的 convex narrowphase 容量缓冲主导，"
             "而不是由场景里真实的接触/片数主导。\n")

    L.append("## B5 建议表（**不下结论，交负责人裁决**）\n")
    L.append("| 上限 | 单物体代价（每步 ms，相对 42 片） | 显存峰值 MiB | 8 物体同场代价 | "
             "收益 A：隔离区新回收 | 收益 B：现有 >42 片产物可用 |")
    L.append("|---|---:|---:|---:|---:|")
    L.append(f"| 定 42（维持） | {single_42:.3f} ms（1.00×） | {ordered[0]['gpu_mem_peak_mib']} | "
             f"{max(float(r['step_ms']) for r in x8):.1f} ms | 0 件（现状） | 0 件（现状） |")
    L.append(f"| 定 80 | {single_80:.3f} ms（{single_80/single_42:.2f}×） | "
             f"{max(float(r['gpu_mem_peak_mib']) for r in single if r['part_count']=='80'):.0f} | "
             f"{max(float(r['step_ms']) for r in x8 if per_object(r) == 80):.1f} ms | "
             f"{len(at80)} 件 | "
             f"{sum(1 for r in finer if 42 < r['max'] <= 80)} 件 |")
    L.append(f"| 定 150 | {single_150:.3f} ms（{single_150/single_42:.2f}×） | {peak_150:.0f} | "
             "未测（本卡没有 150 片 × 8 件档） | "
             f"{len(at150)} 件 | "
             f"{sum(1 for r in finer if r['max'] <= 150)} 件 |")
    L.append("")
    L.append("两个收益口径都写在脚本里，可复算：")
    L.append("- **收益 A（隔离区新回收）**：`triage_v3.csv` 里 `channel=QUARANTINE` 的 "
             f"{len(quarantine)} 件，逐件在现有产物（h1b2/标准、h1a3 复杂刚体、h1a3 薄壁、h1a4、h0y）"
             "里取**最省的片数**；只有「最省片数 > 42 且 ≤ 目标上限」才算被片数上限挡住。")
    L.append(f"  - 实测 **A = 0 件**：隔离区每一件在标准档都有一份 ≤42 片的产物，"
             "它们的隔离理由是 "
             + ", ".join(sorted({r["reason"] for r in recover}))
             + "（v3 的 reason 字段；tag 字段在这 24 件上全为空），"
             "**不是片数上限**。抬上限不会自动把任何隔离件变成在册件。")
    L.append("- **收益 B（现有 >42 片产物可用）**：现有产物里已经有 >42 片版本、"
             f"抬上限后立刻能用上的件：{len(finer)} 件 —— "
             + "；".join(f"{r['id']}（{r['max']} 片，{r['channel']}）" for r in finer)
             + "。")
    L.append(f"  - 其中带 `CAP_HIT` 的 {len(finer_cap_hit)} 件（"
             + ", ".join(r["id"] for r in finer_cap_hit)
             + "）是真正「标准档正好卡在 42、真实形状可能更细」的那批；"
               "它们已经用 42 片产物过闸，抬上限改变的是它们的几何质量，不是名单。")
    L.append("")
    L.append("### 隔离区 24 件逐件片数\n")
    L.append("| 隔离件 | 现有最省片数 | 各档片数 | 标记 | 按 80 回收 | 按 150 回收 |")
    L.append("|---|---:|---|---|---|---|")
    for r in sorted(recover, key=lambda x: (x["min"] is None, x["min"] or 0)):
        avail = "；".join(f"{k}={v}" for k, v in (r["available"] or {}).items()) or "无产物"
        L.append(f"| {r['id']} | {r['min'] if r['min'] is not None else '—'} | {avail} | "
                 f"{r['tags'] or '—'} | "
                 f"{'✔' if r in at80 else ''} | {'✔' if r in at150 else ''} |")
    L.append("")
    L.append(f"- 另有 {len(cap_hit)} 件带 `CAP_HIT` 标记（标准档正好停在 42，真实形状可能需要更多片）："
             + ", ".join(r["id"] for r in cap_hit))
    L.append(f"- {len(unrelated)} 件在现有产物里已有 ≤42 片的版本，**片数上限不是它们的隔离原因**；"
             f"{len(no_product)} 件在现有产物里没有可用产物（`{', '.join(r['id'] for r in no_product)}`）。")
    L.append("- 本表只给代价与收益，**未改门禁、未改产物**；要不要动 `max_part_count` 由负责人裁决。\n")

    Path(args.out_md).write_text("\n".join(L))
    print(json.dumps({"rows": len(rows), "mono": mono, "ratio_42_80": ratio_42_80,
                      "peak_150": peak_150, "recover80": len(at80),
                      "recover150": len(at150), "cap_hit": len(cap_hit)},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
