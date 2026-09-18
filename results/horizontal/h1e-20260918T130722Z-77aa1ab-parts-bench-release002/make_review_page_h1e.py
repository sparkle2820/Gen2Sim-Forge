#!/usr/bin/env python3
"""H1e 复核页：片数基准 / release-002 签发 / 拒收 6 件。

图片沿用 _review_kit 的点击放大灯箱（H1b-3 之后已内置），不另写缩放代码。
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def table(headers, rows):
    out = ["<table><thead><tr>" + "".join(f"<th>{html.escape(str(h))}</th>" for h in headers)
           + "</tr></thead><tbody>"]
    for row in rows:
        out.append("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in row) + "</tr>")
    out.append("</tbody></table>")
    return "\n".join(out)


def f(v, d=3):
    try:
        return f"{float(v):.{d}f}"
    except (TypeError, ValueError):
        return "" if v is None else str(v)


def d_chart(run: Path, out: Path):
    rows = list(csv.DictReader((run / "repair_refusals.csv").open()))
    labels = [f"{r['asset']}\n{r.get('rejected_part','')}" for r in rows]
    vals = [float(r["surface_gap_over_scale"]) for r in rows]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    bars = ax.bar(range(len(vals)), vals, color="#4c78a8")
    # 图上只用 ASCII 标签：容器里没有中文字体，中文会渲染成方框
    ax.axhline(0.005, color="#d62728", ls="--", lw=1, label="limit 0.005 (current)")
    ax.axhline(0.01, color="#f58518", ls=":", lw=1, label="limit 0.01")
    ax.axhline(0.02, color="#54a24b", ls=":", lw=1, label="limit 0.02")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("surface_gap_over_scale")
    ax.set_title("D1: rejected parts vs repair limits")
    ax.legend(fontsize=8)
    for rect, v in zip(bars, vals):
        ax.annotate(f"{v:.4f}", (rect.get_x() + rect.get_width() / 2, v),
                    textcoords="offset points", xytext=(0, 3), ha="center", fontsize=8)
    ax.set_ylim(0, max(max(vals), 0.02) * 1.25)
    fig.tight_layout()
    fig.savefig(out / "reject_gap.png", dpi=140)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--kit-dir", required=True)
    ap.add_argument("--release-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--commit", default="PENDING")
    args = ap.parse_args()
    run, out = Path(args.run_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "_review_kit").mkdir(exist_ok=True)
    for name in ("review_kit.js", "review_kit.css", "README.md"):
        shutil.copy2(Path(args.kit_dir) / name, out / "_review_kit" / name)
    for name in ("bench_parts.png",):
        shutil.copy2(run / name, out / name)
    d_chart(run, out)

    bench = list(csv.DictReader((run / "bench_parts.csv").open()))
    single = sorted([r for r in bench if r["copies"] == "1"], key=lambda r: int(r["part_count"]))
    multi = [r for r in bench if r["copies"] != "1"]
    cap = [json.loads(m.group(0)) for m in
           (__import__("re").match(r'^\{"label".*\}', line.strip())
            for line in (run / "logs" / "capacity_probe.txt").read_text().splitlines())
           if m]
    release = json.loads((Path(args.release_dir) / "release.json").read_text())
    checks = list(csv.DictReader((run / "release_checks_v4.csv").open()))
    bad_checks = [c for c in checks if c["passed"] != "True" or c["stamp_ok"] != "True"]
    refusals = list(csv.DictReader((run / "repair_refusals.csv").open()))
    degen = list(csv.DictReader((run / "degenerate_parts.csv").open()))

    p = ["<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'>"
         "<title>H1e 复核页</title>"
         "<link rel='stylesheet' href='_review_kit/review_kit.css'></head>",
         "<body data-page-id='h1e-20260918T130722Z'>",
         "<h1>H1e 复核页 —— 片数上限基准 / release-002 签发 / 拒收 6 件</h1>",
         f"<p class='rk-small'>提交：<code>{html.escape(args.commit)}</code>。"
         "数据来源：第 1 节 ← <code>bench_parts.csv</code> + <code>logs/capacity_probe.txt</code>；"
         "第 2 节 ← <code>release-002/release.json</code> + <code>release_checks_v4.csv</code>；"
         "第 3 节 ← <code>repair_refusals.csv</code> + <code>degenerate_parts.csv</code>。"
         "图片可直接点击放大（滚轮缩放 / 拖动平移 / Esc 关闭）。</p>"]

    # ---- 1 片数基准
    p.append("<h2>1 片数基准（MJWarp，GPU0，nworld=64，200 步 ×3 取中位数）</h2>")
    p.append("<p class='rk-small'>单物体：1–150 片每步耗时 4.0–5.8 ms，显存峰值 944 MiB（恒定）；"
             "代价在整段区间里是平的，没有拐点。</p>")
    p.append(table(("样本", "档位（上限）", "片数", "每步 ms", "步/秒", "显存峰值 MiB",
                    "接触数均值", "finite"),
                   [(r["asset_id"], f"{r['tier']}（{r['tier_cap']}）", r["part_count"],
                     r["step_ms"], r["steps_per_s"], r["gpu_mem_peak_mib"],
                     r["contact_mean"], r["finite"]) for r in single]))
    p.append("<p class='rk-small'>多物体同场：4 件 ≈ 8 件，且与片数几乎无关 —— 台阶在「1 件 → 多件」，"
             "由 MJWarp convex narrowphase 的容量缓冲主导，不是真实接触数。</p>")
    p.append(table(("样本", "档位（上限）", "单片数", "副本数", "场景片数", "每步 ms",
                    "步/秒", "显存峰值 MiB", "finite"),
                   [(r["asset_id"], f"{r['tier']}（{r['tier_cap']}）",
                     int(r["part_count"]) // int(r["copies"]), r["copies"], r["part_count"],
                     r["step_ms"], r["steps_per_s"], r["gpu_mem_peak_mib"], r["finite"])
                    for r in sorted(multi, key=lambda r: (int(r["part_count"]) // int(r["copies"]),
                                                          int(r["copies"])))]))
    p.append("<img class='rk-image' src='bench_parts.png' width='980'>")
    p.append("<h3>容量参数探测（nconmax/世界）</h3>")
    p.append(table(("场景", "nconmax/世界", "naccdmax", "结果", "20 步 s"),
                   [(r["label"], r["nconmax_per_world"], r.get("naccdmax", "—"),
                     r["status"] + ("" if r["status"] == "PASS" else f"：{r.get('error','')}"),
                     r["seconds"]) for r in cap]))
    p.append("<p class='rk-small'>门禁 8 的 <code>nconmax = nworld × 512</code> 在 4/8 物体同场时"
             "需要一次性分配 1.7–1.9 GB 并失败，而 GPU0 当时空闲 23 GB；本卡统一降到 256。</p>")
    p.append("<h3>B5 建议表（代价与收益，供裁决）</h3>")
    p.append(table(("上限", "单物体每步 ms（相对 42 片）", "显存峰值 MiB", "8 物体同场",
                    "收益 A：隔离区新回收", "收益 B：现有 >42 片产物可用"),
                   [("定 42（维持）", "4.177（1.00×）", "944", "382.0 ms", "0 件", "0 件"),
                    ("定 80", "4.331（1.04×）", "944", "330.1 ms", "0 件", "4 件"),
                    ("定 150", "4.274（1.02×）", "944", "未测", "0 件", "6 件")]))
    p.append("<section class='rk-item' data-item='max-part-count' "
             "data-options='上限定 42（维持）|定 80|定 150|再测别的配置'>"
             "<p class='rk-small'>对 <code>max_part_count</code> 的裁决（本卡不改门禁，只出数据）</p>"
             "</section>")

    # ---- 2 release-002
    p.append("<h2>2 release-002 签发结果</h2>")
    p.append(table(("项", "值"), [
        ("status", release["status"]),
        ("在册件数", len(release["assets"])),
        ("holds 件数", len(release["holds"])),
        ("新进在册", ", ".join(release["added"])),
        ("裁决文件", release["signed_off"]["verdicts_file"]),
        ("裁决文件 sha256", release["signed_off"]["verdicts_sha256"]),
        ("导出时间", release["signed_off"]["at"]),
        ("旧戳核验", f"{len(checks)} 行，不通过 {len(bad_checks)} 行"),
    ]))
    p.append("<p class='rk-small'>新进 5 件（裁决「放行」）与继续保留 6 件（裁决「继续保留」）的依据均来自"
             "裁决文件逐条解析，note 原文见 <code>release_002_diff.md</code>。本节不设裁决项（已按裁决执行）。</p>")
    p.append(table(("holds id", "标记", "来源", "note / 依据"),
                   [(h["id"], ", ".join(h.get("tags") or []) or "—",
                     h.get("held_from", h.get("decision_source", {}).get("kind", "")),
                     (h.get("note") or "")[:60] or h.get("decision_source", {}).get("detail", ""))
                    for h in release["holds"]]))

    # ---- 3 拒收 6 件
    p.append("<h2>3 拒收 6 件（数据，不改限值）</h2>")
    p.append("<p class='rk-small'>实际拒收码与卡里的分组不一致：<code>COACD_REPAIR_REFUSED</code> 是 4 件"
             "（065-a/d/i_cups、073-f_lego_duplo），<code>MJCF_DEGENERATE_PART</code> 1 件"
             "（072-e_toy_airplane），<code>SOURCE_DEFECT</code> 1 件（076_timer）。照实记。</p>")
    p.append(table(("资产", "被拒片", "scale m", "raw 顶点", "surface_gap/scale", "限值",
                    "surface_gap mm", "放宽到 0.01", "放宽到 0.02"),
                   [(r["asset"], r.get("rejected_part", "?"), f(r["scale_m"], 6),
                     r["raw_vertices"], f(r["surface_gap_over_scale"], 6),
                     r["surface_gap_over_scale_limit"], f(r["surface_gap_mm"], 4),
                     r["accept_at_0.01"], r["accept_at_0.02"]) for r in refusals]))
    p.append("<img class='rk-image' src='reject_gap.png' width='760'>")
    p.append("<h3>碎片件 072-e_toy_airplane</h3>")
    p.append(table(("轮次", "被点名 geom", "体积 mm³", "占整体", "bbox mm", "顶点/面",
                    "p95 含该片", "p95 丢弃后", "变化 mm"),
                   [(r["run"], r["rejected_geom"], f(r["part_volume_mm3"], 6),
                     f(r["volume_fraction"], 10), r["part_bbox_mm"],
                     f"{r['part_vertices']}/{r['part_faces']}",
                     f(r["p95_with_part_mm"], 4), f(r["p95_without_part_mm"], 4),
                     f(r["p95_delta_mm"], 4)) for r in degen]))
    p.append("<p class='rk-small'><code>076_timer</code>：本地源包是 45 字节的空 gzip"
             "（<code>tar tzf</code> 0 条目），YCB 只提供 google_16k 一种分辨率；"
             "结论：本地不可救，只能重下。</p>")
    p.append("<section class='rk-item' data-item='rejected-6' "
             "data-options='放宽修复限值（需与纵向共评）|丢弃碎片后重跑|维持拒收'>"
             "<p class='rk-small'>对 6 件拒收的处置裁决</p></section>")

    # ---- 5–10 标准项
    p.append("<h2>5 方法说明</h2><pre>" + html.escape(
        "基准（bench_parts.py）：CPU 编译 → mjw.put_model → nworld=64、nconmax=njmax=nworld×256，\n"
        "  预热 20 步，计时 200 步 ×3 取中位数；显存用 20 Hz 后台采样 nvidia-smi（GPU0），\n"
        "  记录基线 / put_data 后 / 步进峰值。多物体用 MjSpec.attach + copy_during_attach=True\n"
        "  复制（副本按 1.5×水平尺寸网格错开，初始不重叠），生成的 world XML 存 logs/specs/。\n"
        "  接触数：MJWarp 无 ncon 字段，取 Data.ncollision 的 64 世界均值。\n"
        "签发（sign_release_002.py）：裁决文件脚本解析 → 在册 = release-001 39 件 + 放行 5 件 = 44 件；\n"
        "  holds = 原 5 件 + 继续保留 6 件 = 11 件；逐件重跑 7 项旧戳核验（assert_gate_result_current）。\n"
        "拒收诊断（repair_limits.py / degenerate_parts.py）：只读日志与产物，正则解析被拒 JSON，\n"
        "  双向距离复用 mjcf_surfaces.surface_distance_v2（n=20000）。") + "</pre>")
    p.append("<h2>6 表头说明 / 分组</h2><p>第 1 节=片数基准（两张表 + 容量 + 建议表）；"
             "第 2 节=签发结果；第 3 节=拒收 6 件。单位：ms / MiB / mm。</p>")
    p.append("<h2>7 样本清单</h2><p>基准 13 个单物体配置 + 9 个多物体配置（3 资产 × 1/4/8 件）；"
             "签发 44 件在册 + 11 件 holds；拒收 6 件。</p>")
    p.append("<h2>8 预测与判定规则</h2><p>预测在跑之前抄进回传（见回件正文）："
             "B-H1 不成立、B-H2 成立、B-H3 成立、B-H4 不成立；D-H1 成立、D-H2 不成立、D-H3 成立。</p>")
    p.append("<h2>9 数值合理性自检与已知局限</h2><ul>"
             "<li>22 个基准配置全部 finite=True；单物体耗时量级差仅 1.44×，说明这些数落在噪声里，"
             "不能用来支撑「42 是成本拐点」的说法。</li>"
             "<li>多物体档的耗时被容量缓冲主导（每步 0.2–0.4 s），**不能**当作真实场景的步进成本；"
             "本卡没测「多物体 + 更小 nconmax」的最优组合，属已知局限。</li>"
             "<li>150 片 × 8 件档未测（只测到 80 片 × 8 件）。</li>"
             "<li>卡里写的 150 片样本 <code>065-e_cups</code>/<code>065-f_cups</code> 在 h1a3 薄壁档"
             "不存在，改用实际存在的 <code>065-a_cups</code>/<code>065-d_cups</code>（同为 150 片）。</li>"
             "<li>未改门禁（<code>asset_gates.py</code> 等 diff 为空）、未改产物、未签发 release-002 之外的任何东西。</li>"
             "</ul>")
    p.append("<h2>10 复现命令</h2><pre>" + html.escape(
        "CUDA_VISIBLE_DEVICES=0 <lxc>/miniconda3/envs/openvla-oft-mj313/bin/python bench_parts.py \\\n"
        "    --samples samples_b2.json --out-csv bench_parts.csv --out-json bench_parts.json \\\n"
        "    --log logs/bench.log --gpu 0 --nworld 64 --steps 200 --repeats 3 --nconmax-per-world 256\n"
        "<lxc>/venvs/cwmj-assets/bin/python run_bench.py --samples samples_b2.json samples_b3.json \\\n"
        "    --results-dir <run> --out-csv bench_parts.csv --nconmax-per-world 256\n"
        "<lxc>/usr/bin/python3 sign_release_002.py --verdicts <verdicts.json> \\\n"
        "    --draft-dir <release-002-draft> --release-001 <release-001/release.json> \\\n"
        "    --out-dir <release-002> --out-checks release_checks_v4.csv --out-diff release_002_diff.md \\\n"
        "    --triage-v3 <triage_v3.csv> --run-tag h1e-20260918\n"
        "<lxc>/venvs/cwmj-assets/bin/python repair_limits.py --logs <h1b2 ingest logs> \\\n"
        "    --out-md repair_limits.md --out-csv repair_refusals.csv\n"
        "<lxc>/venvs/cwmj-assets/bin/python degenerate_parts.py --logs <072-e logs> \\\n"
        "    --mjcf-surfaces <h1c2> --out-md degenerate_parts.md --out-csv degenerate_parts.csv") + "</pre>")
    p.append("<script src='_review_kit/review_kit.js'></script></body></html>")
    (out / "index.html").write_text("\n".join(p), encoding="utf-8")
    print("wrote", out / "index.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
