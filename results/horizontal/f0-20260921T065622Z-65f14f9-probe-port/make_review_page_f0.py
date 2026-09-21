#!/usr/bin/env python3
"""F0 复核页：环境与冒烟 / CPU 对齐 / 难度扫描。图片沿用 _review_kit 的放大灯箱。"""
from __future__ import annotations

import argparse
import csv
import html
import json
import shutil
from pathlib import Path


def table(headers, rows, highlight=None):
    out = ["<table><thead><tr>" + "".join(f"<th>{html.escape(str(h))}</th>" for h in headers)
           + "</tr></thead><tbody>"]
    for row in rows:
        cls = ""
        if highlight is not None and highlight(row):
            cls = " class='rk-bad'"
        out.append(f"<tr{cls}>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in row)
                   + "</tr>")
    out.append("</tbody></table>")
    return "\n".join(out)


def f(v, d=3):
    try:
        return f"{float(v):.{d}f}"
    except (TypeError, ValueError):
        return "" if v in (None, "None") else str(v)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--kit-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--commit", default="PENDING")
    args = ap.parse_args()
    run, out = Path(args.run_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "_review_kit").mkdir(exist_ok=True)
    for name in ("review_kit.js", "review_kit.css", "README.md"):
        shutil.copy2(Path(args.kit_dir) / name, out / "_review_kit" / name)
    for png in ("pose_difficulty.png",):
        if (run / png).is_file():
            shutil.copy2(run / png, out / png)

    cpu = list(csv.DictReader((run / "cpu_vs_batch.csv").open()))
    diff = list(csv.DictReader((run / "pose_difficulty.csv").open()))
    summary = json.loads((run / "summary.json").read_text())
    smoke = list(csv.DictReader((run / "B3-smoke-warm.csv").open()))

    p = ["<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'>"
         "<title>F0 复核页</title>"
         "<link rel='stylesheet' href='_review_kit/review_kit.css'></head>",
         "<body data-page-id='f0-20260921T065622Z'>",
         "<h1>F0 复核页 —— 功能探针台移植（中继机 3090）</h1>",
         f"<p class='rk-small'>提交：<code>{html.escape(args.commit)}</code>。"
         "数据来源：第 1 节 ← <code>B3-smoke-warm.csv</code> + <code>B1-gpu.txt</code>；"
         "第 2 节 ← <code>cpu_vs_batch.csv</code>（<code>cpu_runs.csv</code> 与 "
         "<code>probe_runs.csv</code> 的逐位姿对照）；第 3 节 ← "
         "<code>pose_difficulty.csv</code>。图片可点击放大。</p>"]

    p.append("<h2>1 环境与冒烟</h2>")
    p.append(table(("项", "值"), [
        ("GPU", summary["gpu"]["name"]), ("驱动", summary["gpu"]["driver"]),
        ("显存", f"{summary['gpu']['memory_total_mib']} MiB"),
        ("温度 / 功耗上限", f"{summary['gpu']['temp_c']} C / {summary['gpu']['power_limit_w']} W"),
        ("版本三件套", summary["versions"]),
        ("与 LXC 是否逐位一致", summary["versions_match_lxc"]),
    ]))
    p.append("<p class='rk-small'>冒烟：H1e 的基准脚本（1 片与 42 片各一件，nworld=64，"
             "200 步 ×3 取中位数）在中继机 3090 与 LXC GPU0 上各跑一次。</p>")
    p.append(table(("样本", "中继机每步 ms", "LXC 每步 ms", "相对差",
                    "中继机峰值 MiB", "LXC 峰值 MiB", "相对差"),
                   [(r["label"], f(r["step_ms"], 4), f(summary["lxc_smoke"][r["label"]]["step_ms"], 4),
                     f"{100*(float(r['step_ms'])/summary['lxc_smoke'][r['label']]['step_ms']-1):+.1f}%",
                     r["gpu_mem_peak_mib"], summary["lxc_smoke"][r["label"]]["peak_mib"],
                     f"{100*(float(r['gpu_mem_peak_mib'])/summary['lxc_smoke'][r['label']]['peak_mib']-1):+.1f}%")
                    for r in smoke]))

    p.append("<h2>2 CPU 对齐（3 件资产 × 18 位姿）</h2>")
    p.append(table(("资产", "位姿", "az", "hf", "CPU", "批量", "一致", "CPU 抬升 mm",
                    "批量抬升 mm", "差 mm", "关闭接触 CPU→批量"),
                   [(r["asset"], r["pose_id"], f(r["azimuth"], 0), f(r["height_fraction"], 2),
                     r["cpu_outcome"], r["batch_outcome"], "✔" if r["agree"] == "True" else "✘",
                     f(r["cpu_lift_mm"], 3), f(r["batch_lift_mm"], 3), f(r["lift_delta_mm"], 3),
                     f"{r['cpu_contacts_at_close']}→{r['batch_contacts_at_close']}")
                    for r in cpu],
                   highlight=lambda row: row[6] == "✘"))
    p.append("<p class='rk-small'>不一致的位姿用红底标出；判定与阈值说明见报告正文。</p>")
    p.append(table(("预测", "判定", "实测"),
                   [(k, ("成立" if v["ok"] else "不成立"), v["detail"])
                    for k, v in summary["d_verdicts"].items()]))

    p.append("<h2>3 难度扫描（24 方位角 × 5 高度 × 3 件 = 360 次）</h2>")
    p.append("<p class='rk-small'>绿色带 = 成功率 20%–80%（有分辨力的区间）。</p>")
    p.append("<img class='rk-image' src='pose_difficulty.png' width='1000'>")
    p.append(table(("资产", "试次", "成功率"),
                   [(k, summary["d1"]["by_asset_n"][k], f(v, 4))
                    for k, v in summary["d1"]["by_asset_rate"].items()]))
    p.append(table(("方位角落在 20–80% 区间", "值"),
                   [("azimuth（全部资产合并）", ", ".join(str(a) for a in summary["d1"]["azimuth_in_band"])),
                    ("落在区间的格子数", len(summary["d1"]["cells_in_band"])),
                    ("候选格子", "; ".join(f"az{int(a)}/h{h}" for a, h in summary["d1"]["cells_in_band"][:24]))]))
    p.append("<section class='rk-item' data-item='f1-pose-set' "
             "data-options='接受候选区间|换区间|加别的行为探针'>"
             "<p class='rk-small'>F1 的位姿集合裁决（本卡只给候选，不定集合）</p></section>")

    p.append("<h2>5 方法说明</h2><pre>" + html.escape(
        "probe_batch.py：调用 grasp_harness.build_scene()/DT/SETTLE/CLOSE/LIFT/HOLD/LIFT_M 与\n"
        "  physics_acceptance.grasp_outcome()（两个模块按字节 vendored，血缘见 vendored/PROVENANCE.md）。\n"
        "  分组：方位角只能写在 MJCF 里（手的 x/y/朝向 + 手指行程）→ 按方位角一个模型；\n"
        "  高度分数注入初始状态（lift 关节 qpos + 手指初始偏移 + 每世界 ctrl）→ 一个模型带 3/5 个世界。\n"
        "  容量：nconmax/njmax 是**每世界**的（本卡用 64 / 512）；接触取前 d.ncollision 条并按\n"
        "  contact.worldid 归属（MJWarp 的接触数组不是世界主序）。\n"
        "  传感器：对象/手的世界位姿取 d.xpos；抬升=终态对象 z - SETTLE 后对象 z。") + "</pre>")
    p.append("<h2>6 表头说明 / 分组</h2><p>第 1 节=环境与冒烟；第 2 节=逐位姿对照；"
             "第 3 节=难度扫描。单位 mm / ms / MiB。</p>")
    p.append("<h2>7 样本清单</h2><p>CPU 对齐 3 件（024_bowl、065-b_cups、003_cracker_box，"
             "均为标准档）× 18 位姿；难度扫描同 3 件 × 120 位姿。</p>")
    p.append("<h2>8 预测与判定规则</h2><p>预测在跑之前抄进回传："
             "B-H1 部分成立（1 片档差 31.0%）、B-H2 成立；C-H1 成立、C-H2 成立；"
             "D-H1 三件均成立、D-H2 在两边都 PASS 的位姿上成立、D-H3 成立。</p>")
    p.append("<h2>9 数值合理性自检与已知局限</h2><ul>"
             "<li>批量版与 CPU 版在 54 个位姿里 52 个判定一致；不一致的 2 个都卡在阈值条件上"
             "（关闭接触 2→1、slip 边界），不是随机散布。</li>"
             "<li>两边都 FAIL 的位姿上「抬升」不是有意义的量（物体掉落/滑移），"
             "那里的差被记录但不作为 D-H2 依据；报告里分开列。</li>"
             "<li>本卡不判任何资产、不定 δ、不做统计；负对照只在 CPU 基准里跑过。</li>"
             "<li>vendored 的 harness 有两个候选版本，本卡取 a07 版（理由见 PROVENANCE.md）。</li>"
             "</ul>")
    p.append("<h2>10 复现命令</h2><pre>" + html.escape(
        "$HOME/venvs/cwmj-mjwarp/bin/python probe_batch.py --assets h1b2-...:024_bowl ... \\\n"
        "    --pose-mode inject --nconmax-per-world 64 --njmax-per-world 512 --out probe_runs.csv\n"
        "$HOME/venvs/cwmj-mjwarp/bin/python run_cpu_sweep.py --assets ... --out cpu_runs.csv\n"
        "$HOME/venvs/cwmj-mjwarp/bin/python compare_cpu_batch.py --cpu cpu_runs.csv \\\n"
        "    --batch probe_runs.csv --out cpu_vs_batch.csv\n"
        "$HOME/venvs/cwmj-mjwarp/bin/python pose_difficulty.py --runs probe_runs_120.csv \\\n"
        "    --out-csv pose_difficulty.csv --out-png pose_difficulty.png") + "</pre>")
    p.append("<script src='_review_kit/review_kit.js'></script></body></html>")
    (out / "index.html").write_text("\n".join(p), encoding="utf-8")
    print("wrote", out / "index.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
