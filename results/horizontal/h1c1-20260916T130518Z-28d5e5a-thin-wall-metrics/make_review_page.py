#!/usr/bin/env python3
"""Build the H1c-1 static review page satisfying the 10-point review standard."""
from __future__ import annotations

import argparse
import html
import json
import shutil
from pathlib import Path


def table(headers, rows, note=None):
    out = ["<table><thead><tr>" + "".join(f"<th>{html.escape(h)}</th>" for h in headers) + "</tr></thead><tbody>"]
    for row in rows:
        out.append("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in row) + "</tr>")
    out.append("</tbody></table>")
    if note:
        out.append(f"<p class='note'>{html.escape(note)}</p>")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--synth", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--commit", default="PENDING")
    args = ap.parse_args()
    run = Path(args.run_dir); synth = Path(args.synth); out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "overlays").mkdir(exist_ok=True)
    for name in ("024_bowl", "akita_black_bowl"):
        src = run / "overlays" / name / "candidate_collision_visual_overlay_grid.png"
        if src.exists():
            shutil.copy2(src, out / "overlays" / f"{name}_grid.png")
    summary = json.loads((run / "out" / "summary.json").read_text())
    synth_manifest = json.loads((synth / "synth_manifest.json").read_text())

    thick = summary["thickness"]; adaptive = summary["adaptive"]; dist = summary["distance"]
    thick_rows = [(r["sample"], r.get("truth_mm"), r["median_mm"], r["p10_mm"], r["p90_mm"],
                   r["nan_frac"], r["only_plus_frac"], r["epsilon_m"] * 1000) for r in thick]
    adapt_rows = [(r["sample"], r.get("agreement"), r.get("excluded"),
                   r.get("step_p10_mm"), r.get("step_median_mm"), r.get("step_p90_mm"))
                  for r in adaptive]
    dist_rows = [(r["sample"], r["parts"], r.get("v2c_p50_mm"), r.get("v2c_p95_mm"),
                  r.get("v2c_max_mm"), r.get("c2v_p50_mm"), r.get("c2v_p95_mm"),
                  r.get("c2v_max_mm"), r.get("bilateral_p95_mm"),
                  r.get("bilateral_p95_normalized")) for r in dist]
    sample_rows = [(s["name"], s["path"], s["truth"], s["watertight"], s["faces"])
                   for s in synth_manifest["samples"]]
    part_rows = [(p["name"], p["path"], p["count"], p["all_convex"]) for p in synth_manifest["parts"]]
    q_rows = [
        ("Q1", "壁厚中位数误差 ≤10%，p10 > 2ε", "shell_1mm 0.997757 mm；shell_3mm 2.996908 mm；p10 > 2ε", "成立"),
        ("Q2", "024_bowl 壁厚中位数 ∈ [0.47, 1.17] mm", "0.934959 mm", "成立"),
        ("Q3", "方案 a 全部 agreement ≥0.90 且排除 ≤10%", "shell_1mm_open agreement=0.45725；其余样本 ≥1.0；排除均 0.0", "不成立"),
        ("Q4", "filled/good p95 ≥3 且 missing/good p95 ≥3", "35.2093/2.5676=13.71；30.5234/2.5676=11.89", "成立"),
        ("Q5", "bowl p95 ≤1.5×akita p95", "4.1436 ≤ 1.5×29.5086", "成立"),
    ]
    sanity = [
        ("壁厚表", "无 NaN；shell_1mm_open 有 62.75% 仅 +n 有效；其余样本 nan=0", "无异常"),
        ("方案 a 步长", "solid_box/003_cracker_box/037_scissors 的步长恰好等于 base_frac×diag 上限", "上限生效，非伪影"),
        ("方案 b 距离", "全部有限；filled 的 c2v p50 为 5.7e-7 mm，表示多数碰撞采样点贴近视觉表面", "已解释"),
    ]
    methods = """local_thickness: ε = 1e-5×diag；起点 pts∓n·ε，multiple_hits=True；取 >2ε 的首个交点，双向取较小者。
adaptive_containment: step_i = min(0.01×diag, 0.5×t_i)，t_i=nan 的点排除。
surface_distance: 视觉→碰撞最近凸部件表面距离；碰撞→视觉采样后剔除落在其他凸部件内部的点，再求到视觉表面距离。"""
    repro = """cd $HOME/cwmj-horizontal
PY="env -u PYTHONPATH $HOME/venvs/cwmj-assets/bin/python"
$PY <R>/make_synth.py --synth $W/synth --parts $W/parts
$PY <R>/run_h1c1.py --synth $W/synth --samples $S0 --parts $W/parts --out $RRUN/out"""
    parts = [
        "<!doctype html><html><head><meta charset='utf-8'><title>H1c-1 review</title>",
        "<style>body{font-family:sans-serif;max-width:1400px;margin:2rem auto;line-height:1.5}",
        "table{border-collapse:collapse;margin:1rem 0}th,td{border:1px solid #bbb;padding:4px 8px}",
        "img{margin:4px;border:1px solid #ddd}.note{color:#a33}.q{background:#fff7e6;border:1px solid #f0c36d;padding:1rem;margin:1rem 0}",
        "</style></head><body>",
        "<h1>H1c-1 薄壁度量双方案对照复核页</h1>",
        f"<p>提交：<code>{html.escape(args.commit)}</code>。结论：Q1/Q2/Q4/Q5 成立，Q3 因 shell_1mm_open 不成立。</p>",
        "<h2>1 方法说明</h2><pre>" + html.escape(methods) + "</pre>",
        "<h2>2 表头说明</h2><p>thickness 单位 mm；median/p10/p90 越大表示壁厚越大；agreement 越大越好；distance 单位 mm，越小越好；normalized 已除以包围盒对角线。</p>",
        "<h2>3 分组/分带定义</h2><p>无分带。所有样本坐标系沿用各自 OBJ/MJCF；合成样本外半径 60 mm，碗口朝 +z。</p>",
        "<h2>4 样本清单</h2>", table(("样本", "路径", "真值/说明", "watertight", "面数"), sample_rows),
        "<h3>合成碰撞体对照</h3>", table(("名称", "路径", "部件数", "全员凸"), part_rows),
        "<p>真实碰撞体：003=3@0.05，024=42@0.05，025=42@H1a，037=19@0.03，akita=15@promoted。</p>",
        "<h2>5 预测与判定</h2>", table(("编号", "判定规则", "实测", "判定"), q_rows),
        "<h2>6 数值合理性自检</h2>", table(("表", "检查", "结论"), sanity),
        "<h2>7 数据与图</h2><h3>壁厚分布（HTML 表代替直方图）</h3>",
        table(("样本", "真值 mm", "中位数 mm", "p10 mm", "p90 mm", "nan 比例", "仅+n比例", "ε mm"), thick_rows),
        "<h3>方案 a 自适应步长</h3>", table(("样本", "agreement", "排除比例", "步长 p10", "步长中位", "步长 p90"), adapt_rows),
        "<h3>方案 b 双向距离（HTML 表代替 CDF）</h3>",
        table(("样本", "部件数", "v2c p50", "v2c p95", "v2c max", "c2v p50", "c2v p95", "c2v max", "双向 p95", "归一化"), dist_rows),
        "<h3>绿色碰撞体叠加图</h3>",
    ]
    for name in ("024_bowl", "akita_black_bowl"):
        img = f"overlays/{name}_grid.png"
        if (out / img).exists():
            parts.append(f"<a href='{img}'><img width='700' src='{img}'></a>")
    parts += [
        "<h2>8 选项</h2><div class='q'><p>(a) 只用自适应步长；(b) 只用双向距离并重标 LIBERO 阈值；(c) 两者都作为门禁条件；(d) b 做门禁、a 只做报告。</p><p>负责人裁决：____________________</p></div>",
        "<h2>9 已知局限</h2><p>合成样本只有半球形；真实样本量小；双向距离阈值尚未在 LIBERO 群体标定；shell_1mm_open 证明方案 a 在开放边界上仍失效。</p>",
        "<h2>10 复现命令</h2><pre>" + html.escape(repro) + "</pre>",
        f"<footer><p>证据目录：<code>{html.escape(str(run))}</code></p></footer></body></html>",
    ]
    (out / "index.html").write_text("\n".join(parts), encoding="utf-8")
    print("wrote", out / "index.html")


if __name__ == "__main__":
    main()
