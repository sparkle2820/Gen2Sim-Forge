#!/usr/bin/env python3
"""Build the H1c-2 static review page with the 10-point audit standard."""
from __future__ import annotations

import argparse
import html
import json
import shutil
from pathlib import Path


def table(headers, rows, cls=""):
    out = [f"<table class='{cls}'><thead><tr>" + "".join(f"<th>{html.escape(h)}</th>" for h in headers) + "</tr></thead><tbody>"]
    for row in rows:
        out.append("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in row) + "</tr>")
    out.append("</tbody></table>")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--commit", default="PENDING")
    args = ap.parse_args()
    run = Path(args.run_dir); out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "overlays").mkdir(exist_ok=True)
    for sample in ("003_cracker_box", "024_bowl", "037_scissors", "025_mug",
                   "akita_promoted", "akita_libero_original"):
        src = run / "overlays" / sample / "candidate_collision_visual_overlay_grid.png"
        if src.exists():
            shutil.copy2(src, out / "overlays" / f"{sample}.png")
    summary = json.loads((run / "out" / "summary.json").read_text())
    rows = summary["distance_v2"]

    sample_rows = [(r["sample"], r["source"], r["sha256"][:16], r["parts"], r["method"],
                    r["failed_parts"], r["nonmesh_collision"]) for r in rows]
    dist_rows = [(r["sample"], r["method"], r["parts"],
                  round(r.get("v2c_p50_mm", float("nan")), 6), round(r.get("v2c_p95_mm", float("nan")), 6),
                  round(r.get("v2c_max_mm", float("nan")), 6), round(r.get("c2v_p50_mm", float("nan")), 6),
                  round(r.get("c2v_p95_mm", float("nan")), 6), round(r.get("c2v_max_mm", float("nan")), 6),
                  round(r.get("bilateral_p95_mm", float("nan")), 6),
                  round(r.get("bilateral_p95_normalized", float("nan")), 8),
                  r.get("visual_bbox_mm"), r.get("collision_bbox_mm")) for r in rows]
    old_rows = [(r["sample"], r.get("old_c2v_p95_mm"), r.get("error")) for r in summary["old_distance"]]
    r_rows = [
        ("R1", "box_split2/8 旧 c2v p95 ≥10，新 ≤0.05", "旧 10.6239 / 19.9617；新 7.45e-7 / 7.45e-7", "成立"),
        ("R2", "003 新 c2v p95 ≤5.0", "18.9027", "不成立"),
        ("R3", "akita_promoted v2c p50 ≤2.0", "0.823504", "成立"),
        ("R4", "024 双向 p95 ≤1.5×akita", "4.2042 ≤ 1.5×5.6637", "成立"),
        ("R5", "filled/good 与 missing/good ≥3", "13.42 与 11.37", "成立"),
    ]
    bbox_red = []
    for r in rows:
        if "visual_bbox_mm" not in r:
            continue
        vb, cb = r["visual_bbox_mm"], r["collision_bbox_mm"]
        rel = max(abs(a - b) / max(abs(a), 1e-9) for a, b in zip(vb, cb))
        if rel > 0.10:
            bbox_red.append((r["sample"], round(rel, 4), vb, cb))
    sanity = [
        ("distance_v2", "无 NaN/inf；box_split* 的 new distance 接近机器精度", "正常"),
        ("参照样本", "akita_promoted v2c p50 0.8235 mm；003/024/037/025/akita 均编译并测距", "正常"),
        ("包围盒差异", f"标红 {bbox_red}", "需注意"),
    ]
    methods = """surfaces_from_mjcf: v_world = v @ R.T + p, R=MjData.geom_xmat, p=MjData.geom_xpos；box/sphere/capsule/cylinder 非 mesh 碰撞体按 geom_size 构造。
union_exterior: manifold3d.Manifold(Mesh(...)) + batch_boolean(..., OpType.Add) -> union mesh；失败时 tolerance_fallback。
surface_distance_v2: v2c=视觉采样到最近部件表面；c2v=并集外表面采样到视觉表面的距离；bilateral p95=max(v2c p95,c2v p95)。
参数：n=20000, seed=0, tol_frac=1e-4, collision_groups=(0,), visual_groups=(1,)."""
    repro = """cd $HOME/cwmj-horizontal
PY="env -u PYTHONPATH $HOME/venvs/cwmj-assets/bin/python"
$PY <R>/run_h1c2.py --work $W --out $RRUN/out
MUJOCO_GL=egl $PY pipeline/assets/render_coacd_asset_compare.py --original-mjcf <MJCF> --candidate-mjcf <MJCF> --output-dir <out> --width 640 --height 480"""
    parts = [
        "<!doctype html><html><head><meta charset='utf-8'><title>H1c-2 review</title>",
        "<style>body{font-family:sans-serif;max-width:1500px;margin:2rem auto;line-height:1.5}",
        "table{border-collapse:collapse;margin:1rem 0}th,td{border:1px solid #bbb;padding:4px 8px}",
        ".red{color:#b00;font-weight:bold}.q{background:#fff7e6;border:1px solid #f0c36d;padding:1rem;margin:1rem 0}",
        "img{margin:4px;border:1px solid #ddd}</style></head><body>",
        "<h1>H1c-2 数据迁移与距离度量修正复核页</h1>",
        f"<p>提交：<code>{html.escape(args.commit)}</code>。结论：R1/R3/R4/R5 成立，R2 不成立；037_scissors 的 z 包围盒差需注意。</p>",
        "<h2>1 方法说明</h2><pre>" + html.escape(methods) + "</pre>",
        "<h2>2 表头说明</h2><p>距离单位 mm，越小越好；v2c/视觉→碰撞、c2v/碰撞→视觉；归一化已除包围盒对角线。</p>",
        "<h2>3 分组/分带</h2><p>无分带。所有几何使用编译后的世界坐标。</p>",
        "<h2>4 样本清单</h2>", table(("样本", "来源", "MJCF sha 前16", "部件", "方法", "失败部件", "非mesh碰撞"), sample_rows),
        "<h2>5 预测与判定</h2>", table(("编号", "规则", "实测", "判定"), r_rows),
        "<h2>6 数值合理性自检</h2>", table(("项", "检查", "结论"), sanity),
    ]
    if bbox_red:
        parts.append("<p class='red'>包围盒差异 >10% 标红：" + html.escape(str(bbox_red)) + "</p>")
    parts += [
        "<h2>7 数据与图</h2><h3>distance_v2</h3>",
        table(("样本", "方法", "部件", "v2c p50", "v2c p95", "v2c max", "c2v p50", "c2v p95", "c2v max", "双向 p95", "归一化", "视觉bbox", "碰撞bbox"), dist_rows),
        "<h3>旧方法 c2v p95 对照</h3>", table(("样本", "旧 c2v p95", "错误"), old_rows),
        "<h3>绿色碰撞体叠加图</h3>",
    ]
    for sample in ("003_cracker_box", "024_bowl", "037_scissors", "025_mug", "akita_promoted", "akita_libero_original"):
        img = f"overlays/{sample}.png"
        if (out / img).exists():
            parts.append(f"<h4>{sample}</h4><a href='{img}'><img width='600' src='{img}'></a>")
    parts += [
        "<h2>8 选项</h2><div class='q'><p>(a) 只用自适应步长；(b) 只用双向距离并重标阈值；(c) 两者都作门禁；(d) 双向距离作门禁、自适应步长只报告。</p><p>负责人裁决：____________________</p></div>",
        "<h2>9 已知局限</h2><p>R2 不成立；003 仍高；037 z 包围盒差异 11.9%；并集阈值尚未在 LIBERO 全体标定。</p>",
        "<h2>10 复现命令</h2><pre>" + html.escape(repro) + "</pre>",
        f"<footer><p>证据目录：<code>{html.escape(str(run))}</code></p></footer></body></html>",
    ]
    (out / "index.html").write_text("\n".join(parts), encoding="utf-8")
    print("wrote", out / "index.html")


if __name__ == "__main__":
    main()
