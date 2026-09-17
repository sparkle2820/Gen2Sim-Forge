#!/usr/bin/env python3
"""Build the H0y review page (review_kit enabled, 10-point audit standard)."""
from __future__ import annotations

import argparse
import html
import json
import shutil
from pathlib import Path

RESULTS = {
    "076_timer": ("拒绝：源包里没有网格（导入器完全没进入 CoACD 阶段）", "无碰撞体产物"),
    "072-e_toy_airplane": ("拒绝：CoACD 通过（31 片），但 MuJoCo 编译时凸片体积过小",
                           "无可用碰撞体（MJCF 无法编译，正是拒收原因）"),
    "065-a_cups": ("入库成功：三档全部 FAIL，仍按非 PASS 档记录并入库", "有"),
    "065-d_cups": ("入库成功：0.05 档拒绝修复，0.03/0.02 档 FAIL", "有"),
    "065-i_cups": ("入库成功：三档全部 FAIL", "有"),
    "073-f_lego_duplo": ("入库成功：0.05 FAIL、0.03 拒绝修复、0.02 FAIL", "有"),
}

OPTIONS = "接受拒收|重跑|单独分析"


def table(headers, rows):
    out = ["<table><thead><tr>" +
           "".join(f"<th>{html.escape(str(h))}</th>" for h in headers) + "</tr></thead><tbody>"]
    for row in rows:
        out.append("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in row) + "</tr>")
    out.append("</tbody></table>")
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--render-dir", required=True)
    ap.add_argument("--kit-dir", required=True)
    ap.add_argument("--release", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--commit", default="PENDING")
    args = ap.parse_args()
    run, render, kit, out = (Path(args.run_dir), Path(args.render_dir),
                             Path(args.kit_dir), Path(args.out))
    out.mkdir(parents=True, exist_ok=True)
    (out / "overlays").mkdir(exist_ok=True)
    (out / "_review_kit").mkdir(exist_ok=True)
    for name in ("review_kit.js", "review_kit.css", "README.md"):
        shutil.copy2(kit / name, out / "_review_kit" / name)

    p5 = json.loads((run / "p5_summary.json").read_text())
    release = json.loads(Path(args.release).read_text())
    order = ["076_timer", "072-e_toy_airplane", "065-a_cups", "065-d_cups",
             "065-i_cups", "073-f_lego_duplo"]
    for oid in order:
        src = render / oid / "candidate_collision_visual_overlay_grid.png"
        if src.exists():
            shutil.copy2(src, out / "overlays" / f"{oid}.png")

    preds = (run / "logs" / "P5-predictions.txt")
    pred_text = preds.read_text() if preds.exists() else ""

    rows = []
    for oid in order:
        rec = p5.get(oid, {})
        ladder = "；".join(f"t={a['threshold']:g} {a['status']} parts={a['part_count']}"
                          for a in rec.get("ladder", [])) or "（无阶梯记录）"
        code = "；".join(r["reason_code"] for r in rec.get("rejections", [])) or "—"
        rows.append((oid, rec.get("ingested", ""), code, ladder))

    p = []
    p.append("<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'>"
             "<title>H0y 复核页</title>"
             "<link rel='stylesheet' href='_review_kit/review_kit.css'></head>")
    p.append(f"<body data-page-id='h0y-20260917T133328Z'>")
    p.append("<h1>H0y 复核页 —— 拒收重跑结果 + release-001 摘要</h1>")
    p.append(f"<p class='rk-small'>提交：<code>{html.escape(args.commit)}</code>。"
             "本页用 <code>_review_kit</code> 提供选项、意见与导出；导出的 JSON 请从中继机 "
             "<code>~/Downloads/</code> 取回。</p>")

    p.append("<h2>1 只读摘要：release-001（不设裁决项）</h2>")
    p.append(table(("项", "值"), [
        ("放行件数", len(release.get("assets", []))),
        ("保留件数", len(release.get("holds", []))),
        ("隔离区附加标签件数", sum(len(v) for v in release.get("quarantine_tags", {}).values())),
        ("门禁戳（当前）", f"v{release['gate_suite_current']['version']} "
                          f"{release['gate_suite_current']['sha256'][:16]}…"),
        ("门禁范围", release.get("gates_verified")),
        ("门禁 8", release.get("gate8")),
    ]))
    p.append("<p class='rk-small'>保留：" +
             "；".join(f"{h['id']}（{'/'.join(h['reasons'])}）" for h in release.get("holds", [])) +
             "</p>")
    p.append("<p class='rk-small'>隔离区标签：" +
             "；".join(f"{k}: {', '.join(v)}" for k, v in release.get("quarantine_tags", {}).items()) +
             "</p>")

    p.append("<h2>2 方法说明</h2><pre>" + html.escape(
        "P5：用改造后的 pipeline/assets/ingest_ycb.py 重跑 H1b-2 的 6 件失败件。\n"
        "  导入口现在把三类可预期的失败转成结构化拒收（AssetRejected），不再让整件崩溃：\n"
        "    SOURCE_DEFECT        解包后没有 textured.obj\n"
        "    COACD_REPAIR_REFUSED coacd 拒绝发布凸性修复超限的部件（记录为一次阶梯尝试）\n"
        "    MJCF_DEGENERATE_PART MuJoCo 编译时报 'mesh volume is too small'\n"
        "  阶梯：REPAIR_REFUSED 与 FAIL 一样继续试下一档；都不过时有 FAIL 选最后一个 FAIL 档，\n"
        "  全是 REPAIR_REFUSED 才选最后一档；NOT_ADJUDICABLE 仍然立即停止。\n"
        "  修复限值 CONVEX_REPAIR_LIMITS 未改动。\n"
        "渲染：pipeline/assets/render_coacd_asset_compare.py，--background-rgb 0.95 0.95 0.95\n"
        "  （分割渲染判定未命中几何的像素，只替换写出的图片；数值判定仍用原始像素）。") + "</pre>")

    p.append("<h2>3 表头说明 / 分组</h2>")
    p.append("<p>单位：t 为 CoACD 阈值（无量纲），parts 为凸片数。分组＝处理结果"
             "（拒绝 / 入库），无其它分带。</p>")

    p.append("<h2>4 样本清单与结果表</h2>")
    p.append(table(("id", "ingested 原文", "拒收码", "阶梯 threshold/status/parts"), rows))
    p.append("<p class='rk-small'>产物：076_timer 无任何产物；072-e_toy_airplane 的 MJCF 存在但"
             "MuJoCo 拒绝编译（这正是 MJCF_DEGENERATE_PART）；其余 4 件有完整产物。</p>")

    p.append("<h2>5 预测与判定规则</h2><pre>" + html.escape(pred_text) + "</pre>")
    p.append(table(("编号", "实测", "判定"), [
        ("R1", "6 件全部 failures: 0", "成立"),
        ("R2", "076_timer rejected: 1，拒收码 SOURCE_DEFECT", "成立"),
        ("R3", "072-e_toy_airplane rejected: 1，拒收码 MJCF_DEGENERATE_PART", "成立"),
        ("R4", "065-a / 065-d / 065-i / 073-f 全部 ingested 1 / 1，无异常（走的是允许的另一支）",
         "成立"),
    ]))

    p.append("<h2>6 数值合理性自检（含参照样本）</h2>")
    p.append(table(("项", "检查", "结论"), [
        ("参照样本 003_cracker_box", "V1 验收用它与 024_bowl 出图；渲染数值字段改动前后完全一致", "正常"),
        ("参照样本 024_bowl", "同上；物体像素差异 1 LSB = 同脚本跑两遍的噪声底", "正常"),
        ("恰好为 0", "6 件的 failures 计数全部为 0（不是空值、不是缺字段）", "正常"),
        ("REPAIR_REFUSED 实测出现", "065-d（0.05 档）与 073-f（0.03 档）的 ladder.json 里出现该状态，"
                                    "且阶梯继续试下一档 —— 说明该分支真的被执行过", "正常"),
        ("未出现分支", "没有一件的选中档是 REPAIR_REFUSED，所以 COACD_REPAIR_REFUSED 拒收码"
                       "本轮没有被端到端触发（单元测试覆盖了它）", "需注意"),
    ]))

    p.append("<h2>7 图</h2>")
    for oid in order:
        if (out / "overlays" / f"{oid}.png").exists():
            p.append(f"<h3>{html.escape(oid)}</h3>"
                     f"<img class='rk-image' src='overlays/{oid}.png' width='900'>")
        else:
            note = RESULTS.get(oid, ("", ""))[1]
            p.append(f"<h3>{html.escape(oid)}</h3><p class='rk-small'>无碰撞体产物 —— {html.escape(note)}</p>")

    p.append("<h2>8 逐件裁决</h2>")
    for oid in order:
        rec = p5.get(oid, {})
        ladder = "；".join(f"t={a['threshold']:g} {a['status']} parts={a['part_count']}"
                          for a in rec.get("ladder", [])) or "（无阶梯记录）"
        detail = rec.get("rejections", [{}])[0].get("detail", "") if rec.get("rejections") else ""
        p.append(f"<section class='rk-item' data-item='{html.escape(oid)}' data-options='{OPTIONS}'>")
        p.append(f"<h3>{html.escape(oid)}</h3>")
        p.append(f"<p>{html.escape(RESULTS.get(oid, ('', ''))[0])}</p>")
        p.append(f"<p class='rk-small'>ingested 原文：<code>{html.escape(rec.get('ingested', ''))}</code><br>"
                 f"阶梯：{html.escape(ladder)}</p>")
        if detail:
            p.append(f"<p class='rk-small'>拒收 detail（前 300 字）：<code>{html.escape(detail[:300])}</code></p>")
        if (out / "overlays" / f"{oid}.png").exists():
            p.append(f"<img class='rk-image' src='overlays/{oid}.png' width='620'>")
        p.append("</section>")

    p.append("<h2>9 已知局限</h2><ul>"
             "<li>本页只交 P5 的重跑结果与选项，不放行/拒收的最终取舍仍由负责人裁决。</li>"
             "<li>COACD_REPAIR_REFUSED 拒收码本轮只被单元测试覆盖，没有件端到端走到它。</li>"
             "<li>072-e 与 076_timer 无法出图，原因是产物本身不存在/不可编译。</li>"
             "<li>V1 的物体像素对比存在 1 LSB 的渲染器跨进程噪声（同脚本跑两遍同样有），"
             "因此判据是「不超过噪声底」而不是「严格为 0」。</li></ul>")

    p.append("<h2>10 复现命令</h2><pre>" + html.escape(
        "cd $HOME/cwmj-horizontal\n"
        "PY=\"env -u PYTHONPATH $HOME/venvs/cwmj-assets/bin/python\"\n"
        "$PY <R>/release_001.py --registry <lxc>/embodied-data/registry/ycb-h1b2-<TS> \\\n"
        "    --work <lxc>/embodied-data/derived/ycb/h1b2-<TS> \\\n"
        "    --out <lxc>/embodied-data/release/ycb/release-001\n"
        "MUJOCO_GL=egl $PY pipeline/assets/render_coacd_asset_compare.py \\\n"
        "    --original-mjcf <mjcf> --candidate-mjcf <mjcf> --output-dir <out> \\\n"
        "    --width 640 --height 480 --background-rgb 0.95 0.95 0.95\n"
        "$PY <R>/make_review_page_h0y.py --run-dir <run> --render-dir <render> \\\n"
        "    --kit-dir results/horizontal/_review_kit --release <release.json> --out <page>") + "</pre>")
    p.append("<script src='_review_kit/review_kit.js'></script></body></html>")
    (out / "index.html").write_text("\n".join(p), encoding="utf-8")
    print("wrote", out / "index.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
