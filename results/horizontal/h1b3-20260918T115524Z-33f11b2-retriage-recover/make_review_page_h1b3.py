#!/usr/bin/env python3
"""Build the H1b-3 review page: recovery candidates, re-triage, hammer, draft."""
from __future__ import annotations

import argparse
import csv
import html
import json
import shutil
from pathlib import Path


def table(headers, rows):
    out = ["<table><thead><tr>" +
           "".join(f"<th>{html.escape(str(h))}</th>" for h in headers) + "</tr></thead><tbody>"]
    for row in rows:
        out.append("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in row) + "</tr>")
    out.append("</tbody></table>")
    return "\n".join(out)


def f(v, d=3):
    try:
        return f"{float(v):.{d}f}"
    except (TypeError, ValueError):
        return "" if v is None else str(v)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--kit-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--commit", default="PENDING")
    args = ap.parse_args()
    run, out = Path(args.run_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "overlays").mkdir(exist_ok=True)
    (out / "_review_kit").mkdir(exist_ok=True)
    for name in ("review_kit.js", "review_kit.css", "README.md"):
        shutil.copy2(Path(args.kit_dir) / name, out / "_review_kit" / name)

    gate = json.loads((run / "gate8_recover.json").read_text())
    triage = {r["id"]: r for r in csv.DictReader((run / "b" / "triage_v3.csv").open())}
    diff = list(csv.DictReader((run / "b" / "triage_diff.csv").open()))
    summary = json.loads((run / "b" / "channel_summary_v3.json").read_text())
    hammer = json.loads((run / "d" / "hammer_bbox.json").read_text())
    parts = list(csv.DictReader((run / "d" / "hammer_parts.csv").open()))
    draft = json.loads((run / "e" / "release.json").read_text())
    by_body = {r["body"]: r for r in gate["assets"]}
    ids = [l.strip() for l in (run / "ids-recover.txt").read_text().split() if l.strip()]

    for oid in ids:
        src = run / "render" / oid / "candidate_collision_visual_overlay_grid.png"
        if src.is_file():
            shutil.copy2(src, out / "overlays" / f"{oid}.png")

    p = ["<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'>"
         "<title>H1b-3 复核页</title>"
         "<link rel='stylesheet' href='_review_kit/review_kit.css'></head>",
         "<body data-page-id='h1b3-20260918T115524Z'>",
         "<h1>H1b-3 复核页 —— 回收候选 / 分诊差异 / 048_hammer / release-002 草案</h1>",
         f"<p class='rk-small'>提交：<code>{html.escape(args.commit)}</code>。"
         "数据来源：第 1 节 ← <code>gate8_recover.json</code> + <code>render/&lt;id&gt;/</code>；"
         "第 2 节 ← <code>triage_diff.csv</code>；第 3 节 ← <code>d/hammer_bbox.json</code>；"
         "第 4 节 ← <code>e/release.json</code>。</p>"]

    p.append("<h2>1 回收候选 11 件</h2>")
    rows = []
    for oid in ids:
        r = by_body.get(f"ycb_{oid}", {})
        t = triage.get(oid, {})
        verdict = gate["render_gate"].get(f"ycb_{oid}", {})
        rows.append((oid, t.get("tags", ""), f(t.get("chosen_part_count"), 0),
                     f(t.get("c2v_p95_mm"), 3), f(t.get("bbox_absdiff_max_mm"), 3),
                     "PASS" if r.get("finite") else "FAIL",
                     f(100 * r.get("object_fraction_segment", 0), 3),
                     f(r.get("cpu_std"), 2), f(r.get("mae_object"), 2),
                     "PASS" if verdict.get("passed") else "FAIL"))
    p.append(table(("id", "v3 标记", "片数", "c2v p95 mm", "bbox 最大差 mm", "finite",
                    "物体像素 %", "cpu_std", "MAE obj", "门禁 8"), rows))
    for oid in ids:
        p.append(f"<section class='rk-item' data-item='{html.escape(oid)}' "
                 "data-options='放行|继续保留|需要更多信息'>")
        p.append(f"<h3>{html.escape(oid)}</h3>")
        t = triage.get(oid, {})
        p.append(f"<p class='rk-small'>标记 {html.escape(t.get('tags',''))}；片数 "
                 f"{t.get('chosen_part_count')}；原因 {html.escape(t.get('reason',''))}</p>")
        img = out / "overlays" / f"{oid}.png"
        if img.is_file():
            p.append(f"<img class='rk-image' src='overlays/{oid}.png' width='760'>")
        p.append("</section>")

    p.append("<h2>2 分诊差异</h2>")
    p.append(table(("项", "值"), [
        ("通道件数", json.dumps(summary["channels"], ensure_ascii=False)),
        ("标记件数", json.dumps(summary["tags"], ensure_ascii=False)),
        ("变化", json.dumps(summary["transitions"], ensure_ascii=False)),
    ]))
    changed = [d for d in diff if d["changed"] == "True"]
    p.append("<p class='rk-small'>变化件清单（通道 + 标记）：</p>")
    p.append(table(("id", "旧通道", "新通道", "v3 标记"),
                   [(d["id"], d["old_channel"], d["new_channel"],
                     triage.get(d["id"], {}).get("tags", "")) for d in changed]))
    p.append("<section class='rk-item' data-item='triage-rules' "
             "data-options='接受新规则|调整标记定义'>"
             "<p class='rk-small'>对分诊 v3 的裁决</p></section>")

    p.append("<h2>3 048_hammer 诊断</h2>")
    p.append(table(("项", "值"), [
        ("视觉包围盒 mm", json.dumps([f(x, 3) for x in hammer["visual_bbox_mm"]])),
        ("碰撞包围盒 mm", json.dumps([f(x, 3) for x in hammer["collision_bbox_mm"]])),
        ("三轴绝对差 mm", json.dumps([f(x, 3) for x in hammer["axis_absdiff_mm"]])),
        ("按轴外扩合计 mm", json.dumps({k: f(v) for k, v in hammer["excess_by_axis_mm"].items()})),
        ("外扩合计 mm", f(hammer["excess_total_mm"])),
        ("最大片", f"part {hammer['worst_part']['part']}（体积 "
                  f"{f(hammer['worst_part']['volume_mm3'], 0)} mm³，超出 "
                  f"{f(hammer['worst_part']['excess_total_mm'])} mm，方向 "
                  f"{hammer['worst_part']['axis']}{hammer['worst_part']['direction']}）"),
        ("最大片占比", f(hammer["worst_share"], 4)),
        ("D-H1 单轴集中 / D-H2 单片主导",
         f"{hammer['D-H1']} / {hammer['D-H2']}"),
    ]))
    p.append("<p class='rk-small'>逐片外扩（mm）：</p>")
    p.append(table(("片号", "体积 mm³", "x", "y", "z", "合计", "轴", "方向"),
                   [(r["part"], f(r["volume_mm3"], 0), f(r["excess_x_mm"]),
                     f(r["excess_y_mm"]), f(r["excess_z_mm"]),
                     f(r["excess_total_mm"]), r["axis"], r["direction"])
                    for r in sorted(parts, key=lambda r: -float(r["excess_total_mm"]))]))
    img = out / "overlays" / "048_hammer.png"
    if img.is_file():
        p.append(f"<img class='rk-image' src='overlays/048_hammer.png' width='760'>")
    p.append("<section class='rk-item' data-item='048_hammer' "
             "data-options='放行|保留|再诊断'>"
             "<p class='rk-small'>对 048_hammer 的裁决</p></section>")

    p.append("<h2>4 release-002 草案</h2>")
    p.append(f"<p>status = <code>{html.escape(draft['status'])}</code>；"
             f"signed_off 为空 = <code>{draft['signed_off'] == {}}</code>；"
             f"在册 <b>{len(draft['assets'])}</b> 件、holds <b>{len(draft['holds'])}</b> 件；"
             f"本卡新增 {len(draft['added'])} 件。</p>")
    p.append(table(("新增件", "标记"),
                   [(i, triage.get(i, {}).get("tags", "")) for i in draft["added"]]))
    p.append(table(("holds", "reasons", "备注"),
                   [(h["id"], "/".join(h.get("reasons") or []), (h.get("note") or "")[:70])
                    for h in draft["holds"]]))
    p.append("<section class='rk-item' data-item='release-002' "
             "data-options='同意签发|修改名单后签发|暂不签发'>"
             "<p class='rk-small'>对 release-002 草案的裁决（本卡不签发）</p></section>")

    p.append("<h2>5 方法说明</h2><pre>" + html.escape(
        "分诊 v3（triage_v3.py）：通道只按七项 CPU 门禁定（全过 = ADMITTED_STANDARD；\n"
        "  任一不过或 coacd 不可裁决 = QUARANTINE；结构化拒收/无清单 = REJECTED）。\n"
        "  标记只用于复查，不影响通道：CAP_HIT（片数=42）、C2V_INTERIOR（c2v p95>5mm 且\n"
        "  离群点在视觉包围盒内 ≥0.5）、BBOX_INFLATION（任一轴绝对差>3mm）、\n"
        "  ARTICULATED_CANDIDATE（人工名单 037/050/059）。\n"
        "门禁 8：verify_ycb_mjwarp.py，--camera-fill 0.5，nworld=64 steps=200，与基线同一次运行。\n"
        "048_hammer 诊断（diag_hammer_bbox.py）：逐片比较世界系 AABB 与视觉 AABB 的三轴超出量。\n"
        "release-002 草案（release_draft.py）：release-001 的裁决不再被 v3 覆盖。") + "</pre>")
    p.append("<h2>6 表头说明 / 分组</h2><p>单位 mm；物体像素 % 为分割图计数；MAE 为物体区平均绝对误差。"
             "分组＝四节。</p>")
    p.append("<h2>7 样本清单</h2><p>第 1 节 11 件回收候选；第 2 节 85 件分诊差异；"
             "第 3 节 `048_hammer`；第 4 节 release-002 草案。</p>")
    p.append("<h2>8 预测与判定规则</h2><p>B-H1–B-H4、C-H1–C-H4、D-H1–D-H2 的实测与判定见报告正文。</p>")
    p.append("<h2>9 数值合理性自检与已知局限</h2><ul>"
             "<li>B-H1–B-H4、C-H1–C-H4 全部成立；D-H1 成立、D-H2 不成立（最大片只占 36.7%）。</li>"
             "<li>本卡不跑 CoACD，全部基于 H1b-2 已有产物；`pipeline/` 一个字未改。</li>"
             "<li>release-002 只是草案，`signed_off` 为空。</li>"
             "<li>11 件里 `050_medium_clamp` 与 `059_chain` 带 `ARTICULATED_CANDIDATE`，不作为刚体放行。</li>"
             "</ul>")
    p.append("<h2>10 复现命令</h2><pre>" + html.escape(
        "$PY <R>/triage_v3.py --triage <h1b2 triage.csv> --registry <h1b2 reg> \\\n"
        "    --v2 <h1a2 triage_v2.csv> --out <run>/b\n"
        "CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl env -u PYTHONPATH \\\n"
        "  <lxc>/miniconda3/envs/openvla-oft-mj313/bin/python pipeline/assets/verify_ycb_mjwarp.py \\\n"
        "  --worlds $(cat <run>/worlds-recover.list) --baseline <run>/baseline_worlds/*.xml \\\n"
        "  --nworld 64 --steps 200 --gate-baseline --camera-fill 0.5 \\\n"
        "  --out <run>/gate8_recover.json --png-dir <run>/gate8_png\n"
        "$PY <R>/diag_hammer_bbox.py --mjcf <h1b2>/mjcf/048_hammer/ycb_048_hammer.xml --out <run>/d\n"
        "$PY <R>/release_draft.py --h1b2-registry <reg> --release-001 <release-001/release.json> \\\n"
        "    --gate8 <run>/gate8_recover.json --triage-v3 <run>/b/triage_v3.csv \\\n"
        "    --out-dir <release-002-draft> --run-tag <tag>") + "</pre>")
    p.append("<script src='_review_kit/review_kit.js'></script></body></html>")
    (out / "index.html").write_text("\n".join(p), encoding="utf-8")
    print("wrote", out / "index.html", "candidates:", len(ids), "changed:", len(changed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
