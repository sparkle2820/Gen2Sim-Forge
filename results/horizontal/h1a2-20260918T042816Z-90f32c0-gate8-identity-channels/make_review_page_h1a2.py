#!/usr/bin/env python3
"""Build the H1a-2 review page: gate 8, duplicate groups, channel data."""
from __future__ import annotations

import argparse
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


def f(v, digits=3):
    try:
        return f"{float(v):.{digits}f}"
    except (TypeError, ValueError):
        return str(v)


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

    gate = json.loads((run / "gate8.json").read_text())
    dupes = json.loads((run / "duplicate_groups.json").read_text())
    chan = json.loads((run / "e" / "channel_summary.json").read_text())
    gdata = (json.loads((run / "g" / "channel_data.json").read_text())
             if (run / "g" / "channel_data.json").is_file() else {})

    png_dir = run / "gate8_png"
    fail_bodies = [b for b, v in gate["render_gate"].items() if not v["passed"]]
    for body in fail_bodies:
        src = png_dir / f"{body.replace('ycb_', '')}_cpu_vs_mjwarp.png"
        if not src.is_file():
            src = png_dir / f"{body}_cpu_vs_mjwarp.png"
        if src.is_file():
            shutil.copy2(src, out / "overlays" / f"gate8-{body}.png")

    channel_reps = ["033_spatula", "029_plate", "027_skillet"]
    for oid in channel_reps:
        src = run / "render" / oid / "candidate_collision_visual_overlay_grid.png"
        if src.is_file():
            shutil.copy2(src, out / "overlays" / f"channel-{oid}.png")

    def rows_of(records, role):
        out_rows = []
        for r in records:
            verdict = gate["render_gate"].get(r["body"], {})
            out_rows.append((r["body"], r["finite"], f(r["cpu_std"], 2), f(r["mjwarp_std"], 2),
                             f(r["mae_object"], 2), f(r["mae_vflip"], 2),
                             "PASS" if verdict.get("passed") else "FAIL",
                             f(100 * r["object_pixel_fraction"], 1)))
        return out_rows

    p = []
    p.append("<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'>"
             "<title>H1a-2 复核页</title>"
             "<link rel='stylesheet' href='_review_kit/review_kit.css'></head>")
    p.append("<body data-page-id='h1a2-20260918T042816Z'>")
    p.append("<h1>H1a-2 复核页 —— 门禁 8 / 重复组 / 两条通道</h1>")
    p.append(f"<p class='rk-small'>提交：<code>{html.escape(args.commit)}</code>。"
             "本页用 <code>_review_kit</code> 记录裁决并导出 JSON（默认落在 `~/Downloads/`）。</p>")

    # ---- section 1: gate 8
    p.append("<h2>1 门禁 8（GPU0）</h2>")
    p.append("<p>判据下限 floor = 本次运行里 LIBERO 基线资产的最差 MAE-object。</p>")
    p.append(table(("项", "值"), [
        ("floor（MAE-object 最大值）", f(gate["baseline_mae_max"], 3)),
        ("floor 来自", ", ".join(r["body"] for r in gate["baseline"]
                                if abs(r["mae_object"] - gate["baseline_mae_max"]) < 1e-9)),
        ("基线行数 / 资产行数 / 错误数",
         f"{len(gate['baseline'])} / {len(gate['assets'])} / {len(gate['errors'])}"),
        ("资产 PASS / FAIL",
         f"{sum(1 for v in gate['render_gate'].values() if v['passed'])} / "
         f"{sum(1 for v in gate['render_gate'].values() if not v['passed'])}"),
    ]))
    p.append("<h3>1.1 LIBERO 基线</h3>")
    p.append(table(("body", "finite", "cpu_std", "mjwarp_std", "MAE obj", "MAE vflip",
                    "判定", "物体像素 %"), rows_of(gate["baseline"], "baseline")))
    p.append("<h3>1.2 被测资产（release-001 的 39 件）</h3>")
    p.append(table(("body", "finite", "cpu_std", "mjwarp_std", "MAE obj", "MAE vflip",
                    "判定", "物体像素 %"), rows_of(gate["assets"], "asset")))
    if gate["errors"]:
        p.append("<h3>1.3 错误行</h3>")
        p.append(table(("路径", "错误"), [(e[0].split("/")[-1], e[1][:160]) for e in gate["errors"]]))
    p.append("<h3>1.4 FAIL 件的 CPU / MJWarp 对比图</h3>")
    for body in fail_bodies:
        img = out / "overlays" / f"gate8-{body}.png"
        if img.is_file():
            p.append(f"<h4>{html.escape(body)}</h4><img class='rk-image' src='overlays/gate8-{body}.png' width='900'>")
        else:
            p.append(f"<h4>{html.escape(body)}</h4><p class='rk-small'>（对比图未生成）</p>")
    for body in fail_bodies:
        g = gate["render_gate"][body]
        p.append(f"<section class='rk-item' data-item='gate8-{html.escape(body)}' "
                 "data-options='接受 FAIL 并移出 release|重跑|单独分析'>")
        p.append(f"<h3>{html.escape(body)}</h3><p class='rk-small'>{html.escape(str(g.get('detail', '')))}</p>")
        p.append("</section>")

    # ---- section 2: duplicate groups
    p.append("<h2>2 重复组（身份账本合并）</h2>")
    if not dupes:
        p.append("<p>没有重复组。</p>")
    for group in dupes:
        p.append(f"<h3>geometry_hash <code>{html.escape(group['geometry_hash'])}</code></h3>")
        p.append(table(("字段", "组内是否相同"), [
            ("visual_mesh_sha256", group["visual_mesh_sha256_same"]),
            ("collision_hash", group["collision_hash_same"]),
            ("mjcf_sha256", group["mjcf_sha256_same"]),
            ("upstream_archive_sha256", group["upstream_archive_sha256_same"]),
        ]))
        p.append(table(("id", "visual_mesh_sha256", "collision_hash", "mjcf_sha256"),
                       [(m["id"], str(m["visual_mesh_sha256"])[:16],
                         str(m["collision_hash"])[:16], str(m["mjcf_sha256"])[:16])
                        for m in group["members"]]))
        p.append(f"<section class='rk-item' data-item='dup-{html.escape(group['geometry_hash'])}' "
                 "data-options='保留第一件|保留指定件|两件都留并标记 VARIANT'>")
        p.append("<p class='rk-small'>负责人裁决（请在意见框写清保留哪一件）</p></section>")

    # ---- section 3: channels
    p.append("<h2>3 两条通道与预筛门</h2>")
    p.append("<h3>3.1 预筛通道件数（E 节）</h3>")
    p.append(table(("通道", "件数", "规则"),
                   [(k, v["count"], chan["rules"].get(k, ""))
                    for k, v in chan["channels"].items()]))
    p.append("<h3>3.2 通道 × 原症状（件数）</h3>")
    cross = chan["cross_table"]
    symptoms = sorted({s for row in cross.values() for s in row})
    p.append(table(("通道", *symptoms),
                   [(ch, *[row.get(s, 0) for s in symptoms]) for ch, row in cross.items()]))
    p.append("<h3>3.3 G 节通道数据</h3>")
    if not gdata:
        p.append("<p class='rk-small'>（G 节数据尚未生成）</p>")
    else:
        for channel, payload in gdata.items():
            p.append(f"<h4>{html.escape(channel)}</h4>")
            p.append(table(("id", "档位", "各档 threshold/status/parts", "选中档片数",
                            "选中档状态", "coacd 对称 Hausdorff", "耗时 s", "ingested"),
                           [(r["id"], r["profile"], r["ladder"], r["chosen_parts"],
                             r.get("coacd_status"), f(r.get("coacd_norm_hausdorff"), 5),
                             f(r["seconds"], 0), r["ingested"])
                            for r in payload]))
        p.append("<h4>代表件叠加图（浅灰背景，来自 G 节产物）</h4>")
        for oid in channel_reps:
            img = out / "overlays" / f"channel-{oid}.png"
            if img.is_file():
                p.append(f"<p>{html.escape(oid)}</p>"
                         f"<img class='rk-image' src='overlays/channel-{oid}.png' width='900'>")
    p.append("<p class='rk-small'>本部分只作为门禁上限讨论的输入，不设裁决项。</p>")

    p.append("<h2>4 方法说明</h2><pre>" + html.escape(
        "门禁 8：pipeline/assets/verify_ycb_mjwarp.py，nworld=64 steps=200，CUDA_VISIBLE_DEVICES=0；\n"
        "  判据 = 步进数值有限 + CPU/MJWarp 物体区 MAE ≤ 本次运行基线的最差值。\n"
        "身份合并：merge_identity.py 把 85 份单件账本重放进一个新账本，fail-closed 地拒绝重复 geometry。\n"
        "预筛通道：triage_v2.py，INTERACTIVE（人工名单）→ THIN_WALL（壁厚比<0.02）→\n"
        "  COMPLEX_RIGID（实体度<0.5 或连通分量>=3）→ SIMPLE_RIGID。") + "</pre>")
    p.append("<h2>5 表头说明 / 分组</h2><p>MAE 为 0–255 像素尺度；finite 为全部世界步进后数值有限；"
             "物体像素 % 为判定为非背景的像素占比。分组＝三节（门禁 8 / 重复组 / 通道数据）。</p>")
    p.append("<h2>6 样本清单</h2><p>门禁 8：release-001 的 39 件 + 6 件 LIBERO 基线（4 件可加载）；"
             "重复组：037-a_scissors 与 037_scissors；通道：85 件 H1b-2 资产。</p>")
    p.append("<h2>7 预测与判定规则</h2><p>B-H1/B-H2/B-H3、C-H1/C-H2/C-H3、E-H1..E-H4、G-H1..G-H3 "
             "的实测与判定见报告正文；本页只呈现数据。</p>")
    p.append("<h2>8 数值合理性自检</h2><p>见报告正文（含 floor 来源、错误行、重复组字段一致性）。</p>")
    p.append("<h2>9 已知局限</h2><ul>"
             "<li>2 件 LIBERO 基线引用了同事机器上的绝对纹理路径，无法加载，floor 只由 4 件定义。</li>"
             "<li>LIBERO 资产 XML 本身没有关节；为保证可步进，基线世界在顶层 body 上注入了一个 free joint。</li>"
             "<li>G 节片数超过门禁上限 42 是预期现象，数据只用于讨论上限，不放行任何资产。</li>"
             "<li>E 节实体度对 84/85 件不可靠（视觉网格非 watertight），COMPLEX_RIGID 实际由连通分量驱动。</li>"
             "</ul>")
    p.append("<h2>10 复现命令</h2><pre>" + html.escape(
        "CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl env -u PYTHONPATH \\\n"
        "  <lxc>/miniconda3/envs/openvla-oft-mj313/bin/python pipeline/assets/verify_ycb_mjwarp.py \\\n"
        "  --worlds <39 world xml> --baseline <6 baseline world xml> --nworld 64 --steps 200 \\\n"
        "  --gate-baseline --out <run>/gate8.json --png-dir <run>/gate8_png\n"
        "$PY <R>/merge_identity.py --source-registry <h1b2 registry> --out <merged>\n"
        "$PY <R>/triage_v2.py --triage <h1b2 triage.csv> --work <h1b2 derived> \\\n"
        "  --registry <h1b2 registry> --out <run>/e\n"
        "$PY <R>/make_review_page_h1a2.py --run-dir <run> --kit-dir results/horizontal/_review_kit \\\n"
        "  --out ~/horizontal_review/h1a2-<TS>") + "</pre>")
    p.append("<script src='_review_kit/review_kit.js'></script></body></html>")
    (out / "index.html").write_text("\n".join(p), encoding="utf-8")
    print("wrote", out / "index.html", "fail items:", fail_bodies)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
