#!/usr/bin/env python3
"""Build the H1a-4 review page: three-round framing, gate 8, auto-route."""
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


def f(v, d=3):
    try:
        return f"{float(v):.{d}f}"
    except (TypeError, ValueError):
        return "" if v is None else str(v)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--run2", required=True)
    ap.add_argument("--run3", required=True)
    ap.add_argument("--kit-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--commit", default="PENDING")
    args = ap.parse_args()
    run, r2, r3 = Path(args.run_dir), Path(args.run2), Path(args.run3)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "overlays").mkdir(exist_ok=True)
    (out / "_review_kit").mkdir(exist_ok=True)
    for name in ("review_kit.js", "review_kit.css", "README.md"):
        shutil.copy2(Path(args.kit_dir) / name, out / "_review_kit" / name)

    gnew = json.loads((run / "gate8_fill.json").read_text())      # H1a-4
    g3 = json.loads((r3 / "gate8_camfit.json").read_text())        # H1a-3
    g2 = json.loads((r2 / "gate8.json").read_text())               # H1a-2
    m2 = {r["body"]: r for r in g2["assets"]}
    m3 = {r["body"]: r for r in g3["assets"]}
    rows = []
    for r in gnew["assets"]:
        b = r["body"]
        rows.append((b,
                     f(100 * m2.get(b, {}).get("object_pixel_fraction"), 3),
                     f(100 * m3.get(b, {}).get("object_pixel_fraction"), 3),
                     f(100 * r["object_fraction_segment"], 3),
                     f(m2.get(b, {}).get("cpu_std"), 3), f(m3.get(b, {}).get("cpu_std"), 3),
                     f(r["cpu_std"], 3),
                     f(m2.get(b, {}).get("mae_object"), 2), f(m3.get(b, {}).get("mae_object"), 2),
                     f(r["mae_object"], 2),
                     "PASS" if gnew["render_gate"][b]["passed"] else "FAIL"))
    rows.sort(key=lambda x: x[3] and float(x[3]) or 0.0)
    fails = [b for b, v in gnew["render_gate"].items() if not v["passed"]
             and any(b == x["body"] for x in gnew["assets"])]
    biggest = max(gnew["assets"], key=lambda r: r.get("camera_fit_diag") or 0)["body"]
    focus = ["ycb_044_flat_screwdriver", "ycb_071-c_nine_hole_peg_test", biggest]
    for body in set(focus) | set(fails):
        for label, root in (("h1a2", r2), ("h1a3", r3), ("h1a4", run)):
            src = root / "gate8_png" / f"{body}_cpu_vs_mjwarp.png"
            if src.is_file():
                shutil.copy2(src, out / "overlays" / f"{label}-{body}.png")

    route = {}
    rp = run / "c" / "routing.json"
    if rp.is_file():
        route = json.loads(rp.read_text())

    p = ["<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'>"
         "<title>H1a-4 复核页</title>"
         "<link rel='stylesheet' href='_review_kit/review_kit.css'></head>",
         "<body data-page-id='h1a4-20260918T080454Z'>",
         "<h1>H1a-4 复核页 —— 三轮取景 / 门禁 8 / 按结果分流</h1>",
         f"<p class='rk-small'>提交：<code>{html.escape(args.commit)}</code>。</p>"]

    p.append("<h2>1 三轮取景对照</h2>")
    p.append("<p class='rk-small'>数据来源：H1a-2 ← <code>h1a2-20260918T042816Z/gate8.json</code>；"
             "H1a-3 ← <code>h1a3-20260918T061744Z/gate8_camfit.json</code>；"
             "本轮 ← <code>h1a4-20260918T080454Z/gate8_fill.json</code>。"
             "物体像素占比本轮用<b>分割图</b>计数（<code>object_fraction_segment</code>），"
             "前两轮只有模态背景法（<code>object_pixel_fraction</code>）。</p>")
    p.append(table(("id", "H1a-2 objpx %", "H1a-3 objpx %", "本轮 objpx %",
                    "H1a-2 cpu_std", "H1a-3 cpu_std", "本轮 cpu_std",
                    "H1a-2 MAE", "H1a-3 MAE", "本轮 MAE", "本轮判定"), rows))
    p.append("<h3>1.1 三个关键件的三轮渲染</h3>")
    for body in focus:
        for label in ("h1a2", "h1a3", "h1a4"):
            img = out / "overlays" / f"{label}-{body}.png"
            if img.is_file():
                p.append(f"<p class='rk-small'>{html.escape(body)} — {label}</p>"
                         f"<img class='rk-image' src='overlays/{label}-{body}.png' width='760'>")
    p.append("<section class='rk-item' data-item='framing' "
             "data-options='接受新装置|回到固定相机|改 fill 值重测'>"
             "<p class='rk-small'>对取景规则的裁决</p></section>")

    p.append("<h2>2 门禁 8 结果</h2>")
    p.append(table(("项", "值"), [
        ("floor（MAE-object 最大）", f(gnew["baseline_mae_max"], 3)),
        ("floor 来自", ", ".join(r["body"] for r in gnew["baseline"])),
        ("camera_fill", f(gnew.get("camera_fill"))),
        ("基线取景", "全部取景（body 兜底查找）"),
        ("资产 PASS / FAIL", f"{sum(1 for v in gnew['render_gate'].values() if v['passed'])} / "
                            f"{len(fails)}"),
        ("兜底重渲触发件", ", ".join(r["body"] for r in gnew["assets"]
                                     if r.get("camera_refit_applied")) or "无"),
    ]))
    for body in fails:
        img = out / "overlays" / f"h1a4-{body}.png"
        if img.is_file():
            p.append(f"<p class='rk-small'>{html.escape(body)}</p>"
                     f"<img class='rk-image' src='overlays/h1a4-{body}.png' width='760'>")
        p.append(f"<section class='rk-item' data-item='gate8-{html.escape(body)}' "
                 "data-options='接受 FAIL 并移出 release|重跑|单独分析'>"
                 f"<p class='rk-small'>{html.escape(gnew['render_gate'][body]['detail'])}</p></section>")

    p.append("<h2>3 按结果分流</h2>")
    if route:
        p.append(table(("id", "触发", "原因", "壁厚比", "去向", "标准档片数",
                        "分流后片数", "标准档状态", "分流后状态", "峰值内存 GiB", "耗时 s"),
                       [(k, v.get("triggered"), v.get("reason"), f(v.get("thickness_ratio"), 4),
                         v.get("routed_to"), v.get("standard_part_count"),
                         v.get("routed_part_count"), v.get("standard_status"),
                         v.get("routed_status"),
                         f(v.get("peak_kb", 0) / 1048576, 2) if v.get("peak_kb") else "",
                         f(v.get("seconds"), 0)) for k, v in sorted(route.items())]))
    else:
        p.append("<p class='rk-small'>（分流结果尚未生成）</p>")
    p.append("<section class='rk-item' data-item='auto-route' "
             "data-options='接受分流规则|调整触发条件|维持人工分流'>"
             "<p class='rk-small'>对按结果分流的裁决</p></section>")

    p.append("<h2>4 方法说明</h2><pre>" + html.escape(
        "取景：fit_probe_camera()（verify_ycb_mjwarp.py）。真实 AABB = 每个 geom 的\n"
        "  geom_aabb 八个角点经 geom_xmat/geom_xpos 变换后的包络（不再用 geom_rbound）。\n"
        "  距离 = diag / (2*fill*tan(fovy/2))，fill=0.5；只沿原方向移动，不改朝向。\n"
        "  body 查找：先按名，找不到就取世界直接子 body 中带几何体最多者（LIBERO 的 `object`）。\n"
        "  渲染后按分割图数物体像素；<1% 则距离减半重渲一次（camera_refit_applied）。\n"
        "分流：route_after_ladder()（ingest_ycb.py）。标准档撞 42 上限或阶梯全 FAIL 时，\n"
        "  按壁厚中位数/对角线 <0.02 选 thin_wall，否则 complex_rigid，只重跑一次。") + "</pre>")
    p.append("<h2>5 表头说明 / 分组</h2><p>objpx % 为物体占画面的像素比例；cpu_std 为 CPU 渲染"
             "像素标准差（门禁要求 ≥1.0）；MAE 为物体区 CPU/MJWarp 平均绝对误差。分组＝三节。</p>")
    p.append("<h2>6 样本清单</h2><p>1/2 节：release-001 的 39 件 + 6 件 LIBERO 基线（4 件可加载）；"
             "3 节：C 节三件（065-b_cups、050_medium_clamp、008_pudding_box）。</p>")
    p.append("<h2>7 预测与判定规则</h2><p>B-H1–B-H6 与 C-H1–C-H4 的实测与判定见报告正文。</p>")
    p.append("<h2>8 数值合理性自检</h2><p>见报告正文（floor 来源、三轮对照、兜底重渲触发件）。</p>")
    p.append("<h2>9 已知局限</h2><ul>"
             "<li>2 件 <code>basin_faucet_*</code> 基线因同事机器绝对纹理路径无法加载。</li>"
             "<li>H1a-2/H1a-3 的物体像素占比用的是模态背景法，本轮用分割法，两者不是同一个量。</li>"
             "<li>分流只在标准档触发，且只重跑一次，不递归。</li></ul>")
    p.append("<h2>10 复现命令</h2><pre>" + html.escape(
        "CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl env -u PYTHONPATH \\\n"
        "  <lxc>/miniconda3/envs/openvla-oft-mj313/bin/python pipeline/assets/verify_ycb_mjwarp.py \\\n"
        "  --worlds <39> --baseline <6> --nworld 64 --steps 200 --gate-baseline \\\n"
        "  --camera-fill 0.5 --out <run>/gate8_fill.json --png-dir <run>/gate8_png\n"
        "$PY pipeline/assets/ingest_ycb.py --ycb-root <in> --work <work> --registry <reg> \\\n"
        "  --identity-ledger <ledger> --auto-route --out <manifest>\n"
        "$PY <R>/release_update.py --release-dir <release-001> --gate8 <run>/gate8_fill.json \\\n"
        "  --registry <h1b2 reg> --out-checks <run>/release_checks_v3.csv") + "</pre>")
    p.append("<script src='_review_kit/review_kit.js'></script></body></html>")
    (out / "index.html").write_text("\n".join(p), encoding="utf-8")
    print("wrote", out / "index.html", "fails:", fails, "focus:", focus)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
