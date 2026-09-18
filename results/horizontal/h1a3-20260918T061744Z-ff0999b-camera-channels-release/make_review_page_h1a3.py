#!/usr/bin/env python3
"""Build the H1a-3 review page: camera fit, gate 8, concavity proxy, channels."""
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


def f(v, digits=3):
    try:
        return f"{float(v):.{digits}f}"
    except (TypeError, ValueError):
        return "" if v is None else str(v)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--old-run", required=True)
    ap.add_argument("--kit-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--commit", default="PENDING")
    args = ap.parse_args()
    run, old_run = Path(args.run_dir), Path(args.old_run)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "overlays").mkdir(exist_ok=True)
    (out / "_review_kit").mkdir(exist_ok=True)
    for name in ("review_kit.js", "review_kit.css", "README.md"):
        shutil.copy2(Path(args.kit_dir) / name, out / "_review_kit" / name)

    new = json.loads((run / "gate8_camfit.json").read_text())
    old = json.loads((old_run / "gate8.json").read_text())
    old_by = {r["body"]: r for r in old["assets"]}
    rows_old = {r["body"]: r for r in old["assets"]}
    cam_rows = []
    for r in new["assets"]:
        o = old_by.get(r["body"], {})
        cam_rows.append((r["body"],
                         f(100 * o.get("object_pixel_fraction"), 3),
                         f(100 * r["object_pixel_fraction"], 3),
                         f(o.get("cpu_std"), 3), f(r["cpu_std"], 3),
                         f(o.get("mae_object"), 2), f(r["mae_object"], 2),
                         "PASS" if new["render_gate"][r["body"]]["passed"] else "FAIL"))
    cam_rows.sort(key=lambda row: float(row[2]) if row[2] else 0.0)

    fails = [b for b, v in new["render_gate"].items() if not v["passed"]
             and any(b == r["body"] for r in new["assets"])]
    focus = ["ycb_071-c_nine_hole_peg_test"] + [r[0] for r in cam_rows[:3]
                                                if r[0] != "ycb_071-c_nine_hole_peg_test"][:2]
    for body in set(fails) | set(focus):
        for label, root in (("after", run), ("before", old_run)):
            src = root / "gate8_png" / f"{body}_cpu_vs_mjwarp.png"
            if src.is_file():
                shutil.copy2(src, out / "overlays" / f"gate8-{label}-{body}.png")

    conc = list(csv.DictReader((run / "d" / "concavity.csv").open()))
    calib = json.loads((run / "d" / "calibration.json").read_text())
    anchors = json.loads((run / "d" / "synthetic_anchors.json").read_text())
    cdata = (json.loads((run / "c" / "channel_data.json").read_text())
             if (run / "c" / "channel_data.json").is_file() else {})

    channels = {}
    for r in conc:
        pass

    p = []
    p.append("<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'>"
             "<title>H1a-3 复核页</title>"
             "<link rel='stylesheet' href='_review_kit/review_kit.css'></head>")
    p.append("<body data-page-id='h1a3-20260918T061744Z'>")
    p.append("<h1>H1a-3 复核页 —— 相机修正 / 门禁 8 / 凹度代理 / 通道重跑</h1>")
    p.append(f"<p class='rk-small'>提交：<code>{html.escape(args.commit)}</code>。"
             "用 <code>_review_kit</code> 记录裁决并导出 JSON。</p>")

    p.append("<h2>1 相机修正前后对照</h2>")
    p.append(f"<p>本轮 <code>--camera-fit 4.0</code>；上轮无自适应。"
             f"新 floor = {f(new['baseline_mae_max'], 3)}（上轮 {f(old['baseline_mae_max'], 3)}），"
             f"来自 {', '.join(r['body'] for r in new['baseline'])}。</p>")
    p.append(table(("id", "上轮物体像素 %", "本轮物体像素 %", "上轮 cpu_std", "本轮 cpu_std",
                    "上轮 MAE obj", "本轮 MAE obj", "本轮判定"), cam_rows))
    p.append("<h3>1.1 最小件与 071-c 的前后渲染</h3>")
    for body in focus:
        for label in ("before", "after"):
            img = out / "overlays" / f"gate8-{label}-{body}.png"
            if img.is_file():
                p.append(f"<p class='rk-small'>{html.escape(body)} —— {label}</p>"
                         f"<img class='rk-image' src='overlays/gate8-{label}-{body}.png' width='820'>")
    p.append("<section class='rk-item' data-item='camera-fit' "
             "data-options='接受新装置|保持旧装置|改 K 值重测'>"
             "<p class='rk-small'>对探针相机自适应的裁决</p></section>")

    p.append("<h2>2 门禁 8 结果</h2>")
    p.append(table(("id", "本轮 cpu_std", "本轮 MAE obj", "物体像素 %", "判定"),
                   [(r["body"], f(r["cpu_std"]), f(r["mae_object"], 2),
                     f(100 * r["object_pixel_fraction"], 3),
                     "PASS" if new["render_gate"][r["body"]]["passed"] else "FAIL")
                    for r in new["assets"] if not new["render_gate"][r["body"]]["passed"]] or
                   [("—", "—", "—", "—", "本轮无 FAIL")]))
    for body in fails:
        img = out / "overlays" / f"gate8-after-{body}.png"
        if img.is_file():
            p.append(f"<p class='rk-small'>{html.escape(body)}</p>"
                     f"<img class='rk-image' src='overlays/gate8-after-{body}.png' width='820'>")
        p.append(f"<section class='rk-item' data-item='gate8-{html.escape(body)}' "
                 "data-options='接受 FAIL 并移出 release|重跑|单独分析'>"
                 f"<p class='rk-small'>{html.escape(new['render_gate'][body]['detail'])}</p></section>")

    p.append("<h2>3 凹度代理标定</h2>")
    p.append("<p>代理量：凸包表面点 → 网格表面的距离 / 对角线，n=20000 seed=0。"
             "hull_gap_p95 全表见 <code>concavity.csv</code>。</p>")
    p.append(table(("候选量", "最优工作点（判为复杂 ≤30）", "命中", "漏判", "误判"),
                   [("hull_gap_p95", f"t={calib['best_hull']['threshold']:.2f}"
                                      if calib.get("best_hull") else "无",
                     (calib.get("best_hull") or {}).get("hit", ""),
                     (calib.get("best_hull") or {}).get("missed", ""),
                     (calib.get("best_hull") or {}).get("false_positive", "")),
                    ("壁厚比", f"t={calib['best_ratio']['threshold']:.2f}"
                             if calib.get("best_ratio") else "无",
                     (calib.get("best_ratio") or {}).get("hit", ""),
                     (calib.get("best_ratio") or {}).get("missed", ""),
                     (calib.get("best_ratio") or {}).get("false_positive", "")),
                    ("连通分量数", f"t={calib['best_components']['threshold']}"
                                if calib.get("best_components") else "无",
                     (calib.get("best_components") or {}).get("hit", ""),
                     (calib.get("best_components") or {}).get("missed", ""),
                     (calib.get("best_components") or {}).get("false_positive", ""))]))
    p.append("<p>正类 = 撞顶或阶梯耗尽 19 件；hull_gap_p95 中位数 "
             f"{f(calib['positive_p95_median'], 4)}（其余 {f(calib['negative_p95_median'], 4)}）。"
             f"003_cracker_box = {f(calib['003_p95'], 4)}；10 只杯子中位数 "
             f"{f(calib['cups_p95_median'], 4)}。</p>")
    p.append("<h3>3.1 合成参照件</h3>")
    p.append(table(("参照件", "p50", "p95", "max"),
                   [(k, f(v.get("p50"), 4), f(v.get("p95"), 4), f(v.get("max"), 4))
                    for k, v in anchors.items()]))
    p.append("<section class='rk-item' data-item='concavity-threshold' "
             "data-options='选定阈值 ____|再看别的代理量|维持现状'>"
             "<p class='rk-small'>凹度代理阈值裁决（本卡不擅自改分流规则）</p></section>")

    p.append("<h2>4 通道重跑结果</h2>")
    for channel, rows in cdata.items():
        p.append(f"<h3>{html.escape(channel)}</h3>")
        p.append(table(("id", "档位", "各档 threshold/status/parts", "选中档片数",
                        "选中档状态", "对称 Hausdorff", "耗时 s", "峰值内存 GiB", "ingested"),
                       [(r["id"], r["profile"], r["ladder"], r["chosen_parts"],
                         r.get("chosen_status"), f(r.get("norm_hausdorff"), 5),
                         f(r["seconds"], 0),
                         f(r["peak_kb"] / 1048576, 2) if r.get("peak_kb") else "",
                         r["ingested"]) for r in rows]))
    p.append("<p class='rk-small'>本部分作为门禁上限讨论的输入，不设裁决项。</p>")

    p.append("<h2>5 方法说明</h2><pre>" + html.escape(
        "相机自适应：verify_ycb_mjwarp.py 的 fit_probe_camera()，在已编译模型上把 probe 相机沿原方向\n"
        "  移到 max(K*物体AABB对角线, 0.08) m 处；K=0 表示完全不调整（与改动前逐位相同）。\n"
        "  被测 body 及其子 body 的几何体参与 AABB，排除 _floor；不改 cam_quat/xyaxes。\n"
        "凹度代理：concavity.py 的 hull_gap()，凸包表面点 → 网格表面距离 / 对角线。\n"
        "通道重跑：complex_rigid 阈值改为 0.02/0.01/0.005（米）；被 KILL 的杯子用 P=2 重跑。") + "</pre>")
    p.append("<h2>6 表头说明 / 分组</h2><p>物体像素 % 为判定为非背景的像素占比；"
             "cpu_std 为 CPU 渲染像素标准差（门禁要求 ≥1.0）；MAE obj 为物体区 CPU/MJWarp 平均绝对误差。"
             "分组＝四节。</p>")
    p.append("<h2>7 样本清单</h2><p>相机对照与门禁 8：release-001 的 39 件 + 6 件 LIBERO 基线（4 件可加载）；"
             "凹度：85 件 H1b-2 资产；通道：C1 12 件 + C2 3 件。</p>")
    p.append("<h2>8 预测与判定规则</h2><p>B-H1–H5 / C-H1–H4 / D-H1–D4 的实测与判定见报告正文。</p>")
    p.append("<h2>9 数值合理性自检与已知局限</h2><ul>"
             "<li>LIBERO 基线按名查不到 body（其 body 名为 <code>object</code>），因此本轮基线没有被重新取景，"
             "floor 与上轮相同。</li>"
             "<li>2 件 <code>basin_faucet_*</code> 基线因同事机器绝对纹理路径无法加载。</li>"
             "<li>K=4 对多数资产是「拉远」（物体像素占比反而下降），只对最小的件是「拉近」。</li>"
             "<li>凹度代理的合成参照件量级与规划方一致（杯壁 p95 0.1586 vs 0.1582），"
             "半球壳偏低（0.204 vs 0.353）。</li></ul>")
    p.append("<h2>10 复现命令</h2><pre>" + html.escape(
        "CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl env -u PYTHONPATH \\\n"
        "  <lxc>/miniconda3/envs/openvla-oft-mj313/bin/python pipeline/assets/verify_ycb_mjwarp.py \\\n"
        "  --worlds <39> --baseline <6> --nworld 64 --steps 200 --gate-baseline \\\n"
        "  --camera-fit 4.0 --out <run>/gate8_camfit.json --png-dir <run>/gate8_png\n"
        "$PY <R>/concavity.py --work <h1b2 derived> --triage <h1b2 triage.csv> --out <run>/d\n"
        "$PY <R>/prefilter_calibration.py <run> <run>/d/prefilter_calibration.md <triage_v2.csv>\n"
        "$PY <R>/merge_identity_v2.py --source-registry <h1b2 reg> --out <merged> \\\n"
        "  --alias '037_scissors=YCB:037-a_scissors'\n"
        "$PY <R>/release_signoff.py --release-dir <release-001> --gate8 <run>/gate8_camfit.json \\\n"
        "  --registry <h1b2 reg> --merged <merged> --out-checks <run>/release_checks_v2.csv") + "</pre>")
    p.append("<script src='_review_kit/review_kit.js'></script></body></html>")
    (out / "index.html").write_text("\n".join(p), encoding="utf-8")
    print("wrote", out / "index.html", "fails:", fails, "focus:", focus)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
