#!/usr/bin/env python3
"""Build the H1b-1b static review page from manifests, ladder records and PNGs."""
from __future__ import annotations

import argparse
import html
import json
import shutil
from pathlib import Path

OBJECTS = ("024_bowl", "037_scissors", "003_cracker_box")
GATES = ("watertight", "scale", "frame", "coacd", "collision", "mass", "friction")


def _table(headers, rows):
    out = ["<table><thead><tr>" + "".join(f"<th>{html.escape(h)}</th>" for h in headers) + "</tr></thead><tbody>"]
    for row in rows:
        out.append("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in row) + "</tr>")
    out.append("</tbody></table>")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--registry", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--commit", default="f64b25e")
    args = ap.parse_args()
    run = Path(args.run_dir); work = Path(args.work); reg = Path(args.registry); out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "overlays").mkdir(exist_ok=True)
    for oid in OBJECTS:
        src = run / "overlays" / oid
        if src.exists():
            shutil.copytree(src, out / "overlays" / oid, dirs_exist_ok=True)

    assets = {}
    for oid in OBJECTS:
        data = json.loads((reg / f"{oid}.manifest.json").read_text())
        assets[oid] = next(iter(data["assets"].values()))
    ladders = {oid: json.loads((work / "coacd" / oid / "ladder.json").read_text()) for oid in OBJECTS}

    questions = [
        ("Q1", "024_bowl 的 coacd 不可裁决：内腔探针在 30/50/70/90% 高度都没有部件包住，当前度量对开口网格不适用。",
         "选项：(a) 等 H1c 的新度量方法，暂不入库；(b) 其他。", "024_bowl"),
        ("Q2", "037_scissors 的阶梯结果：0.05 FAIL 后 0.03 PASS，部件数从 11 变 19。",
         "选项：(a) 接受 chosen 那一次；(b) 其他。", "037_scissors"),
        ("Q3", "003_cracker_box 的装填状态：YCB 实测质量 453 g，编译质量与有效密度见下表。",
         "选项：(a) 记为 packaged_full_uniform；(b) 记为 unknown_fill；(c) 其他。", "003_cracker_box"),
    ]

    parts = [
        "<!doctype html><html><head><meta charset='utf-8'><title>H1b-1b review</title>",
        "<style>body{font-family:sans-serif;max-width:1200px;margin:2rem auto;line-height:1.5}",
        "table{border-collapse:collapse;margin:1rem 0}th,td{border:1px solid #bbb;padding:4px 8px}",
        "img{margin:4px;border:1px solid #ddd}.q{background:#fff7e6;border:1px solid #f0c36d;padding:1rem;margin:1rem 0}",
        "</style></head><body>",
        "<h1>H1b-1b 人工复核页</h1>",
        f"<p>轮次：H1b-1b；时间：2026-09-16；提交：<code>{html.escape(args.commit)}</code>；"
        "结论：开口容器崩溃已修复，三件均重新入库；存疑项如下。</p>",
        "<h2>存疑项</h2>",
    ]
    for qid, text, options, oid in questions:
        parts.append(f"<div class='q'><h3>{qid}</h3><p>{html.escape(text)}</p><p>{html.escape(options)}</p>")
        for view in ("oblique", "side", "top"):
            img = f"overlays/{oid}/candidate.{view}.overlay.png"
            if (out / img).exists():
                parts.append(f"<a href='{img}'><img width='320' src='{img}'></a>")
        parts.append("<p>负责人裁决：____________________</p></div>")

    for oid in OBJECTS:
        a = assets[oid]
        parts.append(f"<h2>{oid}</h2>")
        rows = []
        chosen = ladders[oid][-1]
        for i, attempt in enumerate(ladders[oid], 1):
            metric = attempt.get("under")
            if metric is None:
                metric = "REFUSED"
            rows.append((i, attempt["threshold"], attempt["status"], attempt["part_count"], metric,
                         "yes" if attempt is chosen else "no"))
        parts.append(_table(("次序", "threshold", "status", "部件数", "solid_under", "chosen"), rows))
        parts.append(_table(("门", "状态", "detail"), [
            (g, "PASS" if a["gates"][g]["passed"] else "FAIL", a["gates"][g]["detail"][:220])
            for g in GATES
        ]))
        p = a["physics"]
        parts.append(_table(("type", "value"), [
            ("compiled mass kg", p["mass_kg"]),
            ("density kg/m3", p["density_kg_m3"]),
            ("parts", a["collision"]["part_count"]),
            ("extents m", a["extents_m"]),
        ]))
        for view in ("oblique", "side", "top"):
            for kind in ("collision", "visual", "overlay"):
                img = f"overlays/{oid}/candidate.{view}.{kind}.png"
                if (out / img).exists():
                    parts.append(f"<a href='{img}'><img width='320' src='{img}'></a>")
    parts.append(f"<footer><p>证据目录：<code>{html.escape(str(run))}</code></p></footer></body></html>")
    (out / "index.html").write_text("\n".join(parts), encoding="utf-8")
    copied = sum(1 for _ in (out / "overlays").rglob("*.png"))
    print(f"wrote {out / 'index.html'} with {copied} images")


if __name__ == "__main__":
    main()
