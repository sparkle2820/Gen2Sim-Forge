#!/usr/bin/env python3
"""H1a-3 D1: calibrate the hull-gap concavity proxy against the real outcomes."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

run = Path(sys.argv[1])
conc = list(csv.DictReader((run / "d" / "concavity.csv").open()))
v2 = list(csv.DictReader(Path(sys.argv[3]).open()))
out = Path(sys.argv[2])


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


conc_by = {r["id"]: r for r in conc}
v2_by = {r["id"]: r for r in v2}
ids = [r["id"] for r in v2]

POSITIVE = {"SANITY:part_cap_hit", "COACD_FAIL:ladder_exhausted"}
rows = []
for oid in ids:
    c = conc_by.get(oid, {})
    v = v2_by.get(oid, {})
    rows.append({
        "id": oid,
        "hull_gap_p50": num(c.get("p50")),
        "hull_gap_p95": num(c.get("p95")),
        "hull_gap_max": num(c.get("max")),
        "symptom": v.get("symptom", ""),
        "positive": v.get("symptom", "") in POSITIVE,
        "thickness_ratio": num(v.get("thickness_ratio")),
        "components": num(v.get("components")),
        "channel": v.get("channel", ""),
    })

pos = [r for r in rows if r["positive"]]
neg = [r for r in rows if not r["positive"]]
pos95 = sorted(r["hull_gap_p95"] for r in pos if r["hull_gap_p95"] is not None)
neg95 = sorted(r["hull_gap_p95"] for r in neg if r["hull_gap_p95"] is not None)


def median(v):
    return v[len(v) // 2] if v else None


scan = []
for step in range(1, 31):
    t = step / 100.0
    flagged = [r for r in rows if (r["hull_gap_p95"] or -1) >= t]
    hit = [r for r in flagged if r["positive"]]
    scan.append({
        "threshold": t, "flagged": len(flagged), "hit": len(hit),
        "missed": len(pos) - len(hit), "false_positive": len(flagged) - len(hit),
    })

# the two existing candidates, scanned on their own axes
ratio_scan = []
for step in range(1, 31):
    t = step / 100.0
    flagged = [r for r in rows if (r["thickness_ratio"] or 1.0) < t]
    hit = [r for r in flagged if r["positive"]]
    ratio_scan.append({"threshold": t, "flagged": len(flagged), "hit": len(hit),
                       "missed": len(pos) - len(hit),
                       "false_positive": len(flagged) - len(hit)})
comp_scan = []
for t in (2, 3, 4, 5, 8, 10, 20, 50, 100):
    flagged = [r for r in rows if (r["components"] or 0) >= t]
    hit = [r for r in flagged if r["positive"]]
    comp_scan.append({"threshold": t, "flagged": len(flagged), "hit": len(hit),
                      "missed": len(pos) - len(hit),
                      "false_positive": len(flagged) - len(hit)})


def best_operating(entries, max_flagged=30):
    good = [e for e in entries if e["flagged"] <= max_flagged]
    return max(good, key=lambda e: e["hit"]) if good else None


lines = ["# 预筛门标定：凸包→网格间隙（hull gap）", ""]
lines.append("代理量：凸包表面点到网格表面的距离 / 包围盒对角线，方向 hull→mesh，"
             "n=20000、seed=0。%d 件计算成功，失败 %s。" % (
                 len(rows), [r["id"] for r in rows if r["hull_gap_p95"] is None]))
lines.append("")
lines.append("## 1 hull_gap_p95 排序（标 * 为撞顶或阶梯耗尽）")
lines.append("")
lines.append("| # | id | hull_gap_p95 | hull_gap_p50 | 症状 |")
lines.append("|---:|---|---:|---:|---|")
ordered = sorted([r for r in rows if r["hull_gap_p95"] is not None],
                 key=lambda r: -r["hull_gap_p95"])
for i, r in enumerate(ordered, 1):
    lines.append("| %d | %s%s | %.4f | %.4f | %s |" % (
        i, r["id"], " *" if r["positive"] else "",
        r["hull_gap_p95"], r["hull_gap_p50"] or 0.0, r["symptom"]))
lines.append("")
lines.append("## 2 阈值扫描（hull_gap_p95 ≥ t 判为复杂）")
lines.append("")
lines.append("| t | 判为复杂 | 命中 | 漏判 | 误判 |")
lines.append("|---:|---:|---:|---:|---:|")
for e in scan:
    lines.append("| %.2f | %d | %d | %d | %d |" % (
        e["threshold"], e["flagged"], e["hit"], e["missed"], e["false_positive"]))
lines.append("")
lines.append("## 3 三个候选量并列")
lines.append("")
lines.append("正类 = 撞顶或阶梯耗尽的 %d 件。" % len(pos))
lines.append("")
hull_best = best_operating(scan)
ratio_best = best_operating(ratio_scan)
comp_best = best_operating(comp_scan)
lines.append("| 候选量 | 判定方向 | 最优工作点（判为复杂 ≤30） | 命中 | 漏判 | 误判 |")
lines.append("|---|---|---|---:|---:|---:|")
for name, best, direction in (
        ("hull_gap_p95", hull_best, "≥ t 判为复杂"),
        ("壁厚比 thickness_ratio", ratio_best, "< t 判为薄壁（取补集）"),
        ("连通分量数 components", comp_best, "≥ t 判为复杂")):
    if best is None:
        lines.append("| %s | %s | 无 | | | |" % (name, direction))
    else:
        lines.append("| %s | %s | t=%.2f（判为复杂 %d 件） | %d | %d | %d |" % (
            name, direction, best["threshold"], best["flagged"], best["hit"],
            best["missed"], best["false_positive"]))
lines.append("")
lines.append("## 4 参考点")
lines.append("")
lines.append("- 撞顶/耗尽件（正类）的 hull_gap_p95 中位数：%s" %
             ("%.4f" % median(pos95) if pos95 else "n/a"))
lines.append("- 其余件（负类）的 hull_gap_p95 中位数：%s" %
             ("%.4f" % median(neg95) if neg95 else "n/a"))
_c003 = num((conc_by.get("003_cracker_box") or {}).get("p95"))
lines.append("- `003_cracker_box` 的 hull_gap_p95：%s" %
             ("%.4f" % _c003 if _c003 is not None else "n/a"))
cups = [conc_by[o]["p95"] for o in conc_by if o.startswith("065-") and conc_by[o]["p95"]]
lines.append("- 10 只杯子的 hull_gap_p95 中位数：%s" %
             ("%.4f" % median(sorted(float(x) for x in cups)) if cups else "n/a"))
lines.append("")
out.write_text("\n".join(lines) + "\n", encoding="utf-8")

summary = {
    "n_positive": len(pos), "n_negative": len(neg),
    "positive_p95_median": median(pos95), "negative_p95_median": median(neg95),
    "D-H1": bool(pos95 and neg95 and median(pos95) > median(neg95)),
    "best_hull": hull_best, "best_ratio": ratio_best, "best_components": comp_best,
    "D-H2": bool(hull_best and hull_best["hit"] >= 15),
    "003_p95": num((conc_by.get("003_cracker_box") or {}).get("p95")),
    "cups_p95_median": median(sorted(float(x) for x in cups)) if cups else None,
}
summary["D-H3"] = bool(summary["003_p95"] is not None and summary["cups_p95_median"] is not None
                       and summary["003_p95"] < summary["cups_p95_median"])
print(json.dumps(summary, indent=2, ensure_ascii=False))
(run / "d" / "calibration.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
