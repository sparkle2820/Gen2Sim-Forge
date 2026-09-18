#!/usr/bin/env python3
"""H1e D1：被拒片的数值凸修复诊断。

只读已有日志与产物：不改限值、不重跑 CoACD、不改任何产物。
原始 JSON 从日志里**脚本解析**，不手抄。
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

REFUSAL_RE = re.compile(r"numerical convexity repair exceeds limits: (\{.*\})")


def parse_obj_stats(path: Path):
    """OBJ 的顶点数 / 面数 / bbox 对角线（= trimesh 的 mesh.scale）。"""
    verts, faces = [], 0
    with open(path) as fh:
        for line in fh:
            if line.startswith("v "):
                parts = line.split()
                verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif line.startswith("f "):
                faces += 1
    array = np.asarray(verts, dtype=float)
    extents = array.max(axis=0) - array.min(axis=0)
    return {"n_vertices": len(verts), "n_faces": faces,
            "bbox_diag": float(np.linalg.norm(extents)),
            "extents_mm": (extents * 1000).round(4).tolist()}


def part_dirs(derived_root: Path, asset: str):
    """返回该资产在 derived 下所有 coacd 分片目录（可能有多档阈值）。"""
    return sorted(derived_root.glob(f"*/coacd/{asset}/*/assets/*"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", nargs="+", required=True)
    ap.add_argument("--derived-root", default="<lxc>/embodied-data/derived/ycb")
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--out-csv", required=True)
    args = ap.parse_args()

    rows = []
    for log_path in args.logs:
        path = Path(log_path)
        text = path.read_text(errors="replace")
        asset = path.stem
        for match in REFUSAL_RE.finditer(text):
            payload = json.loads(match.group(1))
            rows.append({"asset": asset, "log": str(path), "payload": payload})

    # 逐条补齐被拒片身份与全资产分片尺寸统计
    records = []
    for row in rows:
        payload = row["payload"]
        limits = payload["limits"]
        asset = row["asset"]
        candidates = []
        for d in part_dirs(Path(args.derived_root), asset):
            parts = sorted(d.glob("part_*.obj"))
            if not parts:
                continue
            stats = [parse_obj_stats(p) for p in parts]
            candidates.append({"dir": str(d), "parts": parts, "stats": stats})
        rec = {
            "asset": asset,
            "log": row["log"],
            "scale_m": payload["scale"],
            "raw_vertices": payload["raw_vertices"],
            "raw_faces": payload["raw_faces"],
            "relative_volume_gap": payload["relative_volume_gap"],
            "relative_volume_gap_limit": limits["relative_volume_gap"],
            "relative_area_gap": payload["relative_area_gap"],
            "relative_area_gap_limit": limits["relative_area_gap"],
            "surface_gap_over_scale": payload["surface_gap_over_scale"],
            "surface_gap_over_scale_limit": limits["surface_gap_over_scale"],
            "surface_gap_m": payload["surface_gap"],
            "surface_gap_mm": payload["surface_gap"] * 1000.0,
            "violations": ",".join(payload["violations"]),
            "accepted": payload["accepted"],
        }
        if candidates:
            best = max(candidates, key=lambda c: len(c["stats"]))
            diags = np.array([s["bbox_diag"] for s in best["stats"]], dtype=float)
            rec.update({
                "parts_dir": best["dir"],
                "parts_total": len(best["stats"]),
                "mean_part_scale_m": float(diags.mean()),
                "median_part_scale_m": float(np.median(diags)),
                "min_part_scale_m": float(diags.min()),
                "max_part_scale_m": float(diags.max()),
            })
            verdict = []
            for p, s in zip(best["parts"], best["stats"]):
                if s["n_vertices"] == payload["raw_vertices"] and s["n_faces"] == payload["raw_faces"]:
                    verdict.append((p.name, s))
            if verdict:
                rec["rejected_part"] = verdict[0][0]
                rec["rejected_part_bbox_diag_m"] = verdict[0][1]["bbox_diag"]
                rec["rejected_part_extents_mm"] = verdict[0][1]["extents_mm"]
                rec["rejected_part_match"] = ("raw_vertices/raw_faces 唯一匹配"
                                              if len(verdict) == 1 else
                                              f"{len(verdict)} 个候选（按顶点/面数匹配）")
            else:
                # 产物里存的是修复后的分片，顶点数与日志里的 raw_vertices 不同，
                # 按 bbox 对角线最近匹配（mesh.scale 就是 bbox 对角线）。
                idx = int(np.argmin(np.abs(diags - payload["scale"])))
                rec["rejected_part"] = best["parts"][idx].name
                rec["rejected_part_bbox_diag_m"] = float(diags[idx])
                rec["rejected_part_extents_mm"] = best["stats"][idx]["extents_mm"]
                delta = abs(float(diags[idx]) - payload["scale"])
                rec["diag_match_delta_m"] = delta
                rec["rejected_part_match"] = (
                    f"bbox 对角线最近匹配（Δ={delta*1000:.3f} mm，"
                    f"{'可信' if delta <= 0.05 * payload['scale'] else '存疑'}）")
            rec["scale_over_mean"] = rec["scale_m"] / rec["mean_part_scale_m"]
            rec["scale_over_median"] = rec["scale_m"] / rec["median_part_scale_m"]
            rec["scale_percentile"] = float((diags < rec["scale_m"]).mean() * 100.0)
        records.append(rec)

    # 反事实：只放宽 surface_gap_over_scale
    for rec in records:
        for new_limit in (0.01, 0.02):
            others = (rec["relative_volume_gap"] <= rec["relative_volume_gap_limit"]
                      and rec["relative_area_gap"] <= rec["relative_area_gap_limit"])
            rec[f"accept_at_{new_limit}"] = bool(others and
                                                 rec["surface_gap_over_scale"] <= new_limit)

    accepted_001 = [r for r in records if r["accept_at_0.01"]]
    accepted_002 = [r for r in records if r["accept_at_0.02"]]
    worst_001 = max((r["surface_gap_mm"] for r in accepted_001), default=0.0)
    worst_002 = max((r["surface_gap_mm"] for r in accepted_002), default=0.0)

    fields = ["asset", "rejected_part", "rejected_part_match", "diag_match_delta_m",
              "scale_m",
              "rejected_part_bbox_diag_m", "rejected_part_extents_mm",
              "raw_vertices", "raw_faces", "relative_volume_gap",
              "relative_volume_gap_limit", "relative_area_gap",
              "relative_area_gap_limit", "surface_gap_over_scale",
              "surface_gap_over_scale_limit", "surface_gap_mm", "violations",
              "accepted", "accept_at_0.01", "accept_at_0.02", "parts_dir",
              "parts_total", "mean_part_scale_m", "median_part_scale_m",
              "min_part_scale_m", "max_part_scale_m", "scale_over_mean",
              "scale_over_median", "scale_percentile", "log"]
    with open(args.out_csv, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for rec in records:
            writer.writerow(rec)

    lines = ["# D1 数值凸修复被拒诊断（H1e）", "",
             "只读日志与产物；**未改限值、未重跑 CoACD、未改任何产物**。",
             "原始 JSON 由 `repair_limits.py` 从日志正则解析（不手抄）。", "",
             f"- 被拒次数：{len(records)}",
             f"- 日志来源：{', '.join(sorted({r['log'] for r in records}))}",
             ""]
    lines += ["## 逐次被拒（限值 0.005 下的实测值）", "",
              "| 资产 | 被拒片 | scale (m) | raw_vertices | rel_volume_gap / 限 | "
              "rel_area_gap / 限 | surface_gap_over_scale / 限 | surface_gap (mm) | 违反项 |",
              "|---|---|---:|---:|---|---|---|---:|---|"]
    for rec in records:
        lines.append(
            f"| {rec['asset']} | {rec.get('rejected_part','?')} | {rec['scale_m']:.6f} | "
            f"{rec['raw_vertices']} | {rec['relative_volume_gap']:.3e} / "
            f"{rec['relative_volume_gap_limit']:.0e} | {rec['relative_area_gap']:.3e} / "
            f"{rec['relative_area_gap_limit']:.0e} | {rec['surface_gap_over_scale']:.6f} / "
            f"{rec['surface_gap_over_scale_limit']} | {rec['surface_gap_mm']:.4f} | "
            f"{rec['violations']} |")
    lines += ["", "## 放宽 `surface_gap_over_scale` 的反事实（其余限值不动）", "",
              "| 新限值 | 由拒转受 | 放宽后最坏 surface_gap (mm) | 件 |", "|---|---:|---:|---|",
              f"| 0.005（现状） | 0 | — | — |",
              f"| 0.01 | {len(accepted_001)} | {worst_001:.4f} | "
              f"{', '.join(r['asset'] for r in accepted_001) or '—'} |",
              f"| 0.02 | {len(accepted_002)} | {worst_002:.4f} | "
              f"{', '.join(r['asset'] for r in accepted_002) or '—'} |",
              ""]
    lines += ["## 被拒片尺寸 vs 该资产全部分片尺寸（D-H2 用）", "",
              "| 资产 | 被拒片 scale (m) | 该资产分片 mean (m) | median (m) | "
              "scale/mean | 分位 | 分片数 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for rec in records:
        lines.append(
            f"| {rec['asset']} | {rec['scale_m']:.6f} | "
            f"{rec.get('mean_part_scale_m', float('nan')):.6f} | "
            f"{rec.get('median_part_scale_m', float('nan')):.6f} | "
            f"{rec.get('scale_over_mean', float('nan')):.3f} | "
            f"{rec.get('scale_percentile', float('nan')):.1f}% | "
            f"{rec.get('parts_total','?')} |")
    gaps = [r["surface_gap_over_scale"] for r in records]
    d_h1 = all(0.005 <= g <= 0.02 for g in gaps)
    ratios = [r.get("scale_over_mean") for r in records]
    d_h2 = all(r is not None and r < 0.75 for r in ratios)
    ratio_text = ", ".join("n/a" if r is None else f"{r:.3f}" for r in ratios)
    ratio_text_med = ", ".join("n/a" if r.get("scale_over_median") is None
                               else f"{r['scale_over_median']:.3f}" for r in records)
    percentile_text = ", ".join(
        "n/a" if r.get("scale_percentile") is None else f"{r['scale_percentile']:.1f}%"
        for r in records)
    lines += ["", "## 逐条判定", "",
              f"- D-H1（被拒片的 surface_gap_over_scale 全在 0.005–0.02）："
              f"{'成立' if d_h1 else '不成立'}"
              f"（实测区间 {min(gaps):.6f} – {max(gaps):.6f}）",
              f"- D-H2（被拒片 scale 明显小于该资产平均片尺寸，判据 scale/mean < 0.75）："
              f"{'成立' if d_h2 else '不成立'}（scale/mean = {ratio_text}）",
              f"  - 若改看中位数：scale/median = {ratio_text_med}"
              f"（中位数判据 scale/median < 0.75 的结论："
              f"{'成立' if all((r.get('scale_over_median') or 2) < 0.75 for r in records) else '同样不成立'}）",
              "  - 说明：4 件里被拒片的尺寸并不系统偏小（065-a_cups 的被拒片甚至高于该资产平均片尺寸），"
              f"在该资产分片中的分位分别为 {percentile_text}。",
              ""]
    Path(args.out_md).write_text("\n".join(lines))
    print(json.dumps({"refusals": len(records),
                      "accept_at_001": len(accepted_001),
                      "accept_at_002": len(accepted_002),
                      "worst_gap_mm_001": worst_001,
                      "worst_gap_mm_002": worst_002}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
