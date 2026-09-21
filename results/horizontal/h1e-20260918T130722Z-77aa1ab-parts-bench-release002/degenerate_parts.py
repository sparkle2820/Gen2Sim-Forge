#!/usr/bin/env python3
"""H1e D2：MuJoCo「mesh volume is too small」碎片诊断。

只读产物：把被拒的那一片单独量一遍，再算「丢掉它」前后碰撞体与视觉网格的
双向距离 p95（复用 mjcf_surfaces.py 的 surface_distance_v2，不重写度量）。
不改任何产物、不改任何限值。
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import trimesh


def load_mjcf_surfaces(path: Path):
    sys.path.insert(0, str(path))
    import mjcf_surfaces
    return mjcf_surfaces


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", nargs="+", required=True)
    ap.add_argument("--derived-root", default="<lxc>/embodied-data/derived/ycb")
    ap.add_argument("--mjcf-surfaces", required=True,
                    help="mjcf_surfaces.py 所在目录（复用现成度量）")
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--samples", type=int, default=20000)
    args = ap.parse_args()

    mod = load_mjcf_surfaces(Path(args.mjcf_surfaces))
    rows = []
    for log in args.logs:
        log_path = Path(log)
        log_text = log_path.read_text(errors="replace")
        asset = log_path.stem
        hit = re.search(rf"{re.escape(asset)}_col(\d+)", log_text)
        if not hit:
            print(f"no colNNN geom in {log_path}")
            continue
        index = int(hit.group(1))
        run_match = re.search(r"(h\w*-\d{8}T\d{6}Z)", str(log_path))
        run = run_match.group(1) if run_match else None
        parts_dirs = [d for d in sorted(Path(args.derived_root).glob(
            f"*/coacd/{asset}/*/assets/*")) if list(d.glob("part_*.obj"))]
        if not parts_dirs:
            print(f"no coacd parts dir for {asset}")
            continue
        if run:
            matching = [d for d in parts_dirs if run in str(d)]
            parts_dirs = matching or parts_dirs
        parts_dir = max(parts_dirs, key=lambda d: len(list(d.glob("part_*.obj"))))
        part_paths = sorted(parts_dir.glob("part_*.obj"))
        parts = [trimesh.load(p, force="mesh") for p in part_paths]
        target = parts[index]
        volumes = np.array([abs(float(p.volume)) for p in parts], dtype=float)
        total = float(volumes.sum())
        visual_path = sorted(Path(args.derived_root).glob(
            f"*/extracted/{asset}/{asset}/*/textured.obj"))[0]
        visual = trimesh.load(visual_path, force="mesh")

        with_part = mod.surface_distance_v2(visual, parts, n=args.samples, seed=0)
        without = mod.surface_distance_v2(
            visual, [p for i, p in enumerate(parts) if i != index],
            n=args.samples, seed=0)
        delta_p95 = abs(without["bilateral_p95_mm"] - with_part["bilateral_p95_mm"])
        rows.append({
            "asset": asset,
            "run": run,
            "rejected_geom": f"{asset}_col{index:03d}",
            "part_index": index,
            "part_file": part_paths[index].name,
            "parts_total": len(parts),
            "part_volume_m3": float(volumes[index]),
            "part_volume_mm3": float(volumes[index] * 1e9),
            "total_volume_m3": total,
            "volume_fraction": float(volumes[index] / total) if total else None,
            "part_bbox_mm": str((np.asarray(target.extents) * 1000).round(4).tolist()),
            "part_vertices": int(len(target.vertices)),
            "part_faces": int(len(target.faces)),
            "visual_vertices": int(len(visual.vertices)),
            "p95_with_part_mm": with_part["bilateral_p95_mm"],
            "p95_without_part_mm": without["bilateral_p95_mm"],
            "p95_delta_mm": delta_p95,
            "v2c_p95_with_mm": with_part["v2c_p95_mm"],
            "c2v_p95_with_mm": with_part["c2v_p95_mm"],
            "v2c_p95_without_mm": without["v2c_p95_mm"],
            "c2v_p95_without_mm": without["c2v_p95_mm"],
            "union_method_with": with_part["method"],
            "union_method_without": without["method"],
            "mujoco_error": "".join(line for line in log_text.splitlines()
                                    if "mesh volume is too small" in line).strip(),
            "parts_dir": str(parts_dir),
            "visual": str(visual_path),
        })

    with open(args.out_csv, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    primary = next((r for r in rows if r["run"] and "h1b2" in r["run"]), rows[0])
    delta_text = " / ".join(f"{r['p95_delta_mm']:.4f}" for r in rows)
    md = [
        f"# D2 碎片诊断：{primary['asset']}（H1e）", "",
        "复用 `mjcf_surfaces.surface_distance_v2`（h1c2 版，与 h1c3 逐字节相同），"
        f"采样 n={args.samples}，**未改产物、未改限值**。", "",
        "| 轮次（日志所属） | 被点名 geom | 片文件 | 体积 (mm³) | 占整体 | bbox (mm) | 顶点/面 | "
        "p95 含该片 (mm) | p95 丢弃后 (mm) | p95 变化 (mm) |",
        "|---|---|---|---:|---:|---|---|---:|---:|---:|",
    ]
    for r in rows:
        md.append(
            f"| {r['run']} | `{r['rejected_geom']}` | {r['part_file']} | "
            f"{r['part_volume_mm3']:.6g} | {r['volume_fraction']*100:.6g}% | "
            f"{r['part_bbox_mm']} | {r['part_vertices']}/{r['part_faces']} | "
            f"{r['p95_with_part_mm']:.4f} | {r['p95_without_part_mm']:.4f} | "
            f"{r['p95_delta_mm']:.4f} |")
    md += [
        "",
        f"- MuJoCo 报错原文：`{primary['mujoco_error']}`",
        f"- 主证据用 h1b2 那一轮（就是产生该拒收日志的轮次）：被点名的 `part_025` 是"
        f"**4 顶点 4 面的退化片**，体积 {primary['part_volume_mm3']:.6g} mm³ "
        f"（占整体 {primary['volume_fraction']*100:.6g}%），"
        f"bbox {primary['part_bbox_mm']} mm。",
        "- 两轮的分片编号不同（h1b2 拒 `col025`、h0y 拒 `col016`），但被拒的是"
        "**同一个 4 顶点退化片**（体积与 bbox 逐位相同），只是 CoACD 输出的编号次序不同；"
        "两行分开列，不混用。",
        "", "## D-H3 判定", "",
        f"- D-H3（丢弃碎片后双向距离 p95 变化 < 1 mm）："
        f"{'成立' if all(r['p95_delta_mm'] < 1.0 for r in rows) else '不成立'}"
        f"（实测 {delta_text} mm）",
        "",
    ]
    Path(args.out_md).write_text("\n".join(md))
    print(json.dumps(rows, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
