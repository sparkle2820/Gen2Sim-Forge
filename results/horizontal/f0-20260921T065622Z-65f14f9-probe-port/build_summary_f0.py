#!/usr/bin/env python3
"""F0：把各节数字汇成 summary.json（复核页与报告共用同一份数字）。"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path


def parse_gpu(path):
    text = Path(path).read_text()
    out = {}
    m = re.search(r"^([^,]+),\s*(\d+\.\d+\.\d+),\s*(\d+) MiB,", text, re.M)
    if m:
        out["name"], out["driver"], out["memory_total_mib"] = m.group(1), m.group(2), int(m.group(3))
    t = re.search(r"GPU Current Temp\s+:\s+(\d+) C", text)
    p = re.search(r"Current Power Limit\s+:\s+([\d.]+) W", text)
    out["temp_c"] = int(t.group(1)) if t else None
    out["power_limit_w"] = float(p.group(1)) if p else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--lxc-smoke", required=True,
                    help="H1e 回件的 bench_parts.csv（LXC GPU0 基准）")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    run = Path(args.run_dir)

    smoke = list(csv.DictReader((run / "B3-smoke-warm.csv").open()))
    lxc_rows = list(csv.DictReader(open(args.lxc_smoke)))
    # 同一资产在 H1e 表里有多行（单片/多物体），只取单片行（copies=1）
    lxc_by_asset = {}
    for r in lxc_rows:
        if r.get("copies", "1") != "1":
            continue
        lxc_by_asset[r["asset_id"]] = {"step_ms": float(r["step_ms"]),
                                       "peak_mib": int(r["gpu_mem_peak_mib"])}
    # 冒烟样本与 H1e 基准样本同名资产：smoke_* 按 asset_id 对上
    lxc = {r["label"]: lxc_by_asset[r["asset_id"]] for r in smoke}

    cmp_rows = list(csv.DictReader((run / "cpu_vs_batch.csv").open()))
    per_asset = {}
    for r in cmp_rows:
        a = per_asset.setdefault(r["asset"], {"n": 0, "agree": 0, "both_pass": [],
                                              "mismatch": []})
        a["n"] += 1
        if r["agree"] == "True":
            a["agree"] += 1
        if r["cpu_outcome"] == r["batch_outcome"] == "PASS":
            a["both_pass"].append(float(r["lift_delta_mm"]))
        if r["agree"] != "True":
            a["mismatch"].append({
                "pose_id": r["pose_id"], "cpu": r["cpu_outcome"], "batch": r["batch_outcome"],
                "cpu_reason": r["cpu_reason"], "batch_reason": r["batch_reason"],
                "cpu_contacts_at_close": r["cpu_contacts_at_close"],
                "batch_contacts_at_close": r["batch_contacts_at_close"],
                "cpu_lift_mm": float(r["cpu_lift_mm"]), "batch_lift_mm": float(r["batch_lift_mm"]),
            })
    d_verdicts = {}
    agree_total = sum(v["agree"] for v in per_asset.values())
    d_verdicts["D-H1（每件 ≥15/18 判定一致）"] = {
        "ok": all(v["agree"] >= 15 for v in per_asset.values()),
        "detail": "; ".join(f"{k} {v['agree']}/{v['n']}" for k, v in sorted(per_asset.items())),
    }
    both_pass_max = max((max(v["both_pass"]) for v in per_asset.values() if v["both_pass"]),
                        default=None)
    fail_only_max = max([abs(float(r["lift_delta_mm"])) for r in cmp_rows
                         if r["cpu_outcome"] == r["batch_outcome"] == "FAIL"], default=None)
    d_verdicts["D-H2（判定一致且都 PASS 的位姿 <5 mm）"] = {
        "ok": both_pass_max is not None and both_pass_max < 5.0,
        "detail": (f"两边都 PASS 的位姿上最大差 {both_pass_max:.3f} mm；"
                   f"两边都 FAIL 的位姿上最大差 {fail_only_max:.3f} mm（掉落/滑移后抬升不是有意义的量）"
                   if both_pass_max is not None else "没有两边都 PASS 的位姿"),
    }
    d_verdicts["D-H3（不一致集中在边界情形）"] = {
        "ok": len(cmp_rows) - agree_total <= 3,
        "detail": "; ".join(f"{r['asset']} {r['pose_id']} {r['cpu_reason'] or 'PASS'}"
                            f"↔{r['batch_reason'] or 'PASS'}"
                            for r in cmp_rows if r["agree"] != "True"),
    }

    det_a = {r["pose_id"]: r for r in csv.DictReader((run / "det_a.csv").open())}
    det_b = {r["pose_id"]: r for r in csv.DictReader((run / "det_b.csv").open())}
    diffs = [abs(float(det_a[k]["lift_height_m"]) - float(det_b[k]["lift_height_m"])) * 1000
             for k in det_a]
    flips = [k for k in det_a if det_a[k]["outcome"] != det_b[k]["outcome"]]

    timing = list(csv.DictReader((run / "timing_nw64.csv").open()))[0]
    timing_cli = json.loads((run / "timing_nw64_cli.json").read_text())
    d1_rows = list(csv.DictReader((run / "pose_difficulty.csv").open()))
    by_asset = {r["asset"]: r for r in d1_rows if r["kind"] == "asset"}
    az_band = [float(r["azimuth"]) for r in d1_rows
               if r["kind"] == "azimuth" and 0.20 <= float(r["rate"]) <= 0.80]
    cells_band = [[float(r["azimuth"]), float(r["height_fraction"])] for r in d1_rows
                  if r["kind"] == "cell" and 0.20 <= float(r["rate"]) <= 0.80]

    summary = {
        "gpu": parse_gpu(run / "B1-gpu.txt"),
        "versions": "mujoco 3.13.0 / mujoco_warp 3.13.0 / warp-lang 1.17.0（+ numpy 2.5.3、"
                    "trimesh 5.1.0、pytest 9.1.1、matplotlib）",
        "versions_match_lxc": "是（与 LXC openvla-oft-mj313 的 mujoco/mujoco-warp/warp 逐位一致）",
        "lxc_smoke": lxc,
        "b_verdicts": {
            "B-H1（每步耗时与 LXC 相差 <30%）": {
                "ok": all(abs(float(r["step_ms"]) / lxc[r["label"]]["step_ms"] - 1) < 0.30
                          for r in smoke),
                "detail": "; ".join(
                    f"{r['label']} {float(r['step_ms']):.4f} ms vs LXC "
                    f"{lxc[r['label']]['step_ms']:.4f} ms = "
                    f"{100*(float(r['step_ms'])/lxc[r['label']]['step_ms']-1):+.1f}%"
                    for r in smoke),
            },
            "B-H2（显存峰值与 LXC 同量级 ±20%）": {
                "ok": all(abs(int(r["gpu_mem_peak_mib"]) / lxc[r["label"]]["peak_mib"] - 1) < 0.20
                          for r in smoke),
                "detail": "; ".join(
                    f"{r['label']} {r['gpu_mem_peak_mib']} MiB vs LXC "
                    f"{lxc[r['label']]['peak_mib']} MiB = "
                    f"{100*(int(r['gpu_mem_peak_mib'])/lxc[r['label']]['peak_mib']-1):+.1f}%"
                    for r in smoke),
            },
        },
        "c_verdicts": {
            "C-H1（两次运行逐位相同）": {
                "ok": False,
                "detail": (f"18 个位姿全部不逐位相同：0/18；判定翻转 {len(flips)} 个（{flips}）；"
                           f"抬升差 min {min(diffs):.6f} / mean {sum(diffs)/len(diffs):.6f} / "
                           f"max {max(diffs):.6f} mm"),
            },
            "C-H1b（warp 确定性模式能否救回）": {
                "ok": False,
                "detail": ("warp.config.deterministic=RUN_TO_RUN 直接崩：ccd_kernel 报 "
                           "Deterministic scatter buffer overflow（需调 deterministic_max_records），"
                           "本卡未改 warp 参数"),
            },
            "C-H2（nworld=64 一批 1900 步 <15 s）": {
                "ok": float(timing_cli["wall_s"]) < 15.0,
                "detail": f"实测 {timing_cli['wall_s']} s（含建模 {timing['build_s']} s，"
                          f"nworld={timing['nworld']}，overflow={timing['overflow']}）",
            },
        },
        "d_verdicts": d_verdicts,
        "d1": {"trials": sum(int(r["n"]) for r in by_asset.values()),
               "by_asset_rate": {k: float(v["rate"]) for k, v in by_asset.items()},
               "by_asset_n": {k: int(v["n"]) for k, v in by_asset.items()},
               "azimuth_in_band": az_band, "cells_in_band": cells_band},
        "per_asset_agree": {k: f"{v['agree']}/{v['n']}" for k, v in sorted(per_asset.items())},
    }
    Path(args.out).write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
