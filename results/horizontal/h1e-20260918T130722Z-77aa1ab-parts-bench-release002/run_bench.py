#!/usr/bin/env python3
"""H1e B 节驱动：每个配置单独进程跑，逐配置核对 GPU0 进程归属。

- 每配置一个子进程（warp mempool 每进程清零，显存基线可复现）；
- 每配置结束后采一次 `nvidia-smi` 存进 logs/gpu_snapshots.txt；
- 一旦 GPU0 上出现基线以外的 pid，立即停止后续配置并写
  logs/gpu_abort.txt，退出码 3（对应卡内停止条件）。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time

BASELINE_PIDS = {440268}          # 同事常驻 w3_gs_service.py
PY = "/root/miniconda3/envs/openvla-oft-mj313/bin/python"

# 与 bench_parts.CSV_FIELDS 保持一致；驱动自己不能 import bench_parts，
# 因为系统 python3 没有 numpy（第一版在这里崩过一次）。
CSV_FIELDS = [
    "label", "asset_id", "tier", "tier_cap", "copies", "part_count",
    "total_collision_parts", "nworld", "steps", "repeats", "step_ms",
    "steps_per_s", "put_model_ms", "put_data_ms", "gpu_mem_baseline_mib",
    "gpu_mem_after_put_data_mib", "gpu_mem_peak_mib", "gpu_mem_delta_mib",
    "gpu_mem_samples", "nconmax_per_world", "contact_field", "contact_mean",
    "naccdmax", "finite", "status", "ngeom", "qpos_absmax", "qvel_absmax", "wall_s",
    "build_note", "world_xml", "source_dir", "error",
]


def compute_apps():
    """返回 [(gpu_index, pid, mem_mib)]。"""
    out = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True).stdout
    uuid_out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
        capture_output=True, text=True, check=True).stdout
    uuid_to_index = {}
    for line in uuid_out.strip().splitlines():
        idx, uuid = [p.strip() for p in line.split(",")]
        uuid_to_index[uuid] = int(idx)
    apps = []
    for line in out.strip().splitlines():
        if not line.strip():
            continue
        uuid, pid, mem = [p.strip() for p in line.split(",")]
        apps.append((uuid_to_index.get(uuid, -1), int(pid), int(mem)))
    return apps


def gpu_snapshot(path):
    with open(path, "a") as fh:
        fh.write(f"# {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
        fh.write(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", nargs="+", required=True)
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--nconmax-per-world", type=int, default=512)
    args = ap.parse_args()

    res = args.results_dir
    log_dir = os.path.join(res, "logs")
    per_dir = os.path.join(log_dir, "per_config")
    one_dir = os.path.join(per_dir, "one")
    spec_dir = os.path.join(log_dir, "specs")
    for path in (per_dir, one_dir, spec_dir):
        os.makedirs(path, exist_ok=True)

    records = []
    for path in args.samples:
        records.extend(json.load(open(path)))

    driver_log = os.path.join(log_dir, "driver.log")
    gpu_log = os.path.join(log_dir, "gpu_snapshots.txt")
    with open(driver_log, "a") as dl:
        dl.write(f"[driver] start {len(records)} configs; baseline pids={sorted(BASELINE_PIDS)}\n")

    rows = []
    for i, rec in enumerate(records, 1):
        label = rec["label"]
        one_json = os.path.join(one_dir, f"{label}.json")
        json.dump([rec], open(one_json, "w"))
        json_out = os.path.join(per_dir, f"{label}.json")
        csv_out = os.path.join(per_dir, f"{label}.csv")
        cmd = [
            PY, os.path.join(res, "bench_parts.py"),
            "--samples", one_json, "--only", label,
            "--out-csv", csv_out, "--out-json", json_out,
            "--log", os.path.join(log_dir, "bench.log"),
            "--spec-log", os.path.join(spec_dir, f"{label}.xml"),
            "--gpu", str(args.gpu),
            "--nconmax-per-world", str(args.nconmax_per_world),
        ]
        t0 = time.time()
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              env={**os.environ, "CUDA_VISIBLE_DEVICES": str(args.gpu)})
        wall = time.time() - t0
        with open(driver_log, "a") as dl:
            dl.write(f"[driver] {i}/{len(records)} {label} rc={proc.returncode} "
                     f"wall={wall:.1f}s\n")
            if proc.returncode != 0:
                dl.write((proc.stderr or "")[-2000:] + "\n")
        gpu_snapshot(gpu_log)

        if os.path.exists(json_out):
            rows.extend(json.load(open(json_out)))
        else:
            rows.append({**rec, "status": "ERROR",
                         "error": f"no json produced (rc={proc.returncode})"})

        stray = [(idx, pid, mem) for idx, pid, mem in compute_apps()
                 if idx == args.gpu and pid not in BASELINE_PIDS]
        if stray:
            with open(os.path.join(log_dir, "gpu_abort.txt"), "a") as ab:
                ab.write(f"[abort] after {label}: stray GPU{args.gpu} procs {stray}\n")
            with open(driver_log, "a") as dl:
                dl.write(f"[driver] ABORT: stray procs on GPU{args.gpu}: {stray}\n")
            print(f"[driver] ABORT stray procs {stray}")
            return 3

    with open(args.out_csv, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    print(f"[driver] {len(rows)} rows -> {args.out_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
