#!/usr/bin/env python3
"""H1e B 节：片数上限基准测试（MJWarp，GPU0）。

只测量，不下结论，不改门禁。每个配置记录：
  put_model / put_data 耗时、预热 20 步、计时 200 步 x 3（取中位数）、
  GPU0 显存（跑前基线 / put_data 后 / 步进期间峰值，后台 5 Hz 采样）、
  接触计数（MJWarp 字段，取不到记 N/A）、nconmax / njmax 实参、数值有限性。

多物体同场用 mujoco.MjSpec.attach 复制物体（不写回任何产物目录）。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import subprocess
import sys
import threading
import time

import numpy as np


def gpu_mem_used(index=0):
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits",
             "-i", str(index)],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip()
        return int(out.splitlines()[0])
    except Exception:
        return None


class GpuSampler(threading.Thread):
    def __init__(self, index=0, interval=0.2):
        super().__init__(daemon=True)
        self.index, self.interval = index, interval
        self.samples = []
        # 不能叫 _stop：threading.Thread 自己有一个内部方法 _stop()
        self._stop_event = threading.Event()

    def run(self):
        while not self._stop_event.is_set():
            value = gpu_mem_used(self.index)
            if value is not None:
                self.samples.append(value)
            self._stop_event.wait(self.interval)

    def stop(self):
        self._stop_event.set()
        self.join(timeout=5)

    @property
    def peak(self):
        return max(self.samples) if self.samples else None


def object_geom_names(model, mujoco):
    names = []
    for gid in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        if name == "_floor":
            continue
        names.append(name)
    return names


def collision_part_count(model, mujoco):
    """片数 = 物体 body 下的碰撞 geom 数（排除地面与带 `_vis` 后缀的视觉 geom）。"""
    return sum(1 for n in object_geom_names(model, mujoco) if not n.endswith("_vis"))


def object_span(model, data, mujoco):
    """物体世界 AABB（用于多物体间距），取非地面 geom。

    geom 的**世界位姿在 MjData 上**（`data.geom_xpos/geom_xmat`），
    MjModel 里没有 `geom_xpos` —— 第一版写错在这里。
    """
    lo = np.full(3, np.inf)
    hi = np.full(3, -np.inf)
    xpos = data.geom_xpos
    xmat = data.geom_xmat
    for gid in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        if name == "_floor":
            continue
        centre = np.asarray(model.geom_aabb[gid][:3], dtype=float)
        half = np.asarray(model.geom_aabb[gid][3:], dtype=float)
        rot = np.asarray(xmat[gid], dtype=float).reshape(3, 3)
        pos = np.asarray(xpos[gid], dtype=float)
        for s in np.ndindex(2, 2, 2):
            p = pos + rot @ (centre + half * (np.array(s) * 2 - 1))
            lo = np.minimum(lo, p)
            hi = np.maximum(hi, p)
    return lo, hi


def build_multi_spec(world_xml, obj_xml, copies, mujoco, span=None, log=None):
    """复制物体 copies 份：copy 0 留在原处，其余按网格错开，初始不重叠。

    `copy_during_attach=True` 是必须的：默认 attach 是"按引用"挂载，被挂的子 spec
    只要被回收，父 spec 编译时就报 `cannot compile child spec if attached by
    reference to a parent spec`（第一版踩过）。每份用独立的子 spec，避免共享状态。
    """
    spec = mujoco.MjSpec.from_file(world_xml)
    spec.copy_during_attach = True
    # span 是 numpy 数组，不能直接 `if span`（会报 truth value ambiguous）
    spacing = 1.5 * float(np.max(span)) if span is not None else 0.2
    cols = int(math.ceil(math.sqrt(copies)))
    children = []
    for i in range(1, copies):
        row, col = divmod(i, cols)
        frame = spec.worldbody.add_frame(
            name=f"copy{i}_root", pos=[col * spacing, row * spacing, 0.0])
        child = mujoco.MjSpec.from_file(obj_xml)
        children.append(child)
        spec.attach(child, prefix=f"c{i}_", frame=frame)
    if log is not None:
        log.write(spec.to_xml())
        log.flush()
    return spec


def contact_metric(mjw_data):
    """MJWarp 没有 ncon；用每世界碰撞计数（ncollision）的均值代表接触数。"""
    for field in ("ncollision", "nacon"):
        arr = getattr(mjw_data, field, None)
        if arr is None:
            continue
        try:
            values = np.asarray(arr.numpy(), dtype=float).ravel()
        except Exception:
            continue
        finite = values[np.isfinite(values)]
        if finite.size:
            return field, float(finite.mean())
    return "N/A", None


def run_config(record, args, log_fh):
    import mujoco
    import mujoco_warp as mjw
    import warp as wp

    copies = int(record.get("copies", 1))
    if copies == 1:
        model = mujoco.MjModel.from_xml_path(record["world_xml"])
        build_note = "world_xml 直接加载（与门禁 8 同路径）"
    else:
        single = mujoco.MjModel.from_xml_path(record["world_xml"])
        single_data = mujoco.MjData(single)
        mujoco.mj_forward(single, single_data)
        lo, hi = object_span(single, single_data, mujoco)
        span = (hi - lo)
        if log_fh is not None:
            log_fh.write(
                f"\n<!-- multi-object spec for {record['label']}: copies={copies} "
                f"span={np.round(span, 4).tolist()} -->\n")
        spec = build_multi_spec(record["world_xml"], record["obj_xml"], copies,
                                mujoco, span=span[:2], log=log_fh)
        model = spec.compile()
        build_note = (f"MjSpec.attach x{copies - 1}（copy0 原位，网格间距 "
                      f"{round(1.5 * float(np.max(span[:2])), 4)} m）")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    base_mem = gpu_mem_used(args.gpu)
    t0 = time.perf_counter()
    m = mjw.put_model(model)
    put_model_ms = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    d = mjw.put_data(model, data, nworld=args.nworld,
                     nconmax=args.nworld * args.nconmax_per_world,
                     njmax=args.nworld * args.nconmax_per_world)
    put_data_ms = (time.perf_counter() - t0) * 1000.0
    after_alloc = gpu_mem_used(args.gpu)

    sampler = GpuSampler(args.gpu, interval=args.sample_interval)
    sampler.start()
    for _ in range(args.warmup):
        mjw.step(m, d)
    wp.synchronize()
    times = []
    for _ in range(args.repeats):
        wp.synchronize()
        t0 = time.perf_counter()
        for _ in range(args.steps):
            mjw.step(m, d)
        wp.synchronize()
        times.append(time.perf_counter() - t0)
    sampler.stop()

    qpos = d.qpos.numpy()
    qvel = d.qvel.numpy()
    finite = bool(np.isfinite(qpos).all() and np.isfinite(qvel).all())
    field, contacts = contact_metric(d)
    try:
        naccdmax = int(np.asarray(d.naccdmax).ravel()[0])
    except Exception:
        naccdmax = None
    median = statistics.median(times)

    row = dict(record)
    row.update({
        "copies": copies,
        "nworld": args.nworld,
        "steps": args.steps,
        "repeats": args.repeats,
        "part_count": collision_part_count(model, mujoco),
        "total_collision_parts": copies * collision_part_count(model, mujoco),
        "ngeom": int(model.ngeom),
        "nconmax_per_world": args.nconmax_per_world,
        "njmax_per_world": args.nconmax_per_world,
        "naccdmax": naccdmax,
        "put_model_ms": round(put_model_ms, 3),
        "put_data_ms": round(put_data_ms, 3),
        "median_s": round(median, 6),
        "step_ms": round(median / args.steps * 1000.0, 4),
        "steps_per_s": round(args.nworld * args.steps / median, 2),
        "repeat_s": ";".join(f"{t:.6f}" for t in times),
        "gpu_mem_baseline_mib": base_mem,
        "gpu_mem_after_put_data_mib": after_alloc,
        "gpu_mem_peak_mib": sampler.peak,
        "gpu_mem_delta_mib": (None if (sampler.peak is None or base_mem is None)
                              else sampler.peak - base_mem),
        "gpu_mem_samples": len(sampler.samples),
        "contact_field": field,
        "contact_mean": None if contacts is None else round(contacts, 4),
        "finite": finite,
        "qpos_absmax": float(np.abs(qpos).max()),
        "qvel_absmax": float(np.abs(qvel).max()),
        "build_note": build_note,
    })
    del d, m
    return row


CSV_FIELDS = [
    "label", "asset_id", "tier", "tier_cap", "copies", "part_count",
    "total_collision_parts", "nworld", "steps", "repeats", "step_ms",
    "steps_per_s", "put_model_ms", "put_data_ms", "gpu_mem_baseline_mib",
    "gpu_mem_after_put_data_mib", "gpu_mem_peak_mib", "gpu_mem_delta_mib",
    "gpu_mem_samples", "nconmax_per_world", "contact_field", "contact_mean",
    "naccdmax", "finite", "status", "ngeom", "qpos_absmax", "qvel_absmax", "wall_s",
    "build_note", "world_xml", "source_dir", "error",
]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--spec-log", default=None)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--nworld", type=int, default=64)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--nconmax-per-world", type=int, default=512)
    ap.add_argument("--sample-interval", type=float, default=0.05)
    ap.add_argument("--only", default=None, help="只跑 label 含该子串的配置")
    args = ap.parse_args(argv)

    records = json.load(open(args.samples))
    if args.only:
        records = [r for r in records if args.only in r["label"]]
    rows = []
    spec_fh = open(args.spec_log, "w") if args.spec_log else None
    with open(args.log, "a") as log:
        for rec in records:
            log.write(f"[bench] start {rec['label']} world={rec['world_xml']}\n")
            log.flush()
            t0 = time.perf_counter()
            try:
                row = run_config(dict(rec), args, spec_fh)
            except Exception as exc:
                log.write(f"[bench] ERROR {rec['label']}: {type(exc).__name__}: {exc}\n")
                log.flush()
                rows.append({**rec, "status": "ERROR",
                             "error": f"{type(exc).__name__}: {exc}"})
                continue
            row["status"] = "PASS" if row["finite"] else "FAIL"
            row["wall_s"] = round(time.perf_counter() - t0, 3)
            rows.append(row)
            log.write(
                f"[bench] done {rec['label']} step_ms={row['step_ms']} "
                f"steps_per_s={row['steps_per_s']} peak={row['gpu_mem_peak_mib']} "
                f"contact={row['contact_field']}:{row['contact_mean']} "
                f"finite={row['finite']} wall={row['wall_s']}s\n")
            log.flush()
    if spec_fh:
        spec_fh.close()

    with open(args.out_csv, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    with open(args.out_json, "w") as fh:
        json.dump(rows, fh, ensure_ascii=False, indent=2)
    print(f"[bench] wrote {len(rows)} rows -> {args.out_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
