#!/usr/bin/env python3
"""H1e B 节副产物：MJWarp 容量参数（nconmax/世界）探测。

起因：B3 用门禁 8 的 nconmax = nworld x 512 跑 8 物体同场时，MJWarp 的 convex
narrowphase 按 `naccdmax x nmeshdegmax` 申请一块 1.7–1.9 GB 的缓冲并失败
（`Failed to allocate ... on device 'cuda:0'`），而同一时刻 GPU0 明明空闲 23 GB。
这里把"哪个容量参数能跑通"变成记录下来的测量，而不是口头结论。
"""
from __future__ import annotations

import json
import time

import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp

WOOD = "/root/embodied-data/derived/ycb/h1a3-20260918T061744Z/complex/mjcf/070-a_colored_wood_blocks"
WOOD_WORLD = f"{WOOD}/ycb_070-a_colored_wood_blocks_world.xml"
WOOD_OBJ = f"{WOOD}/ycb_070-a_colored_wood_blocks.xml"
CUPS = "/root/embodied-data/derived/ycb/h1b2-20260916T160041Z/mjcf/065-b_cups"
CUPS_WORLD = f"{CUPS}/ycb_065-b_cups_world.xml"
CUPS_OBJ = f"{CUPS}/ycb_065-b_cups.xml"


def build(world_xml, obj_xml, copies, spacing=0.2):
    spec = mujoco.MjSpec.from_file(world_xml)
    spec.copy_during_attach = True
    keep = []
    for i in range(1, copies):
        frame = spec.worldbody.add_frame(
            name=f"c{i}_root", pos=[spacing * (i % 3), spacing * (i // 3), 0.0])
        child = mujoco.MjSpec.from_file(obj_xml)
        keep.append(child)
        spec.attach(child, prefix=f"c{i}_", frame=frame)
    return spec.compile(), keep


def probe(label, world_xml, obj_xml, copies, nconmax_per_world, nworld=64, steps=20):
    model, _keep = build(world_xml, obj_xml, copies)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    out = {"label": label, "copies": copies,
           "nconmax_per_world": nconmax_per_world, "nworld": nworld,
           "ngeom": int(model.ngeom)}
    t0 = time.perf_counter()
    try:
        m = mjw.put_model(model)
        d = mjw.put_data(model, data, nworld=nworld,
                         nconmax=nworld * nconmax_per_world,
                         njmax=nworld * nconmax_per_world)
        for _ in range(steps):
            mjw.step(m, d)
        wp.synchronize()
        out["status"] = "PASS"
        out["seconds"] = round(time.perf_counter() - t0, 3)
        try:
            out["naccdmax"] = int(np.asarray(d.naccdmax).ravel()[0])
        except Exception:
            out["naccdmax"] = None
    except Exception as exc:
        out["status"] = "ERROR"
        out["error"] = f"{type(exc).__name__}: {exc}"
        out["seconds"] = round(time.perf_counter() - t0, 3)
    print(json.dumps(out, ensure_ascii=False), flush=True)
    return out


def main():
    cases = (("cups_x1", CUPS_WORLD, CUPS_OBJ, 1),
             ("cups_x4", CUPS_WORLD, CUPS_OBJ, 4),
             ("wood_blocks_x8", WOOD_WORLD, WOOD_OBJ, 8))
    for label, world, obj, copies in cases:
        grid = (512,) if copies == 1 else (512, 384, 256, 128)
        for ncm in grid:
            probe(label, world, obj, copies, ncm)


if __name__ == "__main__":
    main()
