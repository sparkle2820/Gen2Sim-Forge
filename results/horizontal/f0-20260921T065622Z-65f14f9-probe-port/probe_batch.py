#!/usr/bin/env python3
"""F0：抓取探针的批量 MJWarp 版（中继机 3090）。

**复用而非复制**：场景构造调用 `grasp_harness.build_scene(...)`，判定调用
`physics_acceptance.grasp_outcome(...)`，阶段与步数直接取 `grasp_harness` 的
`DT / SETTLE / CLOSE / LIFT / HOLD / LIFT_M`。本文件不重新实现任何一条判定谓词。

分组方式（写进回传）
-------------------
模型能表达的位姿自由度：手的长宽/朝向（`hand_x/hand_y/yaw`）、手指初始张开量与行程
（`open_x/travel`，由 `width_along` 随方位角与抓取高度变化）——这些只在 MJCF 里，
所以**方位角必须按组编译模型**。
高度分数**可以注入初始状态**：`lift` 关节的初始 `qpos` 给手的高度，手指两个滑轨的
初始 `qpos` 给张开量，`ctrl` 在每个世界单独设置（位置伺服的目标 = 初始位置）。
于是默认分组是 `(asset, version, azimuth)`，一个模型带 `len(heights)` 个世界。
`--pose-mode group` 则退回"每个位姿一个模型、nworld=1"，用来验证注入没有改变物理。

一个世界 = 一个试次；批内世界共享同一个编译模型。
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

# 纵向模块按字节原样 vendored 在本目录的 vendored/ 下（血缘见 vendored/PROVENANCE.md）：
# 横向仓库的 pipeline/env/ 里没有 grasp_harness.py，而 physics_acceptance.py 是
# 同事那份的子集（缺 cavity_floor_z / NOT_APPLICABLE），所以两件都必须用 vendored 副本。
sys.path.insert(0, str(Path(__file__).resolve().parent / "vendored"))

import numpy as np

import grasp_harness as GH
from physics_acceptance import grasp_outcome

PHASES = {"settle": GH.SETTLE, "close": GH.CLOSE, "lift": GH.LIFT, "hold": GH.HOLD}


def install_ccd_guard(repo: str) -> dict:
    """MJWarp 3.13 + Warp 1.17 的 CCD kernel 名缓存缺陷需要用仓库里的守卫。"""
    path = Path(repo) / "pipeline" / "env" / "mjwarp_ccd_kernel_cache_guard.py"
    spec = importlib.util.spec_from_file_location("mjwarp_ccd_kernel_cache_guard", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.install()


def set_warp_deterministic(enable: bool) -> dict:
    """Warp 的确定性模式：开不开都要记下来（C1 的复现性直接取决于它）。"""
    import warp as wp

    # warp 1.17 收的是枚举，不是 bool
    wp.config.deterministic = (wp.DeterministicMode.RUN_TO_RUN if enable
                               else wp.DeterministicMode.NOT_GUARANTEED)
    return {"warp_deterministic": bool(enable)}


def load_asset(derived_root: str, run: str, asset: str, tier: str | None = None) -> dict:
    """资产 = 视觉网格 + 碰撞片 + 包记录的惯性（见 vert_io 的说明）。"""
    import vert_io

    paths = vert_io.asset_paths(derived_root, run, asset, tier)
    if not paths["visual"] or not paths["hulls"] or not paths["mjcf"]:
        raise RuntimeError(f"asset incomplete: {asset} {paths}")
    inertial = vert_io.inertial_from_mjcf(paths["mjcf"])
    if inertial.get("verdict") != "PASS":
        raise RuntimeError(f"inertial unavailable for {asset}: {inertial}")
    mesh = vert_io.load_visual(paths["visual"])
    return {
        "asset": asset,
        "run": run,
        "tier": tier or "",
        "version": f"{run}" + (f"/{tier}" if tier else ""),
        "visual": paths["visual"],
        "hulls": paths["hulls"],
        "mjcf": paths["mjcf"],
        "inertial": inertial,
        "mesh": mesh,
        "n_hulls": len(paths["hulls"]),
    }


def scene_for(asset: dict, azimuth_deg: float, height_fraction: float, condim: int = 3):
    """(xml, 几何量字典)。所有几何量都来自 harness，不在本文件里重算。"""
    return GH.build_scene(asset["visual"], asset["hulls"], asset["mesh"],
                          asset["inertial"], azimuth_deg, height_fraction, "coacd", condim)


def group_poses(poses, pose_mode: str):
    """把位姿列表切成批：inject → 按方位角；group → 按 (方位角, 高度)。"""
    groups = {}
    for pose_id, az, hf in poses:
        key = (az,) if pose_mode == "inject" else (az, hf)
        groups.setdefault(key, []).append((pose_id, az, hf))
    return [groups[k] for k in sorted(groups)]


def run_group(asset: dict, group, pose_mode: str, seed: int, nworld_pad: int,
              condim: int, nconmax_per_world: int, njmax_per_world: int,
              guard_stats: dict) -> list:
    """一个编译模型 = 一批世界；世界 = 组内位姿（inject 模式下高度是注入的）。"""
    import mujoco
    import mujoco_warp as mjw
    import warp as wp

    # 规范档必须是这一组里 open_x 最小的位姿：手指滑轨的范围是 ±travel（travel 恒为
    # 0.02+0.004 m），若按 open_x 较大的位姿编译模型，较窄位姿的关闭指令
    # （d_open - travel，d_open<0）会超出范围被夹住 —— 实测表现为"关闭时 0 接触"。
    scene_cache = {p[0]: scene_for(asset, p[1], p[2], condim) for p in group}
    canonical_pose = min(group, key=lambda p: scene_cache[p[0]][1]["open_x"])
    az_canonical, hf_canonical = canonical_pose[1], canonical_pose[2]
    xml, g0 = scene_cache[canonical_pose[0]]
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    bbox_diag = g0["bbox_diag"]

    jid = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j): j
           for j in range(model.njnt)}
    aid = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a): a
           for a in range(model.nu)}
    gid = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i): i
           for i in range(model.ngeom)}
    bid = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b): b
           for b in range(model.nbody)}
    fingers = {gid["finger_l"], gid["finger_r"]}
    hull_ids = {i for n, i in gid.items() if n and n.startswith("hull")}
    obj, hand = bid["object"], bid["hand"]
    lift_q = int(model.jnt_qposadr[jid["lift"]])
    fl_q, fr_q = int(model.jnt_qposadr[jid["fl"]]), int(model.jnt_qposadr[jid["fr"]])
    lift_a, fl_a, fr_a = aid["lift"], aid["fl"], aid["fr"]

    # ---- 每个世界：目标位姿的几何量（全部由 build_scene 给出）
    worlds = []
    for pose_id, az, hf in group:
        _, g = scene_cache[pose_id]
        dz = g["grasp_z"] - g0["grasp_z"]
        d_open = g["open_x"] - g0["open_x"]
        worlds.append({
            "pose_id": pose_id, "azimuth": az, "height_fraction": hf,
            "grasp_z": g["grasp_z"], "width": g["width"],
            "open_x": g["open_x"], "close_x": g["close_x"],
            "delta": g["open_x"] - g["close_x"],
            "dz": dz, "d_open": d_open,
        })
    # 计时/吞吐测试要凑到 nworld=64 时，循环复制世界（同一模型内的独立世界）
    if nworld_pad and nworld_pad > len(worlds):
        base = list(worlds)
        i = 0
        while len(worlds) < nworld_pad:
            worlds.append(dict(base[i % len(base)]))
            i += 1
    nworld = len(worlds)

    t0 = time.perf_counter()
    m = mjw.put_model(model)
    try:
        # 溢出只在控制台刷屏，真正要读的是 d.overflow
        m.opt.warn_overflow = 0
    except Exception:
        pass
    # nconmax / njmax 是**每世界**的容量（接触数组长度 = nworld x nconmax）,
    # 不能乘以 nworld —— H1e 的基准脚本正是乘了，容量被放大 64 倍。
    d = mjw.put_data(model, data, nworld=nworld,
                     nconmax=nconmax_per_world, njmax=njmax_per_world)
    build_s = time.perf_counter() - t0

    qpos = np.tile(np.asarray(model.qpos0, dtype=np.float32), (nworld, 1))
    ctrl = np.zeros((nworld, model.nu), dtype=np.float32)
    for i, w in enumerate(worlds):
        qpos[i, lift_q] += w["dz"]
        qpos[i, fl_q] += w["d_open"]
        qpos[i, fr_q] += -w["d_open"]
        ctrl[i, lift_a] = w["dz"]
        ctrl[i, fl_a] = w["d_open"]
        ctrl[i, fr_a] = -w["d_open"]
    d.qpos.assign(qpos)
    d.ctrl.assign(ctrl)
    mjw.forward(m, d)
    wp.synchronize()

    def finger_hull_contacts():
        """返回 (每世界触到的指头集合, 每世界最小 gap)。与 harness 的 touching() 同口径。

        MJWarp 的 contact 数组是 nworld x nconmax 个槽位，但**有效条目是前
        `d.ncollision` 条（全局总数），且不按世界连续存放** —— 必须按 `contact.worldid`
        归属。按行主序 reshape 会把世界错配（实测 hf=0.5 的世界被读成 0 接触）。
        """
        n_valid = int(np.asarray(d.ncollision.numpy()).ravel()[0])
        geom = d.contact.geom.numpy()
        dist = d.contact.dist.numpy()
        world = d.contact.worldid.numpy()
        hits = [set() for _ in range(nworld)]
        worst = [0.0] * nworld
        for idx in range(n_valid):
            a, b = int(geom[idx][0]), int(geom[idx][1])
            if (a in fingers and b in hull_ids) or (b in fingers and a in hull_ids):
                w = int(world[idx])
                hits[w].add(a if a in fingers else b)
                worst[w] = min(worst[w], float(dist[idx]))
        return hits, worst

    xpos = lambda: d.xpos.numpy()

    # ---- SETTLE
    for _ in range(GH.SETTLE):
        mjw.step(m, d)
    settled_z = xpos()[:, obj, 2].copy()

    # ---- CLOSE（每个世界自己的行程）
    for t in range(GH.CLOSE):
        f = (t + 1) / GH.CLOSE
        for i, w in enumerate(worlds):
            ctrl[i, fl_a] = w["d_open"] - w["delta"] * f
            ctrl[i, fr_a] = -w["d_open"] + w["delta"] * f
        d.ctrl.assign(ctrl)
        mjw.step(m, d)
    grip_hits, _ = finger_hull_contacts()
    close_pos = xpos()
    close_obj = close_pos[:, obj, :].copy()
    close_hand = close_pos[:, hand, :].copy()

    # ---- LIFT
    for t in range(GH.LIFT):
        for i, w in enumerate(worlds):
            ctrl[i, lift_a] = w["dz"] + GH.LIFT_M * (t + 1) / GH.LIFT
        d.ctrl.assign(ctrl)
        mjw.step(m, d)

    # ---- HOLD（累积接触与最小 gap）
    end_hits = [set() for _ in range(nworld)]
    worst_pen = [0.0] * nworld
    for _ in range(GH.HOLD):
        mjw.step(m, d)
        hits, worst = finger_hull_contacts()
        for w in range(nworld):
            end_hits[w] |= hits[w]
            worst_pen[w] = min(worst_pen[w], worst[w])
    final_pos = xpos()
    finite = bool(np.isfinite(d.qpos.numpy()).all() and np.isfinite(d.qvel.numpy()).all())
    overflow = int(np.asarray(d.overflow.numpy()).max())
    max_ncon = int(np.asarray(d.ncollision.numpy()).max())

    rows = []
    for i, w in enumerate(worlds):
        final_obj = final_pos[i, obj, :]
        final_hand = final_pos[i, hand, :]
        if not finite:
            out = {"verdict": "ERROR", "reason": "non-finite state", "measured": {}}
        else:
            out = grasp_outcome(
                float(final_obj[2] - settled_z[i]),
                max(float(final_hand[2] - close_hand[i][2]), 1e-9),
                len(grip_hits[i]),
                float(np.linalg.norm((final_obj - final_hand)
                                     - (close_obj[i] - close_hand[i]))),
                worst_pen[i], penetration_tol_m=0.02 * bbox_diag)
        measured = out.get("measured", {})
        rows.append({
            "world": i, "pose_id": w["pose_id"], "azimuth": w["azimuth"],
            "height_fraction": w["height_fraction"], "seed": seed,
            "asset": asset["asset"], "version": asset["version"],
            "n_hulls": asset["n_hulls"], "condim": condim,
            "outcome": out["verdict"],
            "lift_height_m": measured.get("object_rise_m"),
            "hand_lift_m": measured.get("hand_lift_m"),
            "slip_m": measured.get("slip_m"),
            "penetration_m": measured.get("penetration_m"),
            "contacts_at_close": len(grip_hits[i]),
            "contacts_at_end": len(end_hits[i]),
            "dropped_after_grip": bool(grip_hits[i] and not end_hits[i]),
            "final_obj_x": float(final_obj[0]), "final_obj_y": float(final_obj[1]),
            "final_obj_z": float(final_obj[2]),
            "final_hand_z": float(final_hand[2]),
            "settled_obj_z": float(settled_z[i]),
            "width_m": w["width"], "open_x_m": w["open_x"], "close_x_m": w["close_x"],
            "grasp_z_m": w["grasp_z"], "dz_injected_m": w["dz"],
            "d_open_injected_m": w["d_open"],
            "steps": sum(PHASES.values()), "nworld": nworld,
            "overflow": overflow, "max_ncollision": max_ncon,
            "nconmax_per_world": nconmax_per_world,
            "njmax_per_world": njmax_per_world,
            "group": f"az={az_canonical:g}", "pose_mode": pose_mode,
            "build_s": round(build_s, 4),
            "reason": out.get("reason", ""),
        })
    return rows


def run(asset_versions: list, poses: list, seed: int = 0, pose_mode: str = "inject",
        condim: int = 3, nconmax_per_world: int = 64, njmax_per_world: int = 512,
        nworld_pad: int = 0,
        guard_stats: dict | None = None) -> list:
    """配对设计接口：同一组 poses 与 seed 复用到多个版本，输出按 (pose_id, version) 对齐。"""
    rows = []
    for asset in asset_versions:
        for group in group_poses(poses, pose_mode):
            rows.extend(run_group(asset, group, pose_mode, seed, nworld_pad,
                                  condim, nconmax_per_world, njmax_per_world,
                                  guard_stats or {}))
    rows.sort(key=lambda r: (r["asset"], r["version"], r["pose_id"], r["world"]))
    return rows


def default_poses(azimuths=None, heights=None):
    azimuths = azimuths or GH.AZIMUTHS_DEG
    heights = heights or GH.HEIGHT_FRACTIONS
    return [(f"az{az:g}_h{hf:g}", float(az), float(hf))
            for az in azimuths for hf in heights]


def write_csv(rows, path):
    if not rows:
        Path(path).write_text("")
        return
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="<relay>/cwmj-horizontal")
    ap.add_argument("--derived-root", default="<relay>/embodied-data/derived/ycb")
    ap.add_argument("--assets", nargs="+", required=True,
                    help="形如 h1b2-20260916T160041Z:065-b_cups[:tier]")
    ap.add_argument("--pose-mode", choices=["inject", "group"], default="inject")
    ap.add_argument("--azimuths", type=float, nargs="+", default=None)
    ap.add_argument("--heights", type=float, nargs="+", default=None)
    ap.add_argument("--condim", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nconmax-per-world", type=int, default=128)
    ap.add_argument("--njmax-per-world", type=int, default=512)
    ap.add_argument("--nworld-pad", type=int, default=0)
    ap.add_argument("--warp-deterministic", action="store_true",
                    help="打开 warp.config.deterministic（C1 复现性用）")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    print("ccd guard:", install_ccd_guard(args.repo), flush=True)
    if args.warp_deterministic:
        print("warp:", set_warp_deterministic(True), flush=True)
    assets = []
    for spec in args.assets:
        parts = spec.split(":")
        run_name, asset = parts[0], parts[1]
        tier = parts[2] if len(parts) > 2 else None
        assets.append(load_asset(args.derived_root, run_name, asset, tier))
    poses = default_poses(args.azimuths, args.heights)
    t0 = time.perf_counter()
    rows = run(assets, poses, seed=args.seed, pose_mode=args.pose_mode,
               condim=args.condim, nconmax_per_world=args.nconmax_per_world,
               njmax_per_world=args.njmax_per_world,
               nworld_pad=args.nworld_pad)
    wall = time.perf_counter() - t0
    write_csv(rows, args.out)
    print(json.dumps({"rows": len(rows), "wall_s": round(wall, 2),
                      "pose_mode": args.pose_mode,
                      "nworld_max": max(r["nworld"] for r in rows),
                      "overflow_max": max(r["overflow"] for r in rows),
                      "pass": sum(1 for r in rows if r["outcome"] == "PASS"),
                      "fail": sum(1 for r in rows if r["outcome"] == "FAIL")},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
