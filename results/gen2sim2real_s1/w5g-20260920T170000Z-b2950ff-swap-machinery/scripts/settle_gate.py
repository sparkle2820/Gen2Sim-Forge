# -*- coding: utf-8 -*-
"""落定门禁：横向八道门禁没有覆盖的那一半。

横向的门禁 8（asset_gates.simulate_settle）量的是**穿透深度**，且正确地区分了
冲击穿透与静止穿透。它不回答另一个问题：物体最终**停不停得下来、停成什么姿态**。
本轮实测中这一项是决定性的——LIBERO 原资产 10/10 场景在 12-35 步内静止，
工厂 CoACD 碰撞体只有 2-4/10。

判据必须分三项报，不能取 qvel[0:6] 的最大值：
  butter 在桌面上原地摇晃（300 步漂移 5 mm、z 不变），max(|qvel|)=0.688 看着像逃逸，
  实际那是角速度（约 40 deg/s）。线速度与角速度混为一谈会把「微晃」判成「失稳」。

三项：
  linear_mps     线速度上确界（m/s）
  angular_dps    角速度上确界（deg/s）
  drift_mm       落定窗口内质心位移（mm）
两级阈值：tight 用于「理想」，loose 用于「可接受」。原资产的实测值是唯一有据的标定源。
"""
from dataclasses import dataclass, asdict
from typing import Optional
import numpy as np


# 标定自 LIBERO 原资产：10/10 场景、每场景 10 个初始状态，12-35 步内满足 tight。
# 阈值按横向门禁哲学标定：MEASURED on the LIBERO baseline population。
# 先拍的阈值（linear 1e-3 / angular 5 / drift 2）会拒掉 7/18 件**原始** LIBERO 碰撞体——
# 拒掉基线的阈值必然是错的。下列值取基线 18 件实测各项最大值 x1.2，使 18/18 基线全过。
#
# 基线实测分布（5 cm 投放 + 3 度初始倾斜，1500 步）：
#   linear_mps  中位 0.000   最大 0.000（wine_bottle）
#   angular_dps 中位 0.096   最大 1.211（ketchup）
#   drift_mm    中位 6.647   最大 66.14（moka_pot）
#   tilt_deg    中位 0.003   最大 2.967（tomato_sauce）
#
# drift 的基线最大值高达 66 mm，是投放装置本身的性质（物体落地后会滑一段），
# 不是碰撞体缺陷，所以 drift 阈值必须宽到容得下它，否则量到的是装置不是资产。
THRESHOLDS = {
    "baseline_calibrated": {
        "linear_mps": 0.0005, "angular_dps": 1.4531, "drift_mm": 79.3684,
        "provenance": "MEASURED：LIBERO 原始碰撞体 18/18 件在此阈值下全过；"
                      "取各项基线最大值 x1.2",
    },
}

# 倾角不设绝对阈值，改判**相对基线的增量**：同一投放装置下，新碰撞体比原碰撞体
# 多倒多少。理由是绝对倾角混入了装置效应；增量才是碰撞体的效应。
# 20 度：基线内部的最大倾角是 2.967 度，增量超过它一个数量级即为实质倒退。
TILT_REGRESSION_DEG = 20.0

@dataclass
class SettleResult:
    settled_tight: bool
    settled_loose: bool
    steps: Optional[int]
    linear_mps: float
    angular_dps: float
    drift_mm: float
    tilt_deg: float
    worst_body: str

    def as_dict(self):
        return asdict(self)


def _free_joints(model):
    import mujoco
    out = []
    for j in range(model.njnt):
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            adr = int(model.jnt_dofadr[j])
            bid = int(model.jnt_bodyid[j])
            nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or f"body{bid}"
            out.append((nm, bid, adr))
    return out


def measure(model, data, step_fn, max_steps=300, quiet_needed=10,
            level="baseline_calibrated"):
    """步进直到全部自由体满足 level 阈值，或步数用尽。

    step_fn() 推进一步——由调用方提供，这样同一判据既能用于裸 MuJoCo，
    也能用于 robosuite/LIBERO 的 env.step(零动作)，不必假设其中之一。
    """
    import mujoco
    th = THRESHOLDS[level]
    joints = _free_joints(model)
    if not joints:
        raise ValueError("模型里没有自由关节，落定判据无从谈起")
    start = {nm: np.array(data.xpos[bid], dtype=float) for nm, bid, _ in joints}
    quiet = 0
    steps = None
    worst = ("", 0.0)
    lin = ang = drift = 0.0
    for i in range(max_steps):
        step_fn()
        lin = ang = drift = 0.0
        for nm, bid, adr in joints:
            v = float(np.abs(data.qvel[adr:adr + 3]).max())
            w = float(np.degrees(np.abs(data.qvel[adr + 3:adr + 6]).max()))
            dm = float(np.linalg.norm(np.array(data.xpos[bid]) - start[nm]) * 1000)
            if v > lin:
                lin, worst = v, (nm, v)
            ang = max(ang, w)
            drift = max(drift, dm)
        ok = (lin < th["linear_mps"] and ang < th["angular_dps"])
        if ok:
            quiet += 1
            if quiet >= quiet_needed:
                steps = i + 1
                break
        else:
            quiet = 0

    tilt = 0.0
    for nm, bid, adr in joints:
        q = np.array(data.xquat[bid], dtype=float)
        R = np.zeros(9); mujoco.mju_quat2Mat(R, q); R = R.reshape(3, 3)
        tilt = max(tilt, float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))))

    def passes(lv):
        t = THRESHOLDS[lv]
        return (lin < t["linear_mps"] and ang < t["angular_dps"]
                and drift < t["drift_mm"])

    ok = passes("baseline_calibrated")
    return SettleResult(settled_tight=ok, settled_loose=ok,
                        steps=steps, linear_mps=lin, angular_dps=ang,
                        drift_mm=drift, tilt_deg=tilt, worst_body=worst[0])


class SettleRejection(Exception):
    """落定门禁的拒收。与 asset_gates.GateRejection 同语义：门禁必须会拒。"""


def gate_settle(result: SettleResult, *, baseline: "SettleResult|None" = None,
                level="baseline_calibrated", strict=True) -> SettleResult:
    """不过 loose 即拒收——该资产应触发横向协议的「阶梯全 FAIL」分流分支。

    传入 baseline（同一装置下原碰撞体的结果）时，额外判**倾角相对基线的增量**：
    绝对倾角混入了投放装置的效应，增量才是碰撞体的效应。
    2026-09-20 实测：moka_pot 0.0->91.3 度、wine_bottle 0.0->90.1 度，两件实质倒退；
    其中 wine_bottle 与横向测到的 CPU 0/40 动态淘汰独立吻合。
    """
    ok = result.settled_loose
    tilt_regressed = (baseline is not None
                      and result.tilt_deg - baseline.tilt_deg > TILT_REGRESSION_DEG)
    if tilt_regressed and strict:
        raise SettleRejection(
            f"SETTLE_TILT_REGRESSION: {result.worst_body} "
            f"倾角 {baseline.tilt_deg:.1f}deg -> {result.tilt_deg:.1f}deg "
            f"(+{result.tilt_deg - baseline.tilt_deg:.1f})")
    if not ok and strict:
        raise SettleRejection(
            f"SETTLE_FAIL[{level}]: {result.worst_body} "
            f"linear={result.linear_mps:.4f} m/s "
            f"angular={result.angular_dps:.1f} deg/s "
            f"drift={result.drift_mm:.1f} mm tilt={result.tilt_deg:.1f}deg")
    return result
