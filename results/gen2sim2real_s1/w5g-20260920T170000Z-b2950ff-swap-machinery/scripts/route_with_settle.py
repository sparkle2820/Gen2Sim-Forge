# -*- coding: utf-8 -*-
"""把落定门禁接进横向的按结果分流协议。

横向 ingest_ycb.route_after_ladder 的触发器有两个：
  hit_cap      —— 撞满 standard 的 42 凸包上限
  exhausted    —— 阶梯每一级都 FAIL
第二个触发器需要一道会判 FAIL 的门禁。横向的七道 CPU 门禁里没有"能不能停下来"这一项，
所以「凸包数很少却失稳」的对象（butter 1 块、wine_bottle 2 块、moka_pot 20 块）
永远不会被分流——本轮实测里它们正是失败的主力。

本模块补上这一环：把 settle_gate 的判定接成阶梯的一级判据。
分流目标沿用横向规则：thickness_ratio < 0.02 → thin_wall，否则 complex_rigid。

注意：本模块只**决定**，不执行生成。执行仍走横向的 coacd_asset_pipeline，
保持「候选由生产管线产出、由门禁裁决」的分工不变。
"""
from dataclasses import dataclass
from typing import Optional, List, Dict, Any

# 与横向 ingest_ycb.COACD_PROFILES 对齐（归一化阈值）
PROFILES = {
    "standard":      {"ladder": (0.05, 0.03, 0.02), "max_convex_hull": 42,
                      "real_metric": False},
    "thin_wall":     {"ladder": (0.05, 0.01),       "max_convex_hull": 150,
                      "real_metric": False},
    "complex_rigid": {"ladder": (0.02, 0.01, 0.005), "max_convex_hull": 80,
                      "real_metric": True},
}
THIN_WALL_RATIO = 0.02      # 横向 route_after_ladder 的分界


@dataclass
class Rung:
    """阶梯上的一级：一次 CoACD 产出及其全部门禁判定。"""
    threshold: float
    part_count: int
    coacd_passed: bool           # 横向的 coacd 门禁
    settle_passed: bool          # 本线新增的落定门禁
    tilt_regressed: bool = False # 相对基线的倾角倒退

    @property
    def ok(self) -> bool:
        return self.coacd_passed and self.settle_passed and not self.tilt_regressed

    @property
    def status(self) -> str:
        if self.ok:
            return "PASS"
        if self.tilt_regressed:
            return "FAIL_TILT_REGRESSION"
        if not self.settle_passed:
            return "FAIL_SETTLE"
        return "FAIL_COACD"


def route(profile: str, rungs: List[Rung], thickness_ratio: Optional[float],
          auto_route: bool = True) -> Dict[str, Any]:
    """该对象是否应换一个档位重跑，换到哪个。

    与横向 route_after_ladder 同语义，只是 `exhausted` 现在也会被落定门禁触发。
    纯函数：不做 I/O，不跑 CoACD。
    """
    out = {"triggered": False, "reason": None, "routed_to": None,
           "thickness_ratio": thickness_ratio, "profile": profile,
           "chosen": None, "rung_status": [r.status for r in rungs]}
    if not rungs:
        out["reason"] = "no_rung"
        return out
    passing = [r for r in rungs if r.ok]
    if passing:
        out["chosen"] = passing[0].threshold
    if not auto_route or profile != "standard":
        return out

    cap = PROFILES["standard"]["max_convex_hull"]
    last = rungs[-1]
    hit_cap = bool(passing) and passing[0].part_count == cap
    exhausted = not passing
    if not (hit_cap or exhausted):
        return out

    # 失稳而非撞上限时，thin_wall（更细）未必对症——它解决的是"块数不够"。
    # 倾角倒退与落定失败更像支撑面问题，complex_rigid 的米制细阈值更可能有效。
    if hit_cap:
        target = ("thin_wall" if (thickness_ratio is not None
                                  and thickness_ratio < THIN_WALL_RATIO)
                  else "complex_rigid")
        reason = "part_cap_hit"
    else:
        settle_only = all(r.coacd_passed and not r.ok for r in rungs)
        target = "complex_rigid" if settle_only else (
            "thin_wall" if (thickness_ratio is not None
                            and thickness_ratio < THIN_WALL_RATIO)
            else "complex_rigid")
        reason = "ladder_exhausted_settle" if settle_only else "ladder_exhausted"
    out.update({"triggered": True, "reason": reason, "routed_to": target})
    return out


if __name__ == "__main__":
    # 用本轮实测的三种情形自检，每一条都对应一个真实对象。
    cases = [
        ("basket 撞满 42 上限、门禁都过",
         "standard", [Rung(0.05, 42, True, True)], 0.015,
         dict(triggered=True, reason="part_cap_hit", routed_to="thin_wall")),
        ("butter 1 块凸包、coacd 过但落定挂",
         "standard", [Rung(0.05, 1, True, False), Rung(0.03, 1, True, False),
                      Rung(0.02, 2, True, False)], 0.35,
         dict(triggered=True, reason="ladder_exhausted_settle",
              routed_to="complex_rigid")),
        ("wine_bottle 2 块、倾角相对基线倒退 90 度",
         "standard", [Rung(0.05, 2, True, True, tilt_regressed=True)], 0.30,
         dict(triggered=True, reason="ladder_exhausted_settle",
              routed_to="complex_rigid")),
        ("plate 21 块、全过，不分流",
         "standard", [Rung(0.05, 21, True, True)], 0.05,
         dict(triggered=False, reason=None, routed_to=None)),
    ]
    bad = 0
    for label, prof, rungs, tr, want in cases:
        got = route(prof, rungs, tr)
        ok = all(got[k] == v for k, v in want.items())
        bad += 0 if ok else 1
        print(f"  {'OK ' if ok else '!! '}{label}")
        if not ok:
            print(f"      期望 {want}")
            print(f"      实得 {[(k, got[k]) for k in want]}")
    print(f"\n自检 {len(cases)} 例，失败 {bad}")
    raise SystemExit(1 if bad else 0)
