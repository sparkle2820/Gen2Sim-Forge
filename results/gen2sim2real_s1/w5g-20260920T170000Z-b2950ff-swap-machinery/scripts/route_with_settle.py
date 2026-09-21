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

    # 落定失败一律走 thin_wall，**不看 thickness_ratio**。
    # 实测（route_retry.json）：被落定门禁拒的 4 件里，complex_rigid 三级只救回 1 件，
    # thin_wall@0.01(cap 150) 救回 4/4；且这 4 件 thickness_ratio 都在 0.196-0.297，
    # 远高于横向 0.02 的分界，按该分界会被送去错误的目标。
    # 机制：摇晃就是块数不够——1 块凸包的近似底面不平，150 块才够稳。
    settle_only = (not hit_cap) and all(r.coacd_passed and not r.ok for r in rungs)
    if settle_only:
        target, reason = "thin_wall", "ladder_exhausted_settle"
    elif hit_cap:
        target = ("thin_wall" if (thickness_ratio is not None
                                  and thickness_ratio < THIN_WALL_RATIO)
                  else "complex_rigid")
        reason = "part_cap_hit"
    else:
        target = ("thin_wall" if (thickness_ratio is not None
                                  and thickness_ratio < THIN_WALL_RATIO)
                  else "complex_rigid")
        reason = "ladder_exhausted"
    out.update({"triggered": True, "reason": reason, "routed_to": target})
    return out


if __name__ == "__main__":
    # 用本轮实测的三种情形自检，每一条都对应一个真实对象。
    cases = [
        ("basket 撞满 42 上限、门禁都过",
         "standard", [Rung(0.05, 42, True, True)], 0.015,
         dict(triggered=True, reason="part_cap_hit", routed_to="thin_wall")),
        # 实测：thickness_ratio 0.198 远高于 0.02 分界，但 thin_wall@0.01 才救得回来
        ("butter 1 块凸包、coacd 过但落定挂",
         "standard", [Rung(0.05, 1, True, False), Rung(0.03, 1, True, False),
                      Rung(0.02, 2, True, False)], 0.198,
         dict(triggered=True, reason="ladder_exhausted_settle",
              routed_to="thin_wall")),
        # moka_pot 取代 wine_bottle：后者的 90 度倾角已证实是 plane 测试台伪影
        ("moka_pot 20 块、倒地并滑走 105 mm",
         "standard", [Rung(0.05, 20, True, False)], 0.297,
         dict(triggered=True, reason="ladder_exhausted_settle",
              routed_to="thin_wall")),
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
