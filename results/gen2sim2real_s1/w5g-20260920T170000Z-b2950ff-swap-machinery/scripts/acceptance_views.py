# -*- coding: utf-8 -*-
"""验收图的共用取景规则——把文字约束变成代码，否则每写一个新脚本就再犯一次。

本轮两次栽在同一个坑：深腔在斜上方视角下被读成顶盖。
第一次是 LIBERO basket 的开口碰撞体，第二次是 25 度输入生成的开口篮。
两次之间我已经把「容器类必须出俯视」写进了计划——文字没有被下一个脚本继承。

用法：任何要出验收图的脚本，视角一律从 views_for() 取，不要自己写 elevation。
"""

# 会形成深腔、斜视角下必然误判的类目。按对象名匹配，宁可多列不可漏。
CONTAINER_LIKE = {
    "basket", "akita_black_bowl", "white_bowl", "red_bowl", "plate",
    "porcelain_mug", "red_coffee_mug", "white_yellow_mug",
    "chefmate_8_frypan", "moka_pot", "glazed_rim_porcelain_ramekin",
    "desk_caddy", "microwave", "wooden_cabinet",
}


def is_container_like(name: str) -> bool:
    n = (name or "").lower()
    return any(k in n for k in CONTAINER_LIKE)


def views_for(name: str):
    """返回 [(标签, 方位角, 仰角), ...]。容器类强制带俯视。

    仰角取负值＝相机在物体上方往下看（MuJoCo MjvCamera 约定）。
    -84 而非 -90：正俯视会让侧壁完全消失，深度线索全丢。
    """
    views = [("3/4", 135.0, -22.0)]
    if is_container_like(name):
        views.append(("top-down", 135.0, -84.0))
    return views


def assert_has_topdown(name: str, view_labels) -> None:
    """给验收脚本用的自检：容器类若没出俯视，直接报错而不是生成一张会骗人的图。"""
    if is_container_like(name) and not any("top" in str(v) for v in view_labels):
        raise AssertionError(
            f"{name} 属容器类，验收图必须包含俯视列——"
            f"深腔在斜视角下会被读成顶盖（本轮已两次因此误判）。当前视角: {view_labels}")


if __name__ == "__main__":
    cases = ["basket", "akita_black_bowl", "milk", "butter", "plate", "black_book"]
    for c in cases:
        vs = views_for(c)
        print(f"  {c:20s} 容器类={is_container_like(c)!s:5s} "
              f"视角={[v[0] for v in vs]}")
    # 自检本身要能拦住错误用法
    try:
        assert_has_topdown("basket", ["3/4"])
        print("\n!! 自检未拦住错误用法")
        raise SystemExit(1)
    except AssertionError as e:
        print(f"\n自检正常拦截: {str(e)[:60]}...")
    assert_has_topdown("milk", ["3/4"])          # 非容器类，不强制
    print("非容器类不强制俯视: OK")
