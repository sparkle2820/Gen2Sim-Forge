# -*- coding: utf-8 -*-
"""生成件到底有没有内腔——量，不看图。

今天已经两次被渲染角度骗了：先把 LIBERO basket 的开口碰撞体读成实心闭盒，
又把 25 度输入生成的开口篮读成闭盒。两次都是深腔在斜视角下被读成顶盖。
教训写进过计划，下一个脚本又没执行。所以这次只出数字。

判据：先按包围盒主轴对齐到原件（消掉朝向差），再沿中心竖线自上而下取样，
报「从顶面往下第一次进入实体」的深度占总高的比例——开口容器该有一段空腔，
闭合体则顶面即实体。另报体积比作交叉验证。
"""
import glob, os, sys
import numpy as np, trimesh
sys.path.insert(0, "/root")
from render_generated import orig_mesh
from libero_visual import align_axes

N = 400


def cavity_depth_frac(mesh):
    """中心竖线自顶向下，空腔占总高的比例；以及是否在内部再次遇到实体。"""
    lo, hi = mesh.bounds
    c = (lo + hi) / 2.0
    zs = np.linspace(hi[2], lo[2], N)          # 从顶到底
    pts = np.column_stack([np.full(N, c[0]), np.full(N, c[1]), zs])
    try:
        inside = mesh.contains(pts)
    except Exception:
        return None, None
    if not inside.any():
        return 1.0, False                      # 中心竖线全空（极薄或错位）
    first = int(np.argmax(inside))             # 第一次进入实体的下标
    return first / N, bool(inside.any())


def main():
    print(f"{'对象':18s} {'来源':>12s} {'面数':>9s} {'空腔占高':>9s} "
          f"{'体积 cm3':>10s} {'体积比':>7s}")
    for name in ("basket", "akita_black_bowl"):
        om = orig_mesh(name)
        ov = abs(om.volume) * 1e6
        d0, _ = cavity_depth_frac(om)
        print(f"{name:18s} {'LIBERO 原件':>12s} {len(om.faces):9d} "
              f"{(d0 or 0)*100:8.1f}% {ov:10.1f} {'1.00':>7s}")
        for tag, pat in (("25度输入", f"/root/m1_slice/{name}/{name}_seed*.glb"),
                         ("60度输入", f"/root/m1_top/{name}/{name}_seed*.glb")):
            for gp in sorted(glob.glob(pat)):
                g = trimesh.load(gp, force="mesh", process=False)
                if len(g.faces) > 120000:
                    g = g.simplify_quadric_decimation(face_count=120000)
                g, _, _ = align_axes(g, om.extents)
                g.apply_translation(-g.bounds.mean(axis=0))
                g.apply_scale(float(np.min(np.asarray(om.extents) /
                                           np.asarray(g.extents))))
                d, solid = cavity_depth_frac(g)
                gv = abs(g.volume) * 1e6
                seed = os.path.basename(gp).split("_seed")[1][:2]
                print(f"{'':18s} {tag+' s'+seed:>12s} {len(g.faces):9d} "
                      f"{(d or 0)*100:8.1f}% {gv:10.1f} {gv/max(ov,1e-9):7.2f}")
        print()


if __name__ == "__main__":
    main()
