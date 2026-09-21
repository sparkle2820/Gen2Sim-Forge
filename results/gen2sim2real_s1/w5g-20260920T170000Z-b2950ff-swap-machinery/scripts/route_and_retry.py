# -*- coding: utf-8 -*-
"""把被落定门禁拒收的 4 件按协议分流并重跑，闭环验证。

box 测试台上工厂碰撞体拒收 4 件：
  butter(1 块, 59.9 deg/s)、ketchup(2 块, 35.3)、cream_cheese(2 块, 23.4) 原地摇晃；
  moka_pot(20 块) 倒地并滑走 105.5 mm、倾角 65.5 度。
按横向协议，这属于 ladder_exhausted 分支（coacd 门禁过、但整体不合格）。

分流目标按 route_with_settle 的判断：失稳走 complex_rigid（米制细阈值），
因为 thin_wall 解决的是「块数不够」，而摇晃/倾倒更像支撑面问题。
这条是推理不是实测——本脚本就是来验证它的。

同时把 thin_wall 也跑一遍作对照，看哪个档位真的管用。
"""
import json, os, sys, tempfile, shutil
import numpy as np, trimesh, mujoco
import xml.etree.ElementTree as ET
sys.path.insert(0, "/root")
from libero_swap import object_dir, BACKUP
from msh_io import read_msh
import settle_gate as SG
from gate_candidates import visual_mesh, drop
from route_with_settle import PROFILES, THIN_WALL_RATIO

REJECTED = ["butter", "ketchup", "cream_cheese", "moka_pot"]


def thickness_ratio(mesh, n=2000):
    """局部壁厚中位数 / 包围盒对角线（横向 _thickness_ratio 的口径）。

    做法：表面撒点，沿内法线投射，取首个命中距离。
    """
    pts, fidx = trimesh.sample.sample_surface(mesh, n, seed=0)
    normals = np.asarray(mesh.face_normals, float)[fidx]
    inter = trimesh.ray.ray_triangle.RayMeshIntersector(mesh)
    origins = pts - normals * 1e-5
    locs, ray_idx, _ = inter.intersects_location(origins, -normals,
                                                 multiple_hits=False)
    if len(ray_idx) == 0:
        return None
    d = np.linalg.norm(locs - origins[ray_idx], axis=1)
    diag = float(np.linalg.norm(mesh.extents))
    return float(np.median(d) / diag) if diag > 0 else None


def run_profile(mesh, profile, rung_idx=0):
    import coacd
    spec = PROFILES[profile]
    th = spec["ladder"][rung_idx]
    cm = coacd.Mesh(np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int32))
    parts = coacd.run_coacd(cm, threshold=th, seed=0,
                            real_metric=spec["real_metric"], merge=True,
                            max_convex_hull=spec["max_convex_hull"],
                            mcts_max_depth=5, mcts_nodes=40, mcts_iterations=250,
                            pca=True, preprocess_resolution=50, resolution=2000)
    hulls = [trimesh.Trimesh(vertices=np.asarray(V), faces=np.asarray(F),
                             process=False) for V, F in parts]
    return th, hulls, drop(hulls)


def main():
    os.environ["OMP_NUM_THREADS"] = "8"
    out = {}
    print(f"{'对象':14s} {'壁厚比':>8s} {'协议判':>12s} | {'档位':>13s} {'阈值':>7s} "
          f"{'块':>4s} {'角速度':>8s} {'漂移':>7s} {'倾角':>6s} {'判':>6s}")
    print("-" * 108)
    for name in REJECTED:
        vis = visual_mesh(name)
        vis.merge_vertices(merge_tex=True, merge_norm=True)
        tr = thickness_ratio(vis)
        target = ("thin_wall" if (tr is not None and tr < THIN_WALL_RATIO)
                  else "complex_rigid")
        rows = {}
        first = True
        for prof in ("complex_rigid", "thin_wall"):
            for ri in range(len(PROFILES[prof]["ladder"])):
                th, hulls, r = run_profile(vis, prof, ri)
                ok = r.settled_loose
                rows[f"{prof}@{th:g}"] = {"hulls": len(hulls), **r.as_dict()}
                head = (f"{name:14s} {(tr if tr else float('nan')):8.4f} "
                        f"{target:>12s} |" if first else f"{'':14s} {'':8s} {'':12s} |")
                first = False
                print(f"{head} {prof:>13s} {th:7g} {len(hulls):4d} "
                      f"{r.angular_dps:8.1f} {r.drift_mm:7.1f} {r.tilt_deg:6.1f} "
                      f"{'过' if ok else '拒':>6s}", flush=True)
                if ok:
                    break        # 阶梯：一级过了就停
        out[name] = {"thickness_ratio": tr, "protocol_target": target, "rungs": rows}
        print()
    json.dump(out, open("/root/route_retry.json", "w"), indent=1, ensure_ascii=False)
    fixed = [k for k, v in out.items()
             if any(r["settled_loose"] for r in v["rungs"].values())]
    print(f"分流后可救回 {len(fixed)}/{len(REJECTED)}: {fixed or '无'}")


if __name__ == "__main__":
    main()
