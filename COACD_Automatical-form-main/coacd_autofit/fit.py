"""量化碰撞凸包跟视觉网格的真实贴合精度。

核心是双向误差(缺一个方向都会漏一类问题)：
  1. 缝隙(gap)：视觉网格表面 -> 最近碰撞体表面，查"碰撞体有没有盖到"。
  2. 鼓出(bulge)：碰撞体表面 -> 视觉网格最近表面，查"碰撞体有没有跑到视觉网格
     外面"。只测方向1的话鼓出来的部分测不出来——视觉网格表面本来就离那坨鼓出去
     的碰撞体很近，方向1误差看起来反而很小。

精度阈值就一个数：Hausdorff 距离 = max(缝隙方向最大值, 鼓出方向最大值)，即两个
形状"最坏情况下差多远"。5/95 分位是辅助细节，判断最坏偏差是个例还是普遍现象。

度量引擎复用 ``pipeline/assets/coacd_surface_metrics.py`` 里已经在 41 资产正式
产线验证过、带回归测试的纯几何函数(``exterior_mesh`` / ``deterministic_points`` /
``directed_distances``)，而不是自己另起一套：
  - ``exterior_mesh`` 会先把多个凸包重叠/共享的内部面剔除掉，避免两片凸包互相
    嵌入时把"被另一片盖住的内部面"也算进候选表面，导致误差被稀释。
  - 采样点是固定 seed 的确定性采样，同一 mesh + threshold 重跑结果一致，不会像
    ``trimesh.sample.sample_surface`` 不传 seed 那样每次跑出不同的 Hausdorff 值。

这份文件因此**依赖同一个 embodied-sim-pipeline checkout 里的 pipeline/**，
不再是可以脱离本仓库独立分发的纯自包含包(见顶层 README 的取舍说明)。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import trimesh

CollisionPart = tuple  # (vertices ndarray, faces ndarray)，即 coacd.run_coacd 的返回元素

#: 度量模块所在目录。用 `pipeline/_modpath.py` 解析而不是自己拼路径——2026-09-04
#: 把扁平的 `pipeline/scripts/` 拆成了 `env/ assets/ ...`，这里原本硬编码
#: `parents[2]/"pipeline"/"scripts"`，拆完就指向一个不存在的目录。这个子项目单独
#: 安装、有自己的 pyproject，很容易在主仓库改布局时被漏掉。
_PIPELINE = Path(__file__).resolve().parents[2] / "pipeline"


def _surface_metrics():
    """惰性导入 `coacd_surface_metrics.py` 里跟文件 I/O 无关的纯几何函数。"""
    if not _PIPELINE.is_dir():
        raise RuntimeError(
            f"找不到 {_PIPELINE}；coacd_autofit 的精度度量复用了 "
            "pipeline/assets/coacd_surface_metrics.py 里已验证的实现，需要在 "
            "embodied-sim-pipeline 仓库内（COACD_Automatical-form-main 与 pipeline 同级）运行"
        )
    if str(_PIPELINE) not in sys.path:
        sys.path.insert(0, str(_PIPELINE))
    import _modpath

    _modpath.setup()
    import coacd_surface_metrics as module

    return module


def fit_error_mm(
    collision_parts,
    visual_mesh: trimesh.Trimesh,
    n_samples: int = 20000,
    seed: int = 0,
) -> dict:
    """返回缝隙/鼓出的 max/mean/p5/p95(mm)、片数、Hausdorff(mm)。

    seed 固定后结果确定性可复现(默认 0)，跟正式产线的口径一致。
    """
    metrics = _surface_metrics()

    hulls = [
        trimesh.Trimesh(vertices=v, faces=f, process=True).convex_hull
        for v, f in collision_parts
    ]

    diagonal = float(np.linalg.norm(np.asarray(visual_mesh.extents, dtype=np.float64)))
    tolerance = max(diagonal * 1e-8, 1e-12)
    candidate, exterior = metrics.exterior_mesh(hulls, tolerance)

    vertex_samples = max(50, min(2000, n_samples // 10))
    source_points = metrics.deterministic_points(visual_mesh, n_samples, vertex_samples, seed)
    candidate_points = metrics.deterministic_points(
        candidate, n_samples, vertex_samples, seed + 1
    )

    # 缝隙：视觉网格表面 -> 候选碰撞体(排除内部重叠面之后)最近表面
    gap_dist = metrics.directed_distances(candidate, source_points)
    # 鼓出：候选碰撞体表面 -> 视觉网格最近表面
    bulge_dist = metrics.directed_distances(visual_mesh, candidate_points)

    gap_max_mm = float(gap_dist.max() * 1000)
    bulge_max_mm = float(bulge_dist.max() * 1000)

    return {
        "n_parts": len(collision_parts),
        "gap_max_mm": gap_max_mm,
        "gap_mean_mm": float(gap_dist.mean() * 1000),
        "gap_p5_mm": float(np.percentile(gap_dist, 5) * 1000),
        "gap_p95_mm": float(np.percentile(gap_dist, 95) * 1000),
        "bulge_max_mm": bulge_max_mm,
        "bulge_mean_mm": float(bulge_dist.mean() * 1000),
        "bulge_p5_mm": float(np.percentile(bulge_dist, 5) * 1000),
        "bulge_p95_mm": float(np.percentile(bulge_dist, 95) * 1000),
        "hausdorff_mm": max(gap_max_mm, bulge_max_mm),
        "fit_seed": seed,
        "exterior": exterior,
    }
