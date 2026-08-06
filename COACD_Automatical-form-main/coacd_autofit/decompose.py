"""CoACD 分解的薄封装，让制表和生成两个阶段共用同一套默认参数。

默认参数取自本仓库 ``docs/02-coacd-参数与验证.md`` 里唯一晋级的候选配置
(`t=.07157,h15,d5,n40,i250,pca`，CPU LIBERO 官方裁决 40/40)，而不是随便给一个
"预算越大越好"的数字：`docs/03-coacd-41资产成果与停止线.md` 的 41 资产 sweep 里
node 数加到 50 依然"没有单调改善结果"；CoACD 上游 README 记录的支持范围也只是
10--40。需要更大搜索预算时显式传参，多花的时间自己承担。
"""
from __future__ import annotations

import time

import coacd
import trimesh

# 见 docs/02 §当前最优候选：唯一有 LIBERO 官方裁决数据支撑的配置。
DEFAULT_MCTS_NODES = 40
DEFAULT_MCTS_ITERATIONS = 250
DEFAULT_MCTS_MAX_DEPTH = 5


# 抽稀默认打开、每片凸包 64 顶点：实测【不花精度】，只省碰撞开销。
# 2026-08-05 三臂实验（黑碗，MJCF scale 0.7 后的网格，seed 0，mcts 40/250/5，PCA on），
# 唯一变量是抽稀，两臂都不设 hull cap：
#
#   threshold   片数        Hausdorff(mm)          总顶点
#   0.03000     78 -> 78    3.432 -> 3.403 (-0.8%) 12293 -> 4443 (2.8x)
#   0.05000     42 -> 42    3.489 -> 3.488 (-0.0%)  9526 -> 2488 (3.8x)
#   0.07157     29 -> 29    4.577 -> 4.577 (+0.0%)  8530 -> 1812 (4.7x)
#   0.10000     20 -> 20    5.826 -> 5.828 (+0.0%)  7861 -> 1276 (6.2x)
#
# 片数一个不差，精度差在采样噪声内，碰撞体顶点少 2.8~6.2 倍。总顶点是窄相碰撞
# 检测开销的直接代理，而 generate 导出的是要真正进仿真的碰撞模型 —— 不抽稀等于
# 用 3~6 倍的碰撞开销换同样的贴合精度。
#
# ⚠️ 精度的真正杠杆是 hull cap，不是这两个参数。同一实验里只改 cap（78->15 片）：
#   0.03000  3.403 -> 12.330 mm (+262%)      0.05000  3.488 -> 7.752 mm (+122%)
#   0.07157  4.577 ->  6.276 mm ( +37%)      0.10000  5.828 -> 8.431 mm ( +45%)
# threshold 越严代价越大。本工具默认【不设 cap】是对的：制表要看的是能做到多好。
DEFAULT_DECIMATE = True
DEFAULT_MAX_CH_VERTEX = 64


def run(
    mesh: trimesh.Trimesh,
    threshold: float,
    mcts_nodes: int = DEFAULT_MCTS_NODES,
    mcts_iterations: int = DEFAULT_MCTS_ITERATIONS,
    mcts_max_depth: int = DEFAULT_MCTS_MAX_DEPTH,
    pca: bool = True,
    seed: int = 0,
    quiet: bool = True,
    decimate: bool = DEFAULT_DECIMATE,
    max_ch_vertex: int = DEFAULT_MAX_CH_VERTEX,
    max_convex_hull: int = -1,
):
    """跑一次 CoACD，返回 (parts, 耗时秒)。parts 是 [(verts, faces), ...]。

    seed 默认 0，跟 coacd.run_coacd 自身默认一致；显式传入是为了跟 sweep/generate
    的 --seed 打通，保证同一 mesh+threshold+seed 重跑结果确定。

    ``decimate``/``max_ch_vertex`` 见上方实测表：默认值不影响精度，只降碰撞开销。
    ``max_convex_hull`` 默认 -1（不限片数）；设了它就是拿精度换片数预算，
    代价见上方 cap 那组数字。
    """
    if quiet:
        coacd.set_log_level("error")
    cm = coacd.Mesh(mesh.vertices, mesh.faces)
    t0 = time.time()
    parts = coacd.run_coacd(
        cm,
        threshold=threshold,
        mcts_nodes=mcts_nodes,
        mcts_iterations=mcts_iterations,
        mcts_max_depth=mcts_max_depth,
        pca=pca,
        seed=seed,
        decimate=decimate,
        max_ch_vertex=max_ch_vertex,
        max_convex_hull=max_convex_hull,
    )
    return parts, time.time() - t0
