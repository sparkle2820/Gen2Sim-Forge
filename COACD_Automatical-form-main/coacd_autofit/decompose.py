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


def run(
    mesh: trimesh.Trimesh,
    threshold: float,
    mcts_nodes: int = DEFAULT_MCTS_NODES,
    mcts_iterations: int = DEFAULT_MCTS_ITERATIONS,
    mcts_max_depth: int = DEFAULT_MCTS_MAX_DEPTH,
    pca: bool = True,
    seed: int = 0,
    quiet: bool = True,
):
    """跑一次 CoACD，返回 (parts, 耗时秒)。parts 是 [(verts, faces), ...]。

    seed 默认 0，跟 coacd.run_coacd 自身默认一致；显式传入是为了跟 sweep/generate
    的 --seed 打通，保证同一 mesh+threshold+seed 重跑结果确定。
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
    )
    return parts, time.time() - t0
