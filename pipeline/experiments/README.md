# experiments/ — 运行编排

跑一次实验所需的入口：启动器、评测器、preflight 探针。这里放的是**怎么跑**，
`env/` `policies/` `eval/` 放的是**跑什么**。

上一层：[`../meta/INDEX.md`](../meta/INDEX.md) ·
术语与目录划分：`CONTEXT.md`（docs 分支，*Where code lives*）

> 这个目录 2026-09-04 前叫 `pipeline/rlinf_run/`。改名是因为那个名字说的是
> 「本仓库为跑 RLinf 而存在」，而实际情况相反：RLinf 是一条已停用的线路
> （见 [`../legacy/README.md`](../legacy/README.md)），这里剩下的入口一个都不依赖它。

| 文件 | 作用 |
|---|---|
| [`eval_warp_warp_cpu.py`](eval_warp_warp_cpu.py) | `warp/warp/cpu` 评测器——MJWarp 出物理与画面，CPU MuJoCo 判成败。`--policy {turbovla,openvla_oft}`，`--gl-clamp-order` 写进输出 JSON |
| [`run_solver_fidelity.sh`](run_solver_fidelity.sh) | 用**一个全局 solver 策略**回放整套 benchmark 官方 demo；不接受任务特判 |
| [`summarize_solver_fidelity.py`](summarize_solver_fidelity.py) | fail-closed 汇总 Newton/CG 配对日志；缺任务、崩溃、同 solver 一律拒绝 |
| [`preflight/`](preflight/) | 诊断探针——见该目录的 README |
| [`gen_asset_swap.py`](gen_asset_swap.py) | 把生成资产换进 LIBERO 物体：摆放 → 视觉 msh → 贴图 → CoACD 碰撞体（每件单线程、件间并行）→ 质量钉回 → 加载自检；`swap / restore / status`。须 `OMP_NUM_THREADS=1`；`--backup` 必给。规则来源：Gen2Sim2Real w5g 回合 decision.md §48–§66 |





补充入口：[冻结资产验证](frozen_asset_validation/README.md)支持独立资产构建、官方成功判据、逐步采集和事务恢复。

## 路径解析

入口脚本在 GPU 机上跑，`pipeline/` 在那边位于 `$PIPELINE_ROOT`（默认
`/root/pipeline`）。**不要再写 `sys.path.insert(0, "/root/...")`**——用：

```python
import _modpath; _modpath.setup_remote()
```

它复用 `MODULE_DIRS`，所以下一次目录改名只需改 `_modpath.py` 一处；本机没有远端
根目录时自动回落到当前 checkout，因此这些脚本在笔记本上仍可 import 做语法检查。

⚠️ `legacy/` 下的脚本仍写着退役当时的绝对路径，那是**故意冻结**的，理由见
[`../legacy/README.md`](../legacy/README.md)。

## 评测口径

`CONTEXT.md` 的规则：**benchmark 的分数由它自己的原生引擎产出**。LIBERO 是
MuJoCo 原生的，所以它的成绩是 `cpu/cpu/cpu`；这里的 `warp/warp/*` 是管线自身的
基础设施诊断，不是 benchmark 分数。除非用户明确要，否则不要跑 `cpu/cpu/cpu` 或
`warp/warp/warp` 的扫描。
