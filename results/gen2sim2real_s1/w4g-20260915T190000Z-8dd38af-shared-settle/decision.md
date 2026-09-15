# W4g：两臂共用一份 settle 后的状态，配对从「可分辨」升到「逐位相同」

日期：2026-09-15。代码基线：main `8dd38af`。
环境：`openvla-oft-mj313`（MuJoCo 3.13.0 / MJWarp 3.13.0 / Warp 1.17.0）。
代码：`pipeline/env/settle_cache.py`（新增，7 个测试）。
脚本：本目录下 `w4g_pairing.py`、`w4g_margin.py`、`run_w4g.sh`。

## 结论（TL;DR）

W4 的退出条件之一是「settle 共用后 N=32 最近邻裕度 >2×」。**两个层次的结论，
都要说清楚。**

```
settle vs settle   n=32   对角线 max 4.481e-04   非对角 min 5.020e-02   裕度   112x   同 sha  0/32
cached vs cached   n=32   对角线 max 0.000e+00   非对角 min 5.021e-02   裕度   无穷   同 sha 32/32
write  vs cached   n=32   对角线 max 0.000e+00   非对角 min 5.021e-02   裕度   无穷   同 sha 32/32
```

1. **裕度 >2× 在 3.13 上不共用也已经满足：112×。**
   W3 记的 1.34×（N=20）是 **MuJoCo 3.9** 栈的数；3.13 的 settle 分歧只有
   4.5e-4，比 3.9 的 5e-2 小两个数量级（W7 已测到这一点）。
   所以「裕度随 N 变窄、某个 N 之后配对断言会失效」这条担忧，**在当前栈上不成立**。
2. **共用缓存给的不是更大的裕度，而是不同性质的结论。**
   112× 说的是「能认出是同一个 bank 条目」；32/32 逐位相同说的是「两臂看到的
   起点是同一个字节串」。前者要带容差讲，后者不用。

两条都用 5 个**独立进程**测（W3 已证 `settle()` 在进程内可复现、进程间不可）。

## 1. 机制

`pipeline/env/settle_cache.py`。一个进程 settle 完把世界状态写盘，其余进程还原它，
于是不再有第二次 settle。状态取自 `WarpVecEnv.snapshot_worlds`，它覆盖 qpos/qvel
**以及** `_PERSISTENT_ACROSS_STEP`（后者不会被 `mjw.forward` 从 qpos/qvel 重算）。

缓存记录每个 world **settle 之前**的 qpos 指纹，`load` 对不上就拒绝并指出是哪一个
world、期望与实得各是什么。这一条是刻意的：一份陈旧缓存若默默还原成另一个 draw，
manifest 会照常声称两臂已配对，而策略看的是另一个场景——正是 `CLAUDE.md` 记的
`use_fixed_reset_state_ids` 那类「写了、没人校验、于是错得无声无息」。

探针把 `MJWarpLiberoEnv.reset` 的三步拆开重放（`sub.env.reset` →
`controller.reset` → `settle`/还原 → `controller.reset`），两臂**只在中间那一步
不同**，其余逐字相同。第二次 `controller.reset()` 在还原之后，所以零空间参考也
跟着变成同一个。

## 2. 边界

- 一个任务（`libero_10/t7`）、32 个 bank 条目、`num_envs=1`。
  N>32 与多 world 并发下的行为**未测**。
- 本轮只验证了**起点**逐位相同，**没有**跑闭环去看它对成功率的影响。
  W4 的 50 局/臂结果（native 0.880、gsplat 0.840，差 +0.040，z=0.58、p=0.564）
  是在**未共用**的条件下得到的，本轮不改写它。
- 缓存尚未接进 `w3_closed_loop.py`；探针是拆开重放 reset 的三步，不是闭环本身。
- `max_episode_steps=312`：t7 专家演示 p90=305，仓库的 `_check_episode_budget`
  拒绝 288，312 是 8 步动作块的下一个倍数（与 W4 同口径）。
- 探针从 `/root/a07_testrepo/pipeline/env` 导入 `settle_cache`，其余模块从
  `/root/ConvexWarp-MJ/pipeline`（该副本的 env 文件与 WSL 正本 sha 一致，已核）。
- 付费 API：0。

## 3. 对 W4 退出条件的处置

| 条件 | 状态 |
|---|---|
| 新任务两臂各 ≥30 局 | **已满足**（W4：每臂 50 局） |
| 成功率差与 Wilson 区间入 decision.md | **已满足**（W4 §0） |
| settle 共用后 N=32 最近邻裕度 >2× | **已满足**（112× 未共用；共用后逐位相同） |

**W4 清单收口。** 下一步是 W5（番茄酱盒垂直切片），起点是 §4 的步骤 0：
`trellis2` 环境的显存冒烟。
