# GPU 侧奖励谓词覆盖率

`pipeline/scripts/measure_gpu_reward_coverage.py` 的产物。逐任务调用
`warp_libero_reward.resolve_libero_goal`，统计 40 个 LIBERO 任务里有多少能在
**MJWarp 的批量状态上**算出奖励，不回落到 CPU MuJoCo。

**为什么这是在线 RL 的关键路径**：在线 RL 每个 env step 都要奖励。若奖励只能由
CPU `_check_success` 给出，384 路 GPU rollout 会被 CPU 判定卡住，MJWarp 的吞吐
优势正好被吃掉。

**结果：13/40 = 32.5%。** `libero_spatial` 10/10，`libero_object` **0/10**。
详见 `docs/11 §4.2`。

⚠️ 覆盖率不等于正确性 —— 现有 `on` 是几何近似（xy 容差 + z 区间），不是 LIBERO
官方判定。上线前必须做与 CPU `_check_success` 的逐 episode 混淆矩阵。
