# RLinf 集成：接口绑定 + 真权重端到端

`docs/11 §4.4`。分两级验证，因为它们证明的东西不同。

## 一级：接口绑定（`test_rlinf_integration.py`，装了 RLinf 才跑）

5/5。第一条断言是 `_HAVE_RLINF is True` —— 适配器在 RLinf 缺席时会回落到一个同形状的
替身基类，**那个回落恰好也是契约漂移不被发现的方式**。

## 二级：真权重端到端（`e2e_rlinf_obs_to_action.py`）

用域内后训练的 checkpoint（94.0% 的起点）：

```
RL 头新增参数 66,645 / 主干 216,073,239
rollout            action(4,12,7)  logprob(4,)  value(4,)
update 遍重打分     max|Δlogprob| = 0.000e+00  ->  PPO ratio = 1.000000
deterministic      与 SFT 头【逐位相同】(max|Δ| = 0.000e+00)
```

## 只有真环境格式 + 真权重才暴露的两个缺陷

1. **观测键名全错。** 我的 `_unpack` 要 `instructions`/`samples`/`state`，而 RLinf 的
   `LiberoEnv._wrap_obs` 给的是 `main_images`/`wrist_images`/`states`/`task_descriptions`，
   且图像是**原始**的、proprio 是**未归一化**的。直接喂进去会跑通并返回看似合理的动作
   —— **没有症状的错误**。已加观测桥，且**桥直接调 TurboVLA 自己的 `_build_batch`**，
   不重写预处理（重写就是又一个可分叉的地方）。缺桥时**报错而不是猜**。
2. **bf16 主干 + fp32 新头**：value head 的 LayerNorm 直接抛
   `expected BFloat16 but found Float`。顺带引出一个数值问题：log-prob 要在
   **horizon × action_dim = 84** 个维度上求和，bf16 只有约 3 位十进制
   —— **在那里累加会把 PPO ratio 量化成比它要测量的策略更新还粗的台阶**。
   现在分布数学一律 float32，而**确定性动作仍在主干 dtype 里算**，以保住逐位还原。

⚫ **仍未做**：RLinf 的**训练器**（Ray + hydra + 它的 LIBERO 环境）没跑过。
已证明的是策略能吃 RLinf 的观测、能出 log-prob/value、更新遍能重打分，
**不是** PPO/GRPO 能收敛。
