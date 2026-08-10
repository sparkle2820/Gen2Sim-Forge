# 跑 RLinf 训练器：循环转起来了（rc=0），但**没有学习信号**

目标不是出成绩，是把 RLinf 的训练循环对 TurboVLA **转起来**。用最小规模
（4 env、24 步、micro_batch 1）。

## 走通了的层

| 层 | 状态 |
|---|---|
| hydra 配置解析（`model/turbovla` + `env/libero_spatial_tiny` 两个配置组） | ✅ |
| Ray 集群启动、两块 GPU 的 placement | ✅ |
| **模型注册在每个 worker 进程里生效** | ✅ |
| `TurboVLAPolicy` 加载 SFT checkpoint、包成 RL 策略 | ✅ |
| **FSDP 包装**（`full_shard`） | ✅ |
| 进入 rollout | ✅ |
| 轨迹回传给 actor、算 advantage、跑一次 actor 更新 | ✅ **rc=0** |

## 一次完整 step 的读数

```
num_trajectories=4   episode_len=24.0
generate_rollouts=12.218s   cal_adv_and_returns=0.023s   actor/run_training=1.465s
```

## ⚠️ 两个必须一起报的问题

**① 没有学习信号。** `advantages_mean/max/min = 0`、`grad_norm = 0`、
`policy_loss = 0`。24 步的 episode 里没有任何 LIBERO 任务可能成功，GRPO 一组内两条
轨迹回报相同 → advantage 恒为 0 → 梯度为 0。
**这对冒烟配置是预期的，但它意味着「跑通」只证明了管道连通，没证明能学。**

**② `actor/approx_kl = 26.775`，而参数没变过。** rollout 与更新遍之间理应
ratio≈1、approx_kl≈0；实测 `ratio=0.958`、`clipped_ratio=0.984`。
我们的独立端到端测过 `max|Δlogprob| = 0.000e+00`，所以差异是**在 RLinf 的路径里
产生的**——候选：FSDP 分片/精度、`rollout/sync_model_from_actor` 的权重同步、
采样温度。⚫ **未查清**。因为 advantage 恒为 0，这一步没造成实际损害，
但它正是「跑得好好的、结果悄悄是错的」那一类，**上真训练前必须查**。

## 曾经的卡点：`forward_inputs` 只能装张量（已解决，方案 B）

`huggingface_worker._split_policy_output` 对 `forward_inputs` 里**每个值**做
`torch.split(value, sizes, dim=0)`。我们放了 `instructions`（`list[str]`）→
`AttributeError: 'list' object has no attribute 'split'`。

RLinf 自己的适配器放的全是张量（`input_ids` / `attention_mask` / `pixel_values` /
`action_tokens`）——**它们把文本在 rollout 阶段就 tokenize 掉了**，而 TurboVLA 的
文本编码器吃的是原始字符串、内部才 tokenize。

**选了 B（保住端到端梯度）**，但实现比原计划简单：不拆 TurboVLA 的文本编码器，
而是把指令按 UTF-8 编成 `LongTensor [B, 256]` 做**传输**，更新遍解回字符串再走原路径。
可微图完全没动 —— 文本编码、视觉编码、融合在更新遍照跑，梯度仍能到达感知主干。
超长指令**报错而不是截断**（截断会悄悄换掉策略被条件化的任务）。
`samples` 也从嵌套 dict 摊平成 `samples_dinov3`，同理。

## 另一个契约：聚合的所有权在 RLinf

`act()` 原本把 log-prob 在 chunk 与动作维上求和 —— 独立用是对的，接 RLinf 是错的。
它的三种 `logprob_type`（`token_level`/`action_level`/`chunk_level`）**都**先 reshape
成 `[bsz, num_action_chunks, action_dim]` 再自己聚合。交一个已求和的向量过去，
它会把长度 B 的张量 reshape 成 `[-1, action_dim]` 然后炸。
现在 `act(reduce=False)` 交出逐元素张量。

## GRPO 的分组约束

`scores.reshape(-1, group_size)`：env 会平摊到各 rank，**每 rank 的 env 数必须 ≥
group_size**。2 env / 2 卡 / group_size 2 → 每卡 1 个，凑不满一组。改成 4 env。

## 沿路修掉的三个真问题

1. **注册只在 driver 生效**（`get_model` 返回 None → `'NoneType' has no attribute 'eval'`，
   离真因隔好几层）。Ray worker 是独立进程、各自重新 import。RLinf 没暴露
   `worker_process_setup_hook`，改用 `sitecustomize.py`（CPython 启动时自动导入，
   对所有子进程生效），**不用改 RLinf 的 checkout**。
2. **FSDP 要求扁平参数 dtype 一致**。此前我故意让 critic 留 fp32（数值更稳），
   FSDP 直接拒绝。改为全部跟随主干 dtype ——
   **分布数学仍在 fp32**（头内部显式 `.float()`），让出的是 critic 权重精度，
   不是 log-prob 精度。
3. **FSDP 要求 `requires_grad` 一致**（`use_orig_params=False` 时）。
   `TurboVLAPolicy` 是评估策略、冻了一部分。开 `use_orig_params: True` 保留原有
   冻结意图，比强行全部解冻保守。

## 隔离

- 训练依赖装在**克隆环境** `rlinf-train`（`conda create --clone flowmatch-qwen`），
  因为 RLinf 的 env 依赖要 `trimesh 5.0.0` / `tensorflow 2.21` / `protobuf` 降级，
  而这些会改掉我们的评估口径。**原环境按构造不受影响。**
- ⚠️ 但要记一笔：在决定克隆**之前**，我已经往原环境装过 8 个包（tensorboard/torchdata
  等）。已卸载，并与最初基线逐行对比确认**无删除、无降级**，53 项测试复跑全绿。
  原环境现在相对基线只多了 ray/hydra/omegaconf 那批（集成测试需要）。
- 全部新文件在独立目录，**没有改 RLinf 的 checkout**（训练入口是复制一份加注册）。
