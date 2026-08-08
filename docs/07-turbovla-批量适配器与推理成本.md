# 07 · TurboVLA 批量适配器与推理成本

> 2026-08-07。把 TurboVLA 接进 MJWarp GPU rollout 的适配器（T4 harness 的第一个实现），
> 以及 batch size 从 1 到 384 的推理成本实测。
> 环境：RTX 3090 / torch 2.5.1+cu121 / bf16。

---

## 1. 为什么需要适配器

TurboVLA 的三个公开推理入口 —— `predict_normalized_action_chunk`、
`predict_env_action_chunk`、`predict_env_action_chunk_from_obs` —— **全是单环境的**：
每个都把输入包成单元素列表，最后取 `pred[0]`。我们的 harness 一次步进 **N=384 个世界**，
循环调用等于每个控制步 384 次前向。

批量机制其实在下一层已经具备：

```python
_build_batch(Sequence[img], Sequence[img], Sequence[state])
    -> {"dinov3": (B, 2, ...)}, states (B, 8)
model(list_of_instructions, samples, states) -> (B, chunk, action_dim)
```

`pipeline/scripts/turbovla_batch_policy.py` 绕过单环境包装层直接驱动这一层，
不重实现任何变换。

### 观测兼容性（已核对，非假设）

| | 我们的 `WarpFlowObservation` | TurboVLA `state_from_libero_obs` |
|---|---|---|
| proprio 布局 | `position(3) + axis_angle(3) + gripper(2)` | `eef_pos(3) + quat2axisangle(3) + gripper_qpos(2)` |
| 相机名 | `agentview` / `robot0_eye_in_hand` | 同 |

**同序同义，无需置换。** 唯一不能照搬的是图像朝向：TurboVLA 对 LIBERO 观测做
`rotate_libero_image`（180° 翻转），而 MJWarp 的图有自己的约定，
所以适配器用 `image_transform` 显式声明，而不是埋一个静默翻转
——搞错的话策略照跑、动作看着合理、每个 episode 都失败。

---

## 2. 正确性：批量必须等价于逐条

### 2.1 一个宽容差差点放过真问题

第一版测试断言 `max|diff| < 5e-2`，实测批量与单条差 **1.17e-2**，我写下"bf16 噪声"。
换 fp32 重测得 **1.30e-2** —— 量级相同，**所以不是精度问题**，那个解释是错的。
而 5e-2 的容差既容得下这个差异、**也容得下真正的布局 bug**。

### 2.2 换成结构性判据后查清了性质

fp32、同输入：

| 判据 | 结果 | 含义 |
|---|---|---|
| A 单条重复两次 | `0.000e+00` | 确定性 |
| B 批量重复两次 | `0.000e+00` | 确定性 |
| C 批内 4 行（输入完全相同） | `0.000e+00` | **世界之间不串扰** |
| D **B=1** vs 单条 | `0.000e+00` | **变换链正确** |
| E B=2 / 4 / 8 vs 单条 | `3.04e-03` **恒定** | 不随 B 增长 |

→ 是 **cuBLAS 在 B=1 与 B>1 选用不同 GEMM 核**造成的数值差异，良性。

测试现在断言这三条而不是一个宽容差：**B=1 必须逐位相同**、
**相同输入的批内各行必须相同**、**差距不得随 B 成比例增长**。
已验证故意改错图像变换时测试会失败。

> ⚠️ bf16 下 E 那组落在 `2^-7` / `2^-6` 相邻两档上，单看像"翻倍"，
> 增长阈值取 3.0 以区分量化粒度与真实累积（fp32 下该组是平的）。

---

## 3. 推理成本：batch 1 → 384 实测

在此之前唯一的显存数字是 **batch=1 的 805 MiB**（CPU LIBERO 评估时测的）。
视觉 token 随 batch 线性增长、注意力可能超线性，所以那个数**不能外推**
—— 这组扫描就是为了给出真实曲线。

模型常驻显存 **427 MiB**。

| B | 延迟 | 吞吐 | 每世界 | 峰值显存 | 边际增量 |
|---:|---:|---:|---:|---:|---:|
| 1 | 22.2 ms | 45.0 世界/s | 22.23 ms | 445 MiB | — |
| 8 | 48.7 ms | 164.3 | 6.09 ms | 512 MiB | +67 |
| 32 | 140.7 ms | 227.5 | 4.40 ms | 741 MiB | +229 |
| 128 | 518.5 ms | 246.9 | 4.05 ms | 1,659 MiB | +918 |
| **384** | **1448.1 ms** | **265.2** | **3.77 ms** | **4,106 MiB** | +2,447 |

### 3.1 显存强次线性 —— 好消息

B=1 是 445 MiB，B=384 只到 **4,106 MiB**。若按 batch 线性外推该是约 170 GB。
边际成本 `(4106 − 1659) / (384 − 128) =` **9.56 MiB / 世界**，
其余是约 430 MiB 的固定模型开销。

**24 GB 卡上给 MJWarp 留的空间充裕。**

### 3.2 吞吐在 B=32 之后饱和

`45 → 164 → 228 → 247 → 265` 世界/s。从 32 加到 384（12 倍批量）
只换来 **17% 的吞吐提升**，每世界成本从 4.40 ms 降到 3.77 ms。
说明 **B≈32 就已经把 GPU 喂饱**，再堆批量主要是省固定开销。

### 3.3 延迟必须按 chunk 摊薄来读

B=384 单次前向 **1448 ms**。直接对比会得出错误结论：
全闭环 `983 world-steps/s @ N=384` 意味着每控制步只有 391 ms 预算，
1448 ms 是它的 3.7 倍，看起来 TurboVLA 会成为压倒性瓶颈。

**但 TurboVLA 是 chunk 12、执行 12 步**（`num_open_loop_steps 12`），
推理不是每个控制步都做：

```
1448 ms / 12 步 ≈ 121 ms / 控制步
```

低于渲染的 209.9 ms（渲染占全闭环预算 53.7%，见 `docs/06`）。

> ⚠️ **这个摊薄是算出来的，不是实测。** 未计入：观测张量搬运、
> 动作反归一化、chunk 边界的同步开销、以及 chunk 内步进时观测是否仍需渲染。
> 要坐实必须真跑闭环。

---

## 4. 未验证

- ⚫ **端到端闭环零次** —— 适配器从未与 `WarpFlowObservation` 实际对接过。
  形状与相机名核对过，但没跑通过一次。
- ⚫ **§3.3 的摊薄是推算**，见上。
- ⚫ **成功率未测** —— 本文只有速度与显存，没有 TurboVLA 在 MJWarp 观测下的任务成功率。
  它在 CPU LIBERO 上的复现见门禁记录；MJWarp 观测与 CPU 观测存在未归因的域差
  （`docs/04 §6.3` 的 `50.5% vs 86%`），**不能假设成功率会平移过来**。
- ⚫ 只测了 256² 双相机一种观测形状。
- ⚫ bf16 单精度模式；论文配方是 FP32 策略 + BF16 autocast，两者显存/速度会有差异。

---

## 5. 一个「对大多数成员成立」的变换（2026-08-07 踩到）

复现门禁的驱动脚本用套件名推导 checkpoint 文件名：

```bash
--ckpt_path "$A/TurboVLA/checkpoints/libero/${SUITE#libero_}.pth"
```

四个套件里**三个**能对上（`libero_spatial`→`spatial.pth`、`object`、`goal`），
所以 spatial / object / goal 全部跑通，**直到链条最后一个才炸**：

```
FileNotFoundError: TurboVLA checkpoint not found: .../checkpoints/libero/10.pth
```

`libero_10` 的 checkpoint 在 release 里叫 **`long.pth`**。

📌 **对大多数成员成立的变换，正是那种会晚爆的。** 前三个跑通给了它虚假的可信度，
而失败发生在已经花掉两个多小时之后。已改为显式 `case` 映射，
未知套件直接 `exit 1`，checkpoint 不存在时**列出目录里实际有什么**
（而不是只说"找不到"——见 `docs/06 §2.4` 同一族的教训）。

---

## 6. 复现

```bash
P=/root/miniconda3/envs/flowmatch-qwen/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

# 正确性（含 B=1 逐位等价、批内不串扰、差距不随 B 增长）
$P COACD_Automatical-form-main/../pipeline/scripts/test_turbovla_batch_policy.py

# batch size 扫描
SIZES=1,8,32,128,384 REPS=6 CUDA_VISIBLE_DEVICES=1 $P tv_batch_bench.py
```
