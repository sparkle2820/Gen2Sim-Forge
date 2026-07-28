# 训练仓库与开源生态调研

> 调研日期：**2026-07-27**。
> 判定口径：每个仓库只给三种结论之一 —— **采纳** / **只做对照** / **不采纳**，并给理由。
> 不做无判断的罗列。
>
> ⚠️ 标 `[已实测]` 的是我们自己在本机/训练机上跑过或逐文件核验过的；
> 标 `[文献]` 的来自公开文档与论文，**未经我们复现**，落地前必须自己重测。

---

## 0. 一页结论

| 层 | 采纳 | 只做对照 | 不采纳 |
|---|---|---|---|
| 数据格式 | **LeRobot v3.0**（唯一选择） | RLDS / TFDS | HDF5 自定义 |
| 训练框架 | **LeRobot** 主线 + 我们的纯 Torch OFT 路线 | openpi | 从零自研 trainer |
| 基模 | **LingBot-VA**（SOTA 对照 + 后训练候选）、**GR00T N1.x**（LeRobot 原生后训练） | π0.5、RDT | 自己做大规模预训练 |
| 并行仿真 | **MJWarp**（已在用，继续自建 WarpVecEnv） | ManiSkill3、Isaac Lab | 换 Isaac Sim 全家桶 |
| 世界模型 | — | GE-Sim 2.0 / RoboWorld（评测加速） | 现阶段作主线 |

**最重要的一条**：学长明确反对盲目追求大规模预训练，倡导**轻量化、广迁移的后训练路线**。
本调研的全部选型都服从这条 —— 判据是「**能不能在 1–2 张 24GB 卡上后训练**」，
而不是「榜单上多少分」。

---

## 1. 数据 / 训练框架层

### 1.1 LeRobot — **采纳，作为唯一数据格式**

`huggingface/lerobot`

| 项 | 事实 |
|---|---|
| 数据格式 | **LeRobotDataset v3.0**：tabular(parquet) + visual(mp4) + metadata 三支柱 `[文献]` |
| v2→v3 关键变化 | 从「一 episode 一文件」改为「多 episode 打进一个 parquet/mp4」，episode 边界由 metadata 解析而非文件名 → 文件系统压力大降、初始化更快 `[文献]` |
| 生态规模 | 截至 2025-09 已有 **16K+ 数据集 / 2.2K+ 贡献者** 使用该格式 `[文献]` |
| 内置策略 | ACT、Diffusion Policy、SmolVLA、π0（移植）、GR00T N1.5（与 NVIDIA 合作） |
| 与我们的接口 | 数采落盘直接用 v3.0；一份数据同时喂 ACT/DP 和将来的 VLA 后训练 |

**判定：采纳。** 理由不是「它最好」，而是**它已经是事实标准**——GR00T 官方后训练走它、
LingBot-VLA 内置它的管线（含 `convert_dataset_v21_to_v30.py`）、16K 数据集在上面。
我们自己造格式等于自绝于所有开源基模。

**行动**：M3 阶段所有数采（仿真 + 将来真机）**一律按 LeRobot v3.0 落盘**，写进验收标准 D。

### 1.2 openpi (π0 / π0.5) — **只做对照**

`Physical-Intelligence/openpi`

| 项 | 事实 |
|---|---|
| 定位 | π0-FAST-DROID 训练管线的近似开源实现 `[文献]` |
| π0.5 | π0 的升级版，开放世界泛化更好，2025-09 发布 `[文献]` |
| LoRA 配置 | `gemma_2b_lora` / `gemma_300m_lora`，示例 batch=64 `[文献]` |
| 单卡可行性 | 官方文档给的显存估算假设单 GPU，多卡可用 `fsdp_devices` 降低单卡占用；**PyTorch 后端目前缺原生 LoRA 支持**（社区 issue #842 仍在提议阶段） `[文献]` |

**判定：只做对照。** JAX 主线 + PyTorch 后端 LoRA 未就绪，意味着在我们的 3090 上做
后训练要先趟一遍框架坑。**收益不确定，成本明确**。先作为 LIBERO 榜单的第三方数字来源，
等 PyTorch LoRA 落地再重新评估。

### 1.3 OpenVLA-OFT + 我们的纯 Torch 路线 — **采纳（已在手）**

我们已经把 tf 依赖从数据层彻底拆掉（`pipeline/prismatic_patches/torch_libero.py`）：

- 归一化统计 vs 官方 `dataset_statistics.json` **最大偏差 `7.63e-08`**（mean/std/max/min/q01/q99 × action+proprio 全字段）`[已实测]`
- 样本数 `49,946 = 52,970 − 432×7` 分毫不差 `[已实测]`
- 单 worker 27 样本/s（×12 workers ≈ 325/s），bs8/卡 的 OFT 训练绰绰有余 `[已实测]`
- 只覆盖 4 个 LIBERO no_noops 数据集；OXE 混合 / ALOHA 仍走 RLDS 路径（保留未删）

**判定：采纳。** 这是我们唯一完全掌控的训练栈，且已解决 `tf 2.15 锁死 numpy<2` 的环境地狱。
但要注意 `docs/01 §9.3`：历史 98% 是在 **500-集本地变体**上训的，不是官方 432 集。

---

## 2. 开源基模层（判据：单卡能不能后训练）

### 2.1 LingBot-VA — **采纳（SOTA 对照 + 后训练首选候选）**

`Robbyant/lingbot-va` · arXiv:2601.21998

| 项 | 事实 |
|---|---|
| LIBERO 成绩 | 四套件平均 **98.5%**（Long 98.5±0.5 / Spatial 98.5 / Object 99.6 / Goal 97.2）`[文献]` |
| 架构 | 自回归扩散、双流 MoT、Wan-Video backbone、**VAE latent 输入**（非原始像素） |
| 权重 | `lingbot-va-posttrain-libero-long`：19 文件 / **24.4GB**（text encoder 11.36GB + transformer 10.18GB + VAE 2.82GB）`[已核验]` |
| 许可 | 代码 + 权重 **Apache-2.0**；但 `robbyant/libero-long-lerobot` 数据集是 **CC BY-NC-SA（非商用）** |
| 环境 | Python 3.10 / torch **2.9.0+cu126** / diffusers 0.36 / transformers 4.55.2 `[已实测：已建独立 conda 环境并通过 import + bf16 SDPA 自检]` |
| 单卡显存 | 官方只在 **RoboTwin** 小节给出 24GB + offload 口径，**LIBERO 未给单卡实测**；`shared_config.py` 默认 `enable_offload=False` `[已核验]` |

**已踩过的坑（可直接复用）** `[已实测]`：

1. 官方代码在 `attn_mode=torch` 时仍 **import-time 强制依赖 `flash_attn`** → 需改为可选。
2. checkpoint 的 `transformer/config.json` 默认 `attn_mode=flex`，必须原子改为 `torch`。
3. `va_libero_cfg.py` 有配置赋值对象错误：`update()` 后把 `infer_mode='server'` 写回了
   `va_shared_cfg`，导致 LIBERO config 实际缺 `infer_mode`。
4. 官方 `launch_client.sh` 默认**只跑 `libero_10`**，不是四套件；完整 98.5% 对照需依次跑
   `spatial/object/goal/10`，每套 10 tasks × 50 episodes，自行汇总 4 份 JSON。
5. 官方 client **每个 rollout 无条件编码 MP4**，2000 rollouts 的磁盘 I/O 不可忽略；
   其续跑分支因 `video_save_root_dict=None` 实际不可达。

**判定：采纳。** 它是 LIBERO 上现成的 SOTA 对照，把我们的报告从「复现 OFT」升级为
**「横向对比三代范式」**（Flow Matching ~80.3% vs OFT ~97 vs VA 98.5 同表）。
⚠️ **复训不可行**（后训练示例是 FSDP 8 卡），只做后训练/评测。
⚠️ 数据集非商用许可，学术随便用，**严禁混入任何商业交付物**。

### 2.2 GR00T N1.x — **采纳（LeRobot 原生后训练的最短路径）**

`NVIDIA/Isaac-GR00T`（当前 README 标 N1.7）

| 项 | 事实 |
|---|---|
| LeRobot 集成 | **可直接在 LeRobot 里 post-train 和 evaluate N1.5**，是 LeRobot 团队与 NVIDIA 的合作项目 `[文献]` |
| 数据 | 训练语料建立在 **LeRobot dataset 格式**之上；可用任意 LeRobot 数据集微调 `[文献]` |
| N1.5 改进 | 语言 grounding、泛化、真实世界表现，用了架构改良 + FLARE 训练技术 `[文献]` |
| 真机 | 可通过 LeRobot 驱动直接控制 Reachy 2 / SO-101 `[文献]` |

**判定：采纳（作为 M4 的主要后训练候选之一）。** 它是目前**唯一**「官方支持在 LeRobot
里单命令后训练」的开源基模——正好命中学长说的「轻量化后训练 + 广迁移」。
**下一步必须自己实测**：N1.5 在单张 3090 24GB 上的 LoRA/全参后训练显存与吞吐。

### 2.3 LingBot-VLA 2.0 / RDT / 其他 — **只做对照**

LingBot-VLA (4B, Apache-2.0) 内置 LeRobot 3.0 管线，值得留意；但 VA 已经占住我们的
LIBERO 对照位，同时上两个会摊薄精力。**先把 VA + GR00T 两条跑通再说。**

---

## 3. 并行仿真层（这是我们的主战场）

### 3.1 MJWarp — **采纳（继续自建 WarpVecEnv）**

`google-deepmind/mujoco_warp`，由 **Google DeepMind + NVIDIA 作为 Newton 项目的一部分**
维护 `[文献]`。

我们已有的实测资产 `[已实测]`：

- 版本门：`mujoco-warp >= 3.10.0.2, < 4`，根因见 `docs/04 §3.1`
- 跨引擎保真：CPU MuJoCo vs MJWarp 100 steps `qpos 1.00e-05` / `qvel 8.41e-05`
- bare 吞吐（3090, N=1024）：`206k – 673k` world-steps/s（视资产）
- 完整闭环（双相机 CUDA RT + 策略 + torque OSC + 25 substeps, N=384）：**≈ 983 control world-steps/s**
- 官方已知限制：PGS/noslip、PLUGIN actuator/sensor、IMPLICITFAST midpoint 不支持或不完整

**判定：采纳，且继续自建。** 我们在 MJWarp 上的 torque OSC、staged reward、CUDA Graph
捕获、局部 reset、原子 checkpoint 已经是**别人没有的独有工作**，换栈等于扔掉三周成果。

### 3.2 ManiSkill3 — **只做对照（但必须认真做一次）**

| 项 | 事实 |
|---|---|
| 吞吐 | benchmark 环境 **30,000+ FPS**，显存比其他平台**少 2–4×** `[文献]` |
| 对比 | 论文声称在速度和显存效率上优于 Isaac Lab 和 MuJoCo `[文献]` |

**判定：只做对照。** ⚠️ **口径警告**：30k FPS 的 "FPS" 与我们的 `control world-steps/s`
和 `physics world-substeps/s` **不是同一单位**。我们的 983 control world-steps/s
× 25 substeps = ~24.6k physics substeps/s，还没算双相机 ray tracing 和 7B 级策略推理。
**在把单位对齐之前，任何「我们比 ManiSkill3 慢 30 倍」的说法都是错的。**

**行动（M1）**：拿 ManiSkill3 跑一个**与我们契约完全相同**的单物体桌面任务
（20Hz 控制、25 substeps、双 256×256 相机、同样的 world 数），做一次公平口径对齐。
这个数字本身就是论文里的一张表。

### 3.3 Isaac Lab — **只做对照**

Isaac Lab **已经通过 Newton 集成了 MJWarp** `[文献]`，也就是说它和我们跑在同一个物理
后端上。所以问题不是「MJWarp vs Isaac Lab」，而是「自建 WarpVecEnv vs Isaac Lab 的
env 抽象层」。

**判定：只做对照。** Isaac Lab 的价值在于 env/task 抽象和 NVIDIA 生态（Isaac Sim 资产、
Omniverse 渲染），代价是极重的依赖栈。**现阶段我们的瓶颈不是缺 env 抽象，是缺资产和
数据**，换栈解决不了这个。

### 3.4 RoboVerse / MetaSim — **只做对照（但是横向路线的重要参照系）**

`RoboVerse`（arXiv:2504.18904）= 仿真平台 (**MetaSim**) + 合成数据集 (**10M+ transitions**)
+ 统一 benchmark 三件套；MetaSim 把不同仿真器抽象成**通用接口** `[文献]`。

**判定：只做对照，但必须读透。** 理由：**RoboVerse 做的正是我们横向路线想做的事**
（统一环境资产 + 机器人资产 + 数采管线）。它是我们的：

1. **参照系** —— 他们的接口抽象怎么设计的，直接抄思路；
2. **差异化压力** —— 我们必须说清楚「为什么还需要我们这一套」。
   我们目前的答案是：**MuJoCo 权威语义 + MJWarp GPU rollout 的共存设计，以及
   fail-closed 的资产验收门禁**——RoboVerse 侧重「一个接口接所有仿真器」，
   我们侧重「一条管线里语义和速度各自有权威来源、每个资产都要过门」。
   这条差异化能不能立住，**是论文成败的关键**，M4 必须讨论清楚。

---

## 4. 世界模型层 — **现阶段只做对照，不作主线**

| 项目 | 事实 `[文献]` |
|---|---|
| **GE-Sim 2.0**（AGIBOT Genie Envisioner 2.0） | 从「view-only」视频世界模拟器升级为**闭环**世界模拟器，能与策略模型精确交互并给出反馈；配套 EnerVerse-AC（动作条件世界建模）和 EWMBench（评估仿真保真度/动作正确性/语义对齐） |
| **RoboWorld** (arXiv:2607.01060) | 自动化评测管线 = 快速自回归视频世界模型 + task-progress-aware VLM judge；用 **Step Forcing** 让长程动作条件 rollout 又快又可靠 |
| 定位 | 世界模型正在从「生成好看的视频」转向「**给策略做可信的闭环评测**」 |

**判定：不作主线，但盯住「评测加速」这一个用途。**

理由很直接：我们现在连**物理仿真**的 frozen 闭环成功率（50.5%）都和 CPU 官方
（86%）对不上（`docs/04 §6`）。在物理管线的归因做完之前引入神经仿真器，只会
**多引入一层无法归因的误差**。

但有一个具体的**将来**接口值得留着：`docs/ACCEPTANCE_SPEC.md` 里 CPU strict 四套评估
要 **10–12 小时**，是我们最贵的验收环节。如果 RoboWorld 这类 neural judge 能证明与
官方 `_check_success` 的一致性，它可以做**预筛**（先用它砍掉明显不行的 checkpoint，
只把候选送去跑官方 strict）。**这是 M4 的一个待验证议题，不是当前工作。**

---

## 5. 对我们路线的直接影响

1. **数据格式今天就要定死**：LeRobot v3.0。晚定一天，将来转换成本翻倍。
2. **基模选型的判据是单卡后训练可行性**，不是榜单分数。当前候选序：
   **GR00T N1.5（LeRobot 原生）> LingBot-VA（已建环境、已踩坑）> π0.5（等 PyTorch LoRA）**。
3. **仿真栈不换**，但必须做一次 ManiSkill3 的**同口径**对齐——这既是自证，也是论文素材。
4. **差异化叙事的靶子是 RoboVerse**，必须在 M4 之前把「为什么还需要我们这一套」想清楚。
5. **世界模型现在只当评测加速的候选**，不进主线。

### 5.1 横向路线的核心产物：统一 `obs → action` harness

这是 2026-07-12 就识别出来、但一直没做的事项，现在正式列为横向路线的第一优先级：

> 抽象出统一的「策略推理接口」(`obs → action`)，把 OpenVLA-OFT / 我们的 Flow /
> LingBot-VA / GR00T 全部接进**同一个 GPU-batched 评测 harness**。

价值有三层：

1. **对内**：换基模不用重写评测代码，M5 的训练部署迭代速度直接翻倍；
2. **对外**：「GPU-batched LIBERO / 多场景评测 harness」可**独立成 workshop 素材**；
3. **对论文**：它是主线论文里「统一推理和训练生态」这一节的实体支撑。

---

## Sources

- [LeRobotDataset v3.0 (HF blog)](https://huggingface.co/blog/lerobot-datasets-v3) · [LeRobotDataset v3.0 (docs)](https://huggingface.co/docs/lerobot/lerobot-dataset-v3) · [LeRobot: An Open-Source Library for End-to-End Robot Learning](https://arxiv.org/html/2602.22818v1)
- [Physical-Intelligence/openpi](https://github.com/Physical-Intelligence/openpi) · [openpi issue #842: LoRA for pi0.5 PyTorch backend](https://github.com/Physical-Intelligence/openpi/issues/842) · [openpi issue #711: PI05 LoRA on LIBERO](https://github.com/Physical-Intelligence/openpi/issues/711)
- [NVIDIA/Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) · [NVIDIA Isaac GR00T in LeRobot](https://huggingface.co/blog/nvidia/nvidia-isaac-gr00t-in-lerobot) · [Post-Training Isaac GR00T N1.5 for LeRobot SO-101](https://huggingface.co/blog/nvidia/gr00t-n1-5-so101-tuning) · [GR00T N1 paper](https://arxiv.org/html/2503.14734v1)
- [google-deepmind/mujoco_warp](https://github.com/google-deepmind/mujoco_warp)
- [ManiSkill3 (OpenReview)](https://openreview.net/forum?id=GgTxudXaU8) · [ManiSkill Performance Benchmarking](https://maniskill.readthedocs.io/en/latest/user_guide/additional_resources/performance_benchmarking.html)
- [Isaac Lab: A GPU-Accelerated Simulation Framework for Multi-Modal Robot Learning](https://arxiv.org/pdf/2511.04831)
- [RoboVerse (arXiv:2504.18904)](https://arxiv.org/abs/2504.18904) · [RoboVerse project page](https://roboverseorg.github.io/)
- [RoboWorld: Fast and Reliable Neural Simulators for Generalist Robot Policy Evaluation](https://arxiv.org/html/2607.01060) · [GE-Sim 2.0](https://arxiv.org/pdf/2605.27491) · [AGIBOT Genie Envisioner 2.0 (The Robot Report)](https://www.therobotreport.com/agibot-unveils-genie-envisioner-2-0-advance-world-models-scalable-simulators-embodied-ai/)
- LingBot 生态：本地已核验报告 `LingBot_GitHub开源生态调研报告.md`（2026-07-12 快照）+ 官方仓库 `Robbyant/lingbot-va` commit `7c6ffa9` 逐文件审计
