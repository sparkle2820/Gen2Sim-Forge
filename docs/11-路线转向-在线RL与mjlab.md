# 11 · 路线转向：在线 RL、mjlab、以及一条被反复违反的方向铁律

> 2026-08-09。这份文档记三件事：**管线的正确方向**（被反复搞反过）、
> **在线 RL 生态的实况**（此前的生态调研这一层是空的）、
> 以及**完整读 MJWarp 官方文档后对若干结论的更正**。

---

## 1. ⚠️ 方向铁律（写在最前，因为违反过多次）

```
训练 / 后训练  →  MJWarp 视觉域（GPU 批量 rollout，这是它存在的理由）
权威判定       →  CPU MuJoCo 的官方 _check_success
CPU 成功率     →  迁移测试，不是准入门
```

**反过来做——拿 CPU 域训出来的策略去 MJWarp 上评估——只有一个正当用途：归因梯子**，
用来定位差异出在哪一级。定位完就该换回正方向。

### 1.1 我们违反了多少次

| 策略 | 训练域 | 评估域 | 方向 |
|---|---|---|---|
| `cp1400` | CPU 渲染的演示 | MJWarp | ❌ |
| 共适应版 | MJWarp 重渲染 | MJWarp + CPU strict | ✅ |
| TurboVLA | CPU LIBERO | MJWarp | ❌ |

TurboVLA 那次的结论尤其站不住：测出 **50.5%** 后写下「域差不是 `cp1400` 特有的」。
但那测的是**一个从没见过 MJWarp 图像的策略在 MJWarp 上的表现**——它当然差。
**这个数说明不了基模好坏，只说明它没被域内训练过。**

📌 **为什么反复犯**：不是忘，是每次都选了最省事的路。现成 checkpoint 丢进 L4
跑 4 分钟就有数；正确做法要先域内后训练（约 30 分钟）再评估。
**便宜的测量不能拿来回答昂贵的问题。**

### 1.2 连带一个待裁决的规范冲突

项目规范要求「任何修改策略权重的候选，晋级前必须过 CPU strict 四套」。
该规则的**前提是这个 checkpoint 要用在 CPU 域**。若目标是 MJWarp 域内的在线 RL，
CPU strict 应是**迁移测试**而不是准入门——**两种读法对同一个数字给出相反结论**。
`docs/09 §6.6` 的「E2 判负」是按前一种读法下的。**未擅自更改规范。**

---

## 2. MJWarp 是干什么用的（完整读官方文档后）

> MJWarp is optimized for **throughput**... MuJoCo is optimized for **latency**.
>
> MJWarp is well suited for applications where **large numbers of samples are
> required, like reinforcement learning**.
>
> 渲染器：**a single hit raycaster optimized for high throughput and low fidelity**

NVIDIA 与 Google DeepMind 联合开发，**为 RL 造样本而生**。
所以「MJWarp 渲染效果差」这个提法本身有问题——低保真是明示的设计取舍，
而我们此前是在用它明说不擅长的用法。

### 2.1 三个「是不是漏了配置」的核查

| 项 | 结论 |
|---|---|
| **阴影** | **没漏。** `use_shadows` 默认 `False`、我们从未开启，但 LIBERO 两盏灯**都是 `castshadow=0`**，场景本身关了投影，开了也不变。（顺带确认 CPU 侧 `offsamples=4`，即 4× MSAA 属实） |
| **纹理** | 没漏。`use_textures` 默认 `True`，`enabled_geom_groups` 默认 `[0,1,2]` |
| **DoF 上限** | 文档警告「>60 DoF 显著降速」。实测 spatial **43** / object **51** / goal **37** / libero_10 **21~57**，**0/40 超标** → 吞吐数字（含 `docs/10` 那笔 Amdahl 账的 11.88%）不在降级区间 |

### 2.2 ★ 域随机化的面（此前严重低估）

之前只提了光照 5 个字段。实际可逐世界随机化的量：

| 类 | 字段 |
|---|---|
| **light**（8） | `light_pos` `light_dir` `light_diffuse` `light_specular` `light_ambient` `light_attenuation` `light_cutoff` `light_exponent` |
| **material**（6） | `mat_rgba` **`mat_emission`** **`mat_specular`** **`mat_shininess`** `mat_texrepeat` `mat_texid` |
| **camera**（4） | `cam_fovy` `cam_pos` `cam_quat` `cam_intrinsic` |
| **geom** | `geom_rgba` `geom_size` `geom_matid` `geom_pos` `geom_quat` `geom_friction` |

外加物理侧 `actuator` / `body` / `joint` / `pair` / `site` / `tendon`。

**两条更正：**

1. **`mat_specular` / `mat_shininess` 是可随机化的。** `docs/09 §4.1` 引上游
   「不支持 physically based material properties」时，暗示了高光完全不存在。
   实际是**有高光、只是不是完整 PBR**——这与 `render.py` 里的 `enable_specular` /
   `MAX_SHININESS` / `DEFAULT_MAT_SPECULAR` 一致。当时把它记成「文档与版本的差异」，
   **其实是把文档读窄了**。
2. **`mat_emission`**：上游渲染器按 `mat_emission * base_color` 参与着色。
   这是一个**直接作用在缺陷 B（`libero_object` 偏白，MAE 41.8）那一块**、
   而我们从未碰过的旋钮。

---

## 3. mjlab —— 官方 FAQ 指向的「用 MJWarp 直接训练」路径

MJWarp 文档 FAQ「How to train policies with MJWarp physics?」给出三条：
Isaac Lab（走 Newton API）、**mjlab**、MuJoCo Playground（走 MJX API）。

| | |
|---|---|
| 仓库 | [`mujocolab/mjlab`](https://github.com/mujocolab/mjlab) |
| license / 活跃 | **Apache-2.0**，⭐2777，**当天仍在 push** |
| 定位 | Isaac Lab 的 manager-based API + MuJoCo-Warp |
| **像素观测** | **真有**：`sensor/camera_sensor.py`「renders RGB and depth on the GPU using MuJoCo Warp」，支持 `rgb` / `depth` / `segmentation` |
| 任务 | 已有 `manipulation` / `tracking` / `velocity` / `cartpole` |
| 域随机化 | §2.2 那张表，**为 MJWarp 渲染器专门写的** |

### ❌ 3.1 更正：「mjlab 优先级高于 RLinf」是个层次混淆的判断（2026-08-10）

原文写的是：

> 判定：✅ 采纳，优先级高于 RLinf。RLinf 的 LIBERO 环境是 `multiprocessing` +
> `SubprocVectorEnv`（CPU 多进程）；mjlab 是直接站在 MJWarp 上的 GPU 像素管线。

**那是拿 RLinf 的【环境】去比 mjlab 的【环境】，然后据此给两个仓库排序。**
而 RLinf 的价值根本不在它的环境——那部分正是我们要替换掉的。两者不在同一层：

| 层 | 我们现状 | mjlab | RLinf |
|---|---|---|---|
| 仿真 / 环境 | **已有且已验证**（`WarpVecEnv` + GPU 奖励 40/40） | 同层的更成熟实现 | CPU 多进程（要替换的那个） |
| VLA 策略（带 log-prob） | ✅ `turbovla_stochastic_head.py` | 不涉及 | ⚠️ 有适配器，但**没有可转用的先例**（见 `docs/12 §7`：`openvla_oft` 走离散 token，不是连续头） |
| **RL 算法（分块动作 PPO/GRPO）** | **没有** | ❌ 见下 | ✅ LIBERO **98.11%** 实测 |

> **我们缺的是算法层，不是环境层 —— 而 mjlab 恰好在我们已经解决的那层最强。**

**核实（读源码，不是印象）：**

| | 实测 |
|---|---|
| mjlab 的 RL 侧 | 依赖 **`rsl-rl-lib==5.4.2`**（Isaac Lab / legged-gym 血统），`src/mjlab/rl/` 只是 `runner.py` + `vecenv_wrapper.py` 的薄封装，文档是 `training/rsl_rl.rst` |
| mjlab 的任务 | `cartpole` / `manipulation` / `tracking` / `velocity` —— **没有 VLA、没有语言条件、没有分块动作** |
| RLinf 的环境接口 | `LiberoEnv(gym.Env)` 带 **`chunk_step(chunk_actions)`** —— **分块动作是 VLA RL 的核心**（一次策略调用出 12 步、执行 12 步），mjlab 那层不涉及 |

⚠️ **还有一个此前没注意到的迁移代价**：mjlab 钉的是 **`mujoco~=3.11.0` /
`mujoco-warp~=3.11.0`**，我们在 3.9.0 / 3.10.0.2。而本项目有实测记录：
**只换 MuJoCo 版本，同一 checkpoint 的 `libero_object` 就从 88.0%（3.2.3）塌到
13.6%（3.9），落差 74.4pp**。迁 mjlab = 强制一次版本跳变，而版本跳变在这里是
**已知会改变成绩口径**的动作，全部基线要重测。

**修正后的判定：**
- **RLinf —— 采纳算法层**（分块动作 PPO/GRPO + VLA 适配器先例）。
- **mjlab —— 参考 / 潜在的环境层迁移目标，不是 RLinf 的替代**。
  它在我们已解决的那层更成熟，但迁移要付版本跳变的代价，收益是我们已经有的东西。
  ⚫ 继续自建 vs 迁过去，仍未拍板；但它**不再是**「优先级高于 RLinf」的关系。

📌 **判据教训：比较两个依赖之前，先确认它们在竞争同一个槽位。**
我按「谁的环境更贴 MJWarp」排了序，而真正的问题是「谁能训 VLA」。

📌 原文那条「这是我上一轮调研漏掉的，因为检索词是『VLA + RL』，而答案在 MuJoCo
自己的文档里 —— **检索面不够也是一种漏**」仍然成立。

---

## 4. 在线 RL 生态（此前生态调研的空白层）

| 仓库 | license | 活跃 | 判定 |
|---|---|---|---|
| [`RLinf/RLinf`](https://github.com/RLinf/RLinf) ⭐4.5k | **Apache-2.0** | 当天 push | ✅ **采纳**（算法与分布式基建） |
| [`PRIME-RL/SimpleVLA-RL`](https://github.com/PRIME-RL/SimpleVLA-RL) ⭐1.8k | MIT | 2026-01 | 只做对照 |
| [`Ariostgx/ript-vla`](https://github.com/Ariostgx/ript-vla) ⭐169 | **无 LICENSE** | 2025-06 | ❌ 不采纳（无许可，不可用） |
| [`Awesome-RL-VLA`](https://github.com/Denghaoyuan123/Awesome-RL-VLA) ⭐820 | — | 2026-05 | 综述，查文献用 |

**RLinf-VLA 已被 RSS 2026 接收**（另有两篇 OSDI 2026）。其 LIBERO 在线 RL 结果：

| | 四套均值 |
|---|---:|
| OpenVLA-OFT + **RLinf-GRPO** | **98.11%**（99.40 / 99.80 / 98.79 / 93.95） |
| TurboVLA（本仓库复现，`docs/08`） | 94.75% |
| `cp1400`（此前的主力） | 75.5% |

checkpoint 已发 HuggingFace。ManiSkill 上他们的结论是 **PPO 比 GRPO 更稳更好**。

### 4.1 流匹配没有显式似然，怎么做策略梯度

**RLinf 的答案是绕过，不是解决。** `RLT`（RL Token）两阶段：
①从 VLA 的 prefix hidden states 抽紧凑 `z_rl`；
②**冻结 VLA，只在 `z_rl` 上训一个轻量 off-policy actor-critic**。
流匹配头从不参与策略梯度，所以不需要似然。

| 动作头 | 在线 RL 做法 | 战绩 |
|---|---|---|
| 可算似然（OpenVLA-OFT、离散/回归头） | **直接 PPO / GRPO** | LIBERO **98.11%** |
| **流匹配**（π₀、Flow+UNet 速度场） | **RLT：冻住 VLA + 外挂 actor-critic** | π₀ 走 SFT + RLT |

综述里另有一类「Generative VLA：在 sequence-level 上整条轨迹优化」，
但工程最成熟的实现选了绕过——**这本身是个信号**。

> 📌 **这是弃用 Flow+Qwen 那条线的第三条理由。** 前两条：
> CPU strict 只有 75.5%（`docs/08` 的 TurboVLA 是 94.75%）；
> 域内后训练在 CPU 侧 −23.4pp 判负且机理未知（`docs/09 §6.6`）。

⚫ **未查**：sim-to-real / sim 内跨域迁移的已知坑（调研第 4 问没做完）。

### 4.2 ★★ 真正的卡点是 GPU 侧奖励，不是策略头（2026-08-09 实测）

我此前把在线 RL 拆成三块（随机策略头 / RLinf 模型适配器 / MJWarp 环境后端），
**奖励根本不在里面**。量了一下才发现它才是关键路径上的那一项。

在线 RL 每个 env step 都要奖励。若奖励只能由 CPU MuJoCo 的 `_check_success` 给出，
384 路 GPU rollout 就会被 CPU 判定卡住 —— **MJWarp 的吞吐优势正好被吃掉**。
所以问题是：`warp_libero_reward.resolve_libero_goal` 能覆盖多少任务？

**逐任务实测（40 个任务全跑，`results/gpu_reward_coverage/`）：**

| 套件 | GPU 奖励可用 | 缺什么 |
|---|---:|---|
| `libero_spatial` | **10/10** | — （全是 `on`，唯一已实现的谓词） |
| `libero_object` | **0/10** | 全部要 `in`（物体进 `basket_1_contain_region`） |
| `libero_goal` | 2/10 | 4 个 region 目标**不是 body 直接抛错**；`open` / `turnon` 未实现 |
| `libero_10` | 1/10 | `in` + `close` 的组合目标 |
| **合计** | **13/40 = 32.5%** | |

缺失谓词出现次数：**`in` × 20**、`close` × 2、`open` × 1、`turnon` × 1；
另有 **8 个任务直接抛 `no body for object '..._region'`** —— 目标是**区域**（site/geom），
而现在的解析只在 body 里找。

> ★★ **这解释了一件此前没意识到的事：我们整个域差调查都活在 `libero_spatial` 上，
> 而 spatial 恰好是 GPU 奖励唯一全覆盖的套件。**
> 不是巧合 —— `§5` 那个「无条件构造 reward_fn」的耦合把我们逼到了那里。
> 「spatial 好看、object 崩」这个反复出现的形态，与这个结构性偏置是同一件事。
> 📌 与 `CLAUDE.md §1` 同形：**在一个非代表性的工况上测量，然后把结论用到别处。**

**工作量是可控的，且有明确优先级：**

| 要实现 | 覆盖增量 | 难度 |
|---|---|---|
| **区域目标解析成 site/geom**（不只 body） | 解锁 8 个抛错任务，且是 `in` 的前提 | 低（查表改成先 body 后 site/geom） |
| **`in(A, B_region)`** = A 的质心落在 B 的 AABB 内 | **最大单项**，20 处 | 低（批量张量比较，与现有 `on` 同构） |
| `open`/`close`/`turnon` | 4 处 | 低（铰接关节 qpos 阈值，MJWarp 上直接可读） |

三项都在 MJWarp 的批量状态上可算，**不需要 CPU MuJoCo**。

⚠️ **但覆盖率不等于正确性。** 现有 `on` 是**几何近似**（xy 容差 + z 区间），
不是 LIBERO 的官方判定。上线前必须做一次**与 CPU `_check_success` 的逐 episode 一致性检验**
（同一批 rollout，两边判定的混淆矩阵），否则就是在训练一个**近似目标**而自以为在训真目标。
这正是 `docs/09` 那条老教训的形状：**判据本身没验过，后面所有结论都悬空。**

### 4.3 ★★ 三项做完：40/40 覆盖，与 `_check_success` 4163/4163 逐帧一致

`pipeline/scripts/warp_libero_reward.py`，证据在 `results/gpu_reward_coverage/`。

| | 改之前 | 改之后 |
|---|---:|---:|
| 覆盖（40 个任务能否算出奖励） | 13/40 = 32.5% | **40/40 = 100%** |
| 与 `_check_success` 一致率 | 0.9832 | **1.0000** |
| 误报 FP（我们说成功、它说没有） | 58 | **0** |
| **漏报 FN** | **7** | **0** |

判据规模：**4163 帧**，四套 40 个任务，每任务 3 条官方演示、每 5 帧取一次。

#### 语义全部取自 LIBERO，没有一个阈值是我调出来的

| 谓词 | LIBERO 的定义 | 复现方式 |
|---|---|---|
| `in(A, 区域)` | `区域.check_contact(A) and 区域.check_contain(A)`，而 site 的 `check_contact` **硬编码返回 True**（"site 没有动力学"） | **精确**：退化成纯几何的 `in_box` |
| `on(A, 区域)` | `under(...) and 接触(区域的父对象, A)` | **精确** |
| `on(A, B)` | `B_z <= A_z and 接触(A,B) and \|dxy\| < 0.03` | **精确** |
| `open/close/turnon` | 区域 site 的关节 qpos 落在**各对象类各自的**区间 | **精确**（阈值从 LIBERO 反解） |

★ **铰接阈值是【探测】出来的，不是抄的。** 各类的比较方向互相矛盾 ——
`Microwave.is_open` 是 `qpos < max(开区间)` 且区间为负，`ShortCabinet.is_open` 是
`qpos > min(开区间)` 且为正。手抄一张表就是在等一个符号错误。做法是在关节范围上
扫描 LIBERO 自己的 `is_open`/`is_close`/`turn_on`，二分出边界，并**断言接受集是单一连续区间**
（不是就报错，而不是硬压成区间）。这样 LIBERO 的代码是唯一真源，它改了我们自动跟随。

#### ★★ 一致性检验抓到的两个缺陷（这才是做它的理由）

第一轮 0.9832，不一致**全部**落在 `on` 上：

**① 58 个误报 = 接触判定根本没做。** 已实现：从 mjwarp 的 `nacon` / `contact.geom` /
`contact.worldid` 读活跃接触，按 robosuite 的**对称成员测试**判定。
⚠️ 这里有个坑：`ncollision` 是宽相位对数、比 `nacon` 大，按它切片会混进上一步的陈旧条目，
表现为**间歇性的幻影接触**。

**② 7 个漏报 —— 这半边才是有信息的那一半。**
`libero_goal` t6「把奶油奶酪放进碗里」**6 次成功一次都没认出来（TP=0）**。
根因：代码里有一个 `dz <= 0.02` 的**上界，而 LIBERO 根本没有这个条件**
（它只要求 `B_z <= A_z`）。那个上界大概是当年用来顶替缺失的接触判定的。
奶酪在碗里，中心比碗体原点高 **40.2mm**，直接出局。

> 📌 **判据教训：一个谓词可以在 40/40 个任务上"支持"，同时在其中 1 个上是【错的谓词】，
> 而任何自洽的单测都发现不了 —— 只有与打分器比对才行。**
> 而且两类错误的代价不对称：**误报**是奖励可以被刷（悬停就给分），
> **漏报**是那个任务**根本学不会**。t6 是后者。
>
> 📌 这也是 §6b「声明了却没人读」判据的镜像：`success_z_max` 是**读了、但语义是发明的**。
> 已从 `warp_libero_reward` 和 `warp_ppo` 的 CLI 一并删除 —— 留一个不该存在的旋钮，
> 比删掉更危险。

#### 后端也验了：MJWarp 的 site 位姿与接触与 CPU 一致

谓词一致性是在 CPU MuJoCo 状态上测的，**不能说明 MJWarp 会给出同样的 site 帧和接触表** ——
MJWarp 跑自己的宽相位/窄相位，而 `on` 是以接触为门的。所以 `--mode backend` 把同一批
qpos 推进两个引擎，比**状态**也比**判决**：

| 任务 | `site_xpos` 最大差 | `site_xmat` 最大差 | 判决一致 |
|---|---|---|---|
| `libero_object` t0（`in`） | 1.83e-07 | 3.67e-07 | 8/8 |
| `libero_goal` t6（`on`，走接触） | 1.40e-07 | 2.74e-07 | 7/7 |
| `libero_spatial` t0（`on`） | 1.42e-07 | 2.85e-07 | 7/7 |
| `libero_10` t3（`close`+`in`） | 2.41e-07 | 3.50e-07 | 18/18 |
| `libero_goal` t0（`open`） | 2.19e-07 | 2.58e-07 | 10/10 |

#### ★ 分布外也测了：8000 个扰动状态，仍然 1.0000

演示回放只采到**专家流形**。RL 早期策略会把物体放到演示从不经过的地方——悬空、翻倒、
卡进抽屉、与桌面互相穿透——**而那正是几何谓词和接触谓词可能分道扬镳的地方**。

| 状态来源 | 样本 | 正样本 | 一致率 | FP / FN |
|---|---:|---:|---:|---:|
| 官方演示回放 | 4,163 | 有 | **1.0000** | 0 / 0 |
| **扰动（`--mode stress`）** | **8,000** | **充足** | **1.0000** | **0 / 0** |
| 随机动作 rollout（`--mode random`） | 4,800 | **0** | 1.0000 | 0 / 0 |

扰动的采样是**瞄着判定边界设计的**：一半样本把目标物放在目标点 ±6cm（分歧只有一个阈值宽），
一半散到 ±35cm；朝向取任意四元数；铰接关节扫过接受区间内外；30% 的样本还把机械臂
关节整个打乱。单任务正样本最多到 **77/200**，`libero_10` t9（`close`+`in`）也有 77。

> ⚠️ **随机动作那一行信息量最低，不要当成第三个独立证据。**
> 随机动作**从不成功**（40 个任务 TP 全为 0），所以它只走到「两边都说失败」那一角，
> **对漏报一无所知**。它能证明的只有「不会凭空误报」。
> 📌 这正是单测里那条 `_assert_both_outcomes` 断言防的东西 ——
> **一个只有单一结局的样本集，一致率 1.0000 是平凡的。** 报的时候必须把正样本数一起报。

#### 边界

- ⚫ 扰动是**运动学**的：`mj_forward` 之后直接判定，没有让它稳定下来。真实 rollout 里
  物体是在**动力学**演化中经过这些位形的，接触集可能不同（虽然两边读的是同一份 `MjData`，
  所以这不影响两边**是否一致**，只影响样本代表性）。
- ⚫ `turnoff` 已实现但 40 个任务里**一次都没出现**，因此从未被任何一批数据检验过。
- ⚫ 后端检验是 **1 world**。384 world 下 mjwarp 的接触缓冲行为（`nacon` 溢出）
  没测；`contact_pairs()` 在溢出时**抛异常而不是静默截断**——截断会低报接触，
  正好是造成漏报的方向。
- ⚫ 复跑命令：
  ```bash
  python pipeline/scripts/measure_gpu_reward_coverage.py
  python pipeline/scripts/check_reward_agreement.py --demos 3 --stride 5 -v
  python pipeline/scripts/check_reward_agreement.py --mode backend \
         --suites libero_goal --task_id 6            # 需要 GPU
  ```

### 4.4 ★ RLinf 已实装，模型适配器【真集成】通过（2026-08-10）

装在 LXC 的 `flowmatch-qwen`（清华镜像 40 秒；本机链路同样的包要 22 分钟以上 ——
**慢链路上换镜像比等便宜**）。

**保护钉版的做法**：先 `pip freeze` 存快照 → `--dry-run` 看清会动什么 → 装 → 复验。
结果 **numpy 1.26.4 / mujoco 3.9.0 / mujoco-warp 3.10.0.2 / torch 2.5.1+cu121 /
transformers 4.57.1 全部未变，且没有任何原有包被改动**（freeze 前后 diff 无删除行）。
⚠️ 新装 `protobuf 7.35.1` 是本次唯一有风险的一项（protobuf 坑过我们）。
`flowmatch-qwen` **本来没装 protobuf**，TensorFlow 在 `openvla-oft` / `tvla-train`
两个 env 里，所以是纯新增不是升级；装完复跑了整条评估链路的导入，正常。

| 验证 | 结果 |
|---|---|
| `test_rlinf_integration.py`（**装了 RLinf 才跑**） | **5/5** |
| 我们全部测试（含奖励谓词/随机头/适配器） | **46/46** |
| 评估链路导入（`warp_vec_env` / `flow_mjwarp_frozen_eval` / `TurboVLAPolicy`） | OK |

集成测试的第一条断言是 **`_HAVE_RLINF is True`** —— 适配器在 RLinf 缺席时会回落到一个
同形状的替身基类，那个回落**恰好也是契约漂移不被发现的方式**：所有测试都会继续对着
我们自己那份接口通过。所以必须先断言"绑的是真基类"。

**注册走公开 API**：`register_model("turbovla", build_from_cfg, category="embodied")`
—— RLinf 在运行时把 `cfg.model_type == "turbovla"` 解析到我们的构造器，**不用 fork**。

### 4.5 ★ 训练循环已跑通（rc=0），但没有学习信号（2026-08-10）

最小规模（4 env / 24 步 / micro_batch 1，GRPO）跑完一个完整 step：
rollout → advantage → actor 更新。`num_trajectories=4`、`generate_rollouts=12.2s`、
`actor/run_training=1.465s`。证据在 `results/rlinf_trainer_20260810/`。

⚠️ **两个必须一起报的问题：**

1. **`advantages` 与 `grad_norm` 全为 0。** 24 步里没有任何 LIBERO 任务能成功，
   GRPO 一组内两条轨迹回报相同 → advantage 恒 0 → 梯度 0。冒烟配置下这是预期，
   但**「跑通」只证明管道连通，没证明能学**。
2. **`actor/approx_kl = 26.775`，而参数没变过。** 理应 ratio≈1、approx_kl≈0；
   实测 `ratio=0.958`、`clipped_ratio=0.984`。我们的独立端到端测过
   `max|Δlogprob| = 0`，所以差异是**在 RLinf 的路径里产生的** ——
   候选：FSDP 分片/精度、`sync_model_from_actor` 的权重同步、采样温度。
   → **已查到病因的类别，见 §4.6。**

**沿路撞到并解决的四条契约**（都只有实跑才会露）：

| 契约 | 症状 | 处理 |
|---|---|---|
| 注册只在 driver 生效 | `get_model` 返回 None → `'NoneType' has no attribute 'eval'` | `sitecustomize.py`，对所有 Ray worker 生效，不改 RLinf |
| FSDP 扁平参数 dtype 必须一致 | 拒绝 bf16 主干 + fp32 critic | 全部跟随主干 dtype；**分布数学仍在 fp32** |
| FSDP `requires_grad` 必须一致 | 评估策略冻了一部分参数 | `use_orig_params: True`，保留原有冻结意图 |
| **`forward_inputs` 只能装张量** | `_split_policy_output` 对每个值 `torch.split` | 指令按 UTF-8 编成张量传输、解回字符串再走原路径；`samples` 摊平 |
| **聚合的所有权在 RLinf** | 三种 `logprob_type` 都自己 reshape+聚合 | `act(reduce=False)` 交逐元素张量 |
| GRPO 分组 | 每 rank 的 env 数须 ≥ `group_size` | 2 env/2 卡 → 4 env |

### 4.6 `approx_kl≈17~27` 仍未查清；两个假设都已证伪（2026-08-10）

**假设一：bf16 主干的数值抖动。❌ 证伪。**
同输入两次前向，均值差 **0.000e+00**（逐位相同），fp32 同样。前向是确定性的。

> ⚠️ 第一版的敏感度扫描是**退化的**：因为 `m1 == m2`，四种 σ 全打印 0，什么也没证明。
> **样本集只有单一结局时，任何一致性数字都是平凡的** ——
> 与 §4.3「随机动作 rollout 正样本为 0」同一个陷阱，我当天踩了两次。

**注入扰动后的真实敏感度**（`pipeline/scripts/probe_logprob_sensitivity.py`，σ=0.202）：

| Δμ（pre-tanh 单位） | 逐元素 \|Δlogprob\|（= approx_kl 口径） |
|---:|---:|
| 1e-3 | 0.003 |
| 1e-2 | 0.031 |
| 1e-1 | 0.340 |
| 1.0 | 11.666 |

**假设二：更新遍拿到的不是 rollout 那一对样本。❌ 也证伪。**
我一度据上表下过这个裁决——「要做出 26.8 需要 Δμ≈2，而均值只在 ±2 量级，
所以必然是错配」。加了行指纹探针（`TURBOVLA_ALIGNMENT_PROBE=1`，随机投影，
rollout 侧打、更新遍重算）之后：

```
obs rel=3.1e-05 ~ 2.2e-03   (|指纹| 5.7e+02 ~ 1.6e+03)
act rel=1.5e-04 ~ 1.8e-02   (|指纹| 2.8e+00 ~ 2.2e+01)
```

**相对差 1e-4~2e-2，即同一行数据、只差 bf16 舍入。样本对是对齐的。**

> 📌 **而且我第一版探针自己就犯了同一个错**：用一个拍脑袋的绝对容差
> （`|d| > 1e-6·|fp|`）判「mismatch=1」，而 30 万元素随机投影指纹的量级是 ~1e3，
> `|d|~1` 只是 **0.1%**。**没有本底的阈值不是判据。** 改成报相对量之后结论直接反转。

⚫ **所以病因仍然未知**，只是范围又缩了一圈：不是数值抖动、不是样本错配、
不是 padding（`approx_kl` 本身过了 `loss_mask`）。
**剩下最可疑的一条**：`logprob_type: token_level` 下 RLinf 期望的是**逐 env-step**
的 logprob，而我们交的是**逐 policy-call（chunk）**的；24 步 / chunk 12 = 每 episode
只有 2 次策略调用，两种口径的元素数不同却都能 reshape 通过。**未验证。**

⚠️ **在这条查清之前不要开真训练**：本轮 advantage 恒 0 所以 ratio 错了也不伤，
一旦有奖励信号就会在错误的重要性权重上更新。

📌 判据教训：`approx_kl` 这种「应该接近 0 的量」是**免费的不变量探针** ——
参数没变时 ratio 必须为 1。它一开始就在指标表里，我差点当噪声放过去。

⚫ **仍未验证**：PPO/GRPO 能不能**收敛**。跑通的是循环，不是学习。

---

## 5. 拆掉一个人为限制：四套现在都能在闭环里评估

`flow_mjwarp_frozen_eval.py` 曾**无条件**构造 `make_libero_reward_fn`，
而后者只实现 **一个** LIBERO 目标谓词（`on`，3 项，两端都须解析成 body）：

- `libero_object` 10/10 是 `In` → **整套跑不了**
- `libero_goal` 多数目标是**区域**（`flat_stove_1_cook_region`）→ `KeyError: no body`

**但这个 reward 与报出来的成功率毫无关系。** 代码自己的注释写着
*"LIBERO's CPU checker remains the only source of reported success"*，
且 `reward_fn` 全文件只被传给 `WarpVecEnv`，而后者签名是 `Optional[...] = None`、
默认 no-op。已改为优雅降级并大声说明。

> **一行与判定无关的耦合，把三套 suite 挡在门外，制造了「域差」这个以偏概全的结论。**

### 5.1 解锁后首测：域差在 `libero_object` 上是【反的】

| 套件 task0 | CPU 官方 | MJWarp L4@384 | 域差 |
|---|---:|---:|---:|
| `libero_spatial` | 90% | 43.3% | **−46.7pp** |
| **`libero_object`** | 54% | **60.7%** | **+6.7pp** |

**渲染差异最大的套件（MAE 41.8）域差为正。**
→ `docs/09` 中关于「域差」的全部结论**只在 `libero_spatial` 上成立**。

⚠️ 但按 §1 的铁律，**这两个数本身都是反方向评估**，只能当诊断，
不能当对基模或管线的判断。

---

## 6. TurboVLA 接进 MJWarp 闭环（适配器已就位）

评估器只通过很小的面接触策略（`encode_observation` / `action_chunk` + 六个属性），
所以用 `pipeline/scripts/mjwarp_turbovla_policy.py`（158 行）适配，
**不用 fork 那 1387 行**。`--policy turbovla` 为纯追加分支：
Flow 路径去掉缩进后与备份**逐字节相同**。

**三处语义差异做成显式报错而非吸收**（都属于「策略照跑、动作看着合理、
每个 episode 失败」那一类）：

1. `latent`（配对噪声）是流匹配特有 → **构造时**拒绝 `paired_episode`，
   而不是等到第一个控制步才炸；
2. chunk 12 vs 16/8 → 如实暴露，让评估器自己的断言去响；
3. 图像 `float (N,3,H,W) [0,1]` vs `uint8 (N,H,W,3)` → 显式转换 + 连续性断言；
   **`--turbovla_image_transform` 与 `--image_transform` 分开**——两边词表不同
   （`hflip/vflip/rot180/identity` vs `libero_rot180/mjwarp_hflip/none`），
   共用一个 flag 会让 `none` 在一侧静默错义。

9 条结构测试全过，其中两条是补上的：**第一版桩把 `nn.Module` 直接挂在 `.policy`，
而真实的 `TurboVLAPolicy` 是普通包装类、网络在 `.model`**——桩不像被替身的东西，
测试就是装饰品。该 bug 只在真机上以
`'TurboVLAPolicy' object has no attribute 'parameters'` 暴露。

### 6.1 ⚫ 一个未解释的差异：梯子 166 vs 直调 155（同 seed）

补丁后的回归检查：**梯子路径 seed=1 → 166/384**，正落在 k=10 基线均值 166.4 上，
证明补丁没碰坏 Flow 路径。但**直调评估脚本、同 seed=1 → 155**，差 11 个成功。
唯一可见差别是梯子多传 `--expected_collision_sha256`，而那不该改变行为。**未查清。**

→ **那三跑（154 / 155 / 160）作废，不可与基线比。**
📌 判据：**换调用方式就等于换了一次实验，必须重新对齐基线。**

---

## 7. MJWarp 语料 → RLDS（转换器完成并验收）

**为什么要转**：TurboVLA 与 OpenVLA-OFT 的训练路径**都只吃 RLDS**。
（我们自研的 `pipeline/prismatic_patches/torch_libero.py` 是给 OpenVLA-OFT 的 parquet
替代路线，但它的接线 patch 从未在本机应用过，且其文件头自己写着
「selecting this loader **changes the training dataset** and therefore defines a
separate experimental variant」。）

**选 TurboVLA 而非 OpenVLA-OFT** 的三条理由：0.2B vs 7B，域内后训练要迭代多次，
**迭代成本差约 35×**；转换器写一次**两个模型都能用**；TurboVLA 的 MJWarp 闭环
评估已经通了（§6）。
> ⚠️ 反对意见留档：RLinf 那个 98.11% 是在 **OpenVLA-OFT** 上做的，
> 要直接对标的话用它更可比。这一条足以推翻上述选择，取决于要迭代速度还是可对标性。

### 7.1 基于官方已验证工具，而不是从零写

派生自 [`moojink/rlds_dataset_builder`](https://github.com/moojink/rlds_dataset_builder)
（MIT，commit `6174b0b`）。**`conversion_utils.py`（225 行）原样使用未改一字**，
`FeaturesDict` 与 RLDS 发射逻辑保留官方结构，**只换 `_parse_example` 的数据源**。

三处刻意偏离，每一处照抄都会**静默**毁掉数据集，全部写进文档字符串并加断言：

| # | 偏离 | 若照抄 |
|---|---|---|
| 1 | **不做 180° 旋转** | 官方对 HDF5 做 `[::-1,::-1]`；我们的 parquet 已是 policy-facing，再转一次 → 策略照跑、动作看着合理、**每个 episode 失败** |
| 2 | **不发 `joint_state`** | 我们没有这个量，TurboVLA 也不读。**填零是静默撒谎**，故从 FeaturesDict 删除，要用的人硬报错 |
| 3 | **指令走 `tasks.jsonl`** | 官方从文件名解析；index 查不到 → `KeyError`，绝不发空字符串 |

另加一条官方没有的检查：**episode 内 `frame_index` 必须严格递增**——
两份语料 `episode_index` 重叠被拼成一个 episode 时当场报错（`docs/09 §6.5` 踩过）。

### 7.2 验收（三道，全过）

| 检查 | 结果 |
|---|---|
| 冒烟：3 episode + **朝向断言** | 输出 **== parquet 字节**、**≠ 旋转 180°** ✅ |
| 字段：走 TurboVLA 的真实读法 | `observation.{image,wrist_image,state}` / `action` / `language_instruction` 形状全对，`joint_state` 确认缺席 ✅ |
| **全量步数** | RLDS **1690 ep / 273,062 步** vs parquet **273,062 行**，**差 0** ✅ |

产物 9.8 GB / 128 shard。工具与三个验收脚本见 `pipeline/rlds_builder/`。

### 7.3 三个卡点，都靠"先查再动"解决

1. **TF 环境缺 pyarrow** —— 按既有教训先全机搜：`openvla-oft` 环境本就有官方钉版
   tf 2.15.0 + tfds 4.9.3，只补 `pyarrow==15.0.2`（15.x 是最后一条对 numpy 1.x
   编译的线），装后 numpy 仍 1.26.4。
2. **tfds 找不到数据集名** —— 官方是 `cd <dataset_dir>` + `tfds build` 靠目录发现，
   读 README 才改对。
3. **卡在连 `googleapis.com` 每次 61 秒** —— 去 tfds 源码找到 `_is_gcs_disabled`
   这个**模块级标志（无对应环境变量）**，在 builder 里关掉。

> ⚠️ **这一步不需要 GPU。** 渲染早在上游 `build_mjwarp_demo_dataset.py` 完成；
> 这里纯粹是解 PNG → 编 JPEG → 写 TFRecord。官方 README 也要求关 GPU。
>
> ⚠️ **当前 RLDS 不含域随机化。** DR 必须在**渲染时**注入，要上 DR 得回到上游用
> MJWarp 重渲染 273K 帧（要 GPU）再转一次。先拿不带 DR 的基线是刻意的——
> 否则 DR 的增益没有参照系。

---

## 8. 未验证 / 待办

- ⚫ §6.1 的梯子 vs 直调差异未查清
- ⚫ sim-to-real / 跨域迁移的已知坑未调研
- ⚫ 「继续自建 `WarpVecEnv` vs 迁到 mjlab」未决策
- ⚫ §1.2 的规范冲突（CPU strict 是准入门还是迁移测试）待拍板
- ⚫ **按 §1 的铁律，正确的下一步是先在 MJWarp 域内后训练，再评估** —— 尚未开始
