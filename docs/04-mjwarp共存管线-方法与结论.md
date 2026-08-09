# MuJoCo + MJWarp 共存管线：方法、门禁与实测结论

> 本文由 2026-07-05 → 07-27 的完整集成过程蒸馏而成，**只保留方法、契约、门禁定义、
> 实测数字和否定结论**。原始迭代日志（含时间线、进程状态、服务器坐标）不进入本仓库。
>
> 全文遵守一条原则：**「能跑得快」不等于「学会了」，「成功率低」也不能单独推翻物理管线**。
> 三层结论必须分开陈述，不得互相冒充。

---

## 1. 中心目标与角色边界

项目中心是验证并交付一条**可公开复用的 MuJoCo + MJWarp 共存 GPU 管线**。

| 组件 | 职责 | 明确不做的事 |
|---|---|---|
| **MuJoCo / CPU LIBERO** | 从 BDDL/XML/资产编译 `MjModel`；提供官方 initial states 与 demonstrations；作为数值金标准；在 episode 终态执行官方 `_check_success` | **不参与正式训练 rollout 的逐步物理推进**；不应成为并行训练瓶颈 |
| **MJWarp / GPU** | 复制 N 个 world；`step1 → Jacobian/质量矩阵/OSC → ctrl → step2`；每个物理子步闭环控制；双相机 CUDA ray tracing；生成 proprio / staged reward / done；局部 reset；形成 rollout | **不定义 LIBERO 任务语义；不替代最终官方成功判定** |
| **PyTorch / CUDA** | 策略的图像+文本+proprio 条件推理；Flow 数值积分；离线 flow matching 损失；在线 critic / logstd / policy 更新与反向传播 | 离线训练阶段**不验证**物理管线 |

**这条分工是有意的共存设计，不是性能缺陷。** 它可以叫「GPU 化的训练 rollout 管线」——
物理、渲染、策略、训练主循环都在 GPU 批量执行；但模型编译、任务装配和最终语义裁决
刻意保留在 CPU MuJoCo/LIBERO。

### 1.1 数据流

```text
LIBERO BDDL / assets / initial states
            |
            v
CPU MuJoCo 编译 MjModel，并提供语义与金标准
            |
            v
MJWarp 将同一模型复制为 N 个 GPU worlds
            |
            +--> agentview + wrist CUDA 图像
            +--> 8D proprio
                         |
                         v
               Flow 策略 / PyTorch CUDA
               预测 16 x 7 动作序列
                         |
                    执行前 8 步
                         v
MJWarp split step + torque OSC，每个控制步 25 个物理子步
            |
            +--> GPU reward / done / 局部 reset
            +--> rollout / PPO 或其他在线学习目标
            |
            v
episode 终态按验证协议回到 CPU LIBERO _check_success
```

### 1.2 三层结论必须分开

1. **管线工程可行** — 策略动作确实进入 MJWarp，MJWarp 状态确实形成 observation / reward /
   reset / 训练样本，CUDA Graph 确实捕获，反向梯度非零。
2. **动力学与系统可用** — MJWarp 与 CPU MuJoCo 在受控短轨迹上误差有界，专家动作的官方
   成功率没有统计退化，长跑无 overflow / non-finite / 静默 eager 回退。
3. **策略学会任务** — **只能**由固定协议下的官方 LIBERO `_check_success` 成功率证明。

---

## 2. 固定实验契约

| 项目 | 正式配置 |
|---|---|
| Suite / task | `libero_spatial` / task 0 |
| 控制频率 | 20 Hz |
| MuJoCo timestep | 0.002 s |
| 每控制步物理子步 | 25 |
| 动作 | 7D OSC：末端 3D 平移、3D 旋转、1D 夹爪 |
| Flow prediction horizon | 16 |
| 每次执行 action chunk | 8 |
| 每次 policy iteration | 2 个 macro chunks |
| Flow 数值积分 | 16 steps |
| 视觉 | `agentview` + `robot0_eye_in_hand`，均 256×256 |
| proprio | 8D |
| 正式并行规模 | 384 worlds |
| 每 iteration 样本量 | 384 × 2 × 8 = **6,144 control world-steps** |
| 每 iteration 物理量 | 6,144 × 25 = **153,600 physics world-substeps** |
| episode 上限 | 220 control steps |
| 碰撞模型 | **原始 collision**（不使用 simplify） |
| MJWarp 静态预算 | `con=1024`，`jac=1600` |
| OSC matrix damping | 正式 run 用 `1e-4`；公共 runner 默认 `0.0`，改值必须重过专家门与长稳门 |
| 在线保护 | `target_kl=0.02`、`fail_on_unstable`、CUDA Graph required |

⚠️ 6,144 是**一个优化 iteration 收集的 control world-step**，不是 6,144 个独立 episode，
也不能与裸 `mjw.step` 的 physics world-step 直接比较。**单位混用是本项目最容易出的错。**

---

## 3. 门禁定义（fail-closed）

| # | 门 | 判据 | 实测值 |
|---|---|---|---|
| G1 | action-distribution | 重算 log-prob 与采样时一致 | error `0` |
| G2 | split-step CUDA Graph vs eager | `qpos`/`qvel` 差 | `1.639e-07` / `4.494e-05` |
| G3 | 跨引擎保真（CPU MuJoCo vs MJWarp，原始碰撞、相同 PD 非零控制序列、100 steps） | `max\|qpos diff\|` / `max\|qvel diff\|` | **`1.00e-05` / `8.41e-05`**，determinism PASS |
| G4 | CPU LIBERO 专家语义 | 5 条官方 demo × 8 worlds 回放，终态交 `_check_success` | `40/40` |
| G5 | 预算稳定性 | ≥512 worlds × 220 steps，`ncon`/`nefc` overflow 与 non-finite 计数 | 均为 `0` |
| G6 | resume 一致性 | checkpoint 内 collision contract SHA256 不一致即拒绝恢复 | 已实现 |

其中 G3 使用**原始碰撞模型**。简化包围盒模型漂移更大，只用于训练提速，
**不得用于最终 fidelity 结论**。

### 3.1 版本要求（有实测根因，不是保守估计）

```
Python      >= 3.10
mujoco-warp >= 3.10.0.2, < 4     # 必须用官方 PyPI 包
```

根因：原先通过 `PYTHONPATH` 使用官方仓库 2026-06-17 commit `f2203cb`。
在「原始碰撞 500 worlds、全部 50 init states、220 control steps、随机持久 PD 目标」
压力下：

| 版本 | 结果 |
|---|---|
| 旧 checkout `f2203cb` | **step 7 出现 non-finite world**（另一台机器复现为 step 19，2/500 worlds）——同一失败模式 |
| 官方 PyPI `mujoco-warp==3.10.0.2` | **220/220 全程零异常**，渲染 API 兼容 |

依赖核验：官方包只要求 `mujoco>=3.9.0` → **不会**强升 mujoco、不撞 robosuite 1.4.1 的
`mj_fullM` 签名坑。**没有对旧源码打本地物理补丁。**

### 3.2 官方 MJWarp 当前已知限制

PGS / noslip、PLUGIN actuator/sensor、IMPLICITFAST midpoint 等不支持或不完整。
**每个新 MJCF 必须自己通过 G3/G5，不能把 LIBERO task 0 的结果外推为任意模型兼容。**

---

## 4. 控制器：torque OSC

`WarpTorqueOSC` 保留 LIBERO 原模型的 **7 个 arm torque motor + 2 个 gripper position
servo**，每个物理子步重算 Jacobian、质量矩阵、操作空间控制量和 `ctrl`。

批量 Jacobian 直接用官方 `mujoco_warp.jac`（早期「MJWarp 没有批量 Jacobian API」的判断
是错的）。与 CPU MuJoCo Jacobian 只读金标准对照：**最大差 `2.384e-07`**。

### 4.1 ⚠️ 硬规则：禁止批量覆盖 actuator 类型

一次正式 run（见 §5 的 v4）因为 helper 把模型内**所有** actuator 统一写成 arm 的 `kp/kv`
而整轮作废：LIBERO 原模型的 7 个 arm actuator 是 torque motor，但**两个 gripper
actuator 已经是 `kp=1000` 的 position servo**；v4 把夹爪刚度降成 `kp=100`，改变了
LIBERO 原有的抓取控制语义。

修复后 helper 默认**只转换尚非 position servo 的 actuator**，保留模型已有 servo 的
gain/bias。这条已列为机器人资产验收的红线（禁止在 URDF→MJCF 转换中丢失 actuator gain/bias）。

---

## 5. staged reward 与四轮正式 run 的实测记录

### 5.1 staged reward 设计

1. 从 MJWarp batched `qpos`/`qvel`/body-xpos 计算 reach、双指 proximity/closure、lift、
   transport、release、place；**训练时不调用 CPU MuJoCo step 或 LIBERO env**。
2. 奖励使用**势函数增量**，不按每步重复发正的状态奖励——防止悬停刷分。
3. 每个 world 独立 latch grasp/lift/transport 阶段；放下后保留早期阶段价值，
   placed potential 高于 hover potential。
4. 几何门缩到 `xy < 0.03 m` + 窄 z 区间，且要求该 world 已运输并释放夹爪。
   **它仍不是接触判定，最终数字只能来自 CPU LIBERO。**
5. base height、前一势函数、三个阶段 latch、持久位置目标全部进入原子 checkpoint；
   局部 reset 只重置对应 world。

官方示范状态写入 1 个 MJWarp world 后自动依次触发：
**grasp @ step 43 → lift @ 54 → transport @ 66 → released placement @ 92**；
placed potential `12.86` > transport/hover `10.00`/`6.17`。该结果已在两台不同 GPU 上
逐位复现。

### 5.2 四轮 run：三轮作废，全部留档

| run | 配置 | 结果 | 判定 |
|---|---|---|---|
| v1 | `con=64/jac=128`，简化预算 | iter 2–5 出现 **35 次 `nefc` overflow**，需求最高 183 | **作废**，成功率不采信 |
| v2 | `con=128/jac=256` | 10-iter 压力 smoke 零 overflow，但正式 run 在 iter 10/17 仍要求 `njmax=267/261`；`init_logstd=0` + 动作映射到整个关节范围导致 return 从 −26 恶化到 −55 | **作废** |
| v3 | 1024 worlds、`delta_scale=0.05`、`logstd=-1.0`、`con=128/jac=512`、简化碰撞 | 零 overflow，9k–11k env-steps/s；但最近 1000 episode 几何成功仅 0.0%–1.2%，累计 0.26%。**CPU 官方验证 `best@iter143 = 0/50`、`latest@iter574 = 0/50`** | **只证明能长跑，不证明学会**。其几何 `on` 判定把目标完整 footprint 当横向容差，明显宽于 LIBERO 的 3 cm 条件 → 几何假阳性 |
| v4 | 512 worlds、官方 3.10.0.2、原始碰撞、`con=1024/jac=1600`、staged reward、`fail_on_unstable` | iter 100 第 1 个 rollout step 检出 1 个 non-finite world 自动退出；iter 0–99 的 grasp/lift/transport milestone 全为 0 | **作废**，根因是 §4.1 的夹爪 servo 被误覆盖。**它不能单独证明 PPO 在正确控制配置下不可学习** |

**教训（已写入验收标准）**：静态或短 smoke **不能**代表训练后期的激进行为。正式 runner
现带日志 watchdog，首次发现 `ncon`/`nefc` overflow 自动终止。

---

## 6. 离线策略与 frozen 对照的实测结果

离线 Flow-Qwen 训练**只读取示范数据，不运行 MuJoCo 或 MJWarp**，因此它本身
**不是** MJWarp 管线验证；它的作用是提供足够强的策略先验，避免弱 checkpoint 在在线
rollout 中几乎到不了 lift/success，导致稀疏 reward 无信号可学。

### 6.1 cp800 CPU 官方 strict 评估

在上游兼容的 **MuJoCo `3.2.3`** 环境完成四套 LIBERO、每任务 50 回合：

| suite | strict success rate |
|---|---:|
| LIBERO-Spatial | `89.4%` |
| LIBERO-Object | `88.0%` |
| LIBERO-Goal | `91.4%` |
| LIBERO-10 | `52.4%` |
| **Overall** | **`80.3%`** |

管线主任务 `libero_spatial/task0` 的 CPU 官方成功率为 **`43/50 = 86%`**。

> 旧 MuJoCo `3.9` 下 Object 的异常低分主要属于**渲染域偏移**，不能作为模型质量结论。

### 6.2 cp800 frozen MJWarp 对照

同一 cp800、原始 collision vs 黑碗 CoACD h15/v48 候选：

| 口径 | 原始 collision | h15/v48 | v48 相对原始 |
|---|---:|---:|---:|
| N=50 成功数 | `27/50` | `24/50` | `−6.0 pp` |
| N=50 allocated throughput | — | — | `0.902x` |
| N=384 成功数 | `194/384` | `198/384` | `+1.04 pp` |
| N=384 allocated throughput | — | — | `1.000x` |
| N=384 end-to-end throughput | — | — | `1.019x` |

结构化判定：

```text
checkpoint_global_promotion_pass = true
pipeline_task_promotion_pass     = false
coacd_candidate_acceptable       = false
coacd_promote_as_default         = false
```

**结论：cp800 模型本身已过 CPU 官方质量门（80.3% overall / task0 86%），
但 frozen MJWarp 闭环只有约 `194/384 ≈ 50.5%`，当前不能启动以该闭环为数据源的
有效 learning run。** 这是本项目目前最大的未解问题。

> 📌 **2026-08-08 更新：已归因，且不再是最大的未解问题。**
> 上面这段的判据「50.5% vs 86%」有效，但它当时被读成"闭环有缺陷"。
> 七级梯子把整个断崖锁定在 **L3→L4（渲染器）**，而渲染器的低保真是
> **上游明示的设计目标**（single-hit raycaster、无 PBR 材质），不是缺陷。
> 加入域内后训练后，`cp1400` 在同一任务上 **78.3% (MJWarp) vs 92.0% (CPU)**，
> 跨域差从 46.7pp 收到 **13.7pp**，且 CPU 侧无损失。
> ⚠️ **`cp800` 本身未被复测**，所以上面的数字仍然是 `cp800` 冻结态的真实值。
> 完整证据链见 [`docs/09`](09-域差归因与裁决.md)。

### 6.3 历史观测实验：原归因结论已撤回

同一 cp800、20 个固定回合：

| 观测来源 | 成功数 | 图像耗时 | end-to-end steps/s |
|---|---:|---:|---:|
| MJWarp CUDA ray tracing | `11/20` | `2.25 s` | `184.83` |
| CPU MuJoCo 图像 + MJWarp 物理 | `8/20` | `82.83 s` | `42.89` |

两种观测**配对**后：5 个 MJWarp-only success、2 个 CPU-only success。
CPU renderer 既没有恢复成功率，还把端到端速度降到 **`0.232x`**。

→ 曾据此得出「差距不是单一 renderer 替换问题」。**这条结论已于 2026-07-27 撤回**，
见下方 6.3.1。速度结论（CPU rendering 把端到端降到 `0.232x`）不受影响，仍然成立。

### 6.3.1 ⚠️ 上述归因结论已撤回：两个臂都是 FRESH

纯 CPU 复核（`audit_observation_parity.py`，10 个初态 × 20 控制步）发现：

MuJoCo 的 `mj_step` = `mj_step1` + `mj_step2`。返回后 `qpos/qvel` 是新状态，但
`xpos`/`xquat`/`site_xpos` 及一切渲染结果仍描述**积分前**的状态，要到下次
`mj_forward` 才追上。于是存在两种观测约定：

- **STALE** = `env.step()` 返回值。LIBERO 演示这么录的，官方评估这么喂策略，
  **cp800 的 86% 是在这个约定下拿到的**。
- **FRESH** = 任何 `sim.forward()` 刷新之后，**包括 `CpuMujocoFlowImages` 用的
  `set_init_state([time, qpos, qvel])` 往返**。

实测（状态零变化，`max|qpos delta| = 0.000e+00`；往返与裸 `forward()` 逐字节相同，
差值 `0`，故无状态丢失）：

| 分量 | STALE→FRESH 差 |
|---|---|
| agentview 图像 | max `35` / mean `25.6` uint8 级，变化像素 `0.10%` |
| wrist 图像 | max `48` / mean `44.9` uint8 级，变化像素 `1.95%` |
| proprio 位置 | max `1.47e-05` m |
| proprio 轴角 | max `8.70e-05` rad |

**因此 6.3 的实验是 FRESH 对 FRESH**，两边都不在 checkpoint 训练和官方评估的分布上；
它从未测过官方 STALE 分布，**不能用来排除渲染域偏移**。

两条附带结论：

1. **proprio 被干净排除**：相位误差比动作分辨率小几个数量级，不可能解释 36 个百分点。
   我们适配层解析的帧（`gripper0_grip_site` / `robot0_right_hand` /
   `gripper0_finger_joint1,2`）与 robosuite 一致。
2. **不要夸大 STALE/FRESH 本身**：变化只集中在抗锯齿边缘（0.1%–2% 像素），
   单独一项大概率不足以造成 86%→54%。它的价值是推翻了此前的排除结论，把怀疑面重新打开。

定量归因需要配对梯子实验，见 `pipeline/scripts/run_success_attribution_ladder.sh` 与 `pipeline/scripts/attribution_stats.py`。

### 6.4 吞吐参考值（RTX 3090）

| 场景 | 实测 |
|---|---:|
| bare MJWarp，原始碰撞黑碗，N=1024、100 steps、5 repeats、CUDA Graph | `206,864` world-steps/s（中位） |
| bare MJWarp，其他资产原始碰撞 | plate `364,449` / ramekin `206,072` / white_bowl `673,829` / frypan `633,198` |
| 完整在线闭环（Flow + 双相机 + torque OSC + 25 substeps），384 worlds | **≈ `983` control world-steps/s**（中位） |
| v3 简化碰撞 1024 worlds | 9k–11k env-steps/s |
| v4 原始碰撞 512 worlds 预算 smoke | 6.1k–6.6k env-steps/s |

⚠️ 不同任务的吞吐绝对值**不可跨行比较**（模型、接触数、CPU 参考都不同）。
候选的相对收益只能在**同一行**内比较。

---

## 7. CoACD 碰撞资产预处理层

CoACD 位于 MuJoCo 与 MJWarp **共用的资产预处理层**，目标是在 AABB 的速度与原生
collision 的语义之间找更好的 Pareto 点。详细参数与验证见 `02-coacd-参数与验证.md`，
全部 41 资产结果见 `03-coacd-41资产成果与停止线.md`。

```text
原始 visual mesh
  -> CoACD convex decomposition
  -> 独立候选 MJCF / 完整任务内存 runtime override
  -> MuJoCo 编译、属性审计和 CPU 官方成功裁决
  -> MJWarp GPU Graph、专家回放和吞吐测试
```

**候选一律通过 immutable artifact + runtime override 注入，从未覆盖 LIBERO 原始
MJCF / visual mesh / 引擎源码。**

### 7.1 最终否定结论

| 资产 | bare MJWarp 相对原始 | 完整管线结论 |
|---|---:|---|
| akita black bowl (h15/v48) | `1.249x` | frozen 端到端仅 **`1.019x`**，**不晋级** |
| ramekin | `1.205x` | 仅归档实验候选 |
| porcelain mug | `1.160x` | 仅归档实验候选 |
| white-yellow mug | `1.116x` | 仅归档实验候选 |
| white bowl | `1.072x` | 仅归档实验候选 |
| plate | `1.050x` | 仅归档实验候选 |
| **chefmate frypan** | **`0.896x`** | **实际变慢** |
| basket / alphabet soup / tomato sauce / desk caddy / wine bottle | — | 未通过动态门，淘汰 |

**本轮没有任何候选晋级为公开默认 collision set。LIBERO 原始 collision 继续作为默认资产。**

核心教训：**bare MJWarp 加速不必然转化为完整 Flow+MJWarp frozen 管线加速。**
凸 mesh 的单次碰撞代价可能高于 primitive box，不能仅凭 hull/面数减少就宣称提速。

### 7.2 ⚠️ 口径警告：`max_concavity` 不是 achieved concavity

CoACD 1.0.11 的公共 API **不返回**最终 achieved concavity。日志里的
`Max concavity ... exceeds ...` 是达到 hull cap 后考虑**下一次候选 merge** 时的 warning。
旧脚本据此构造的 23 点 frontier **已作废**，字段已改名为 `coacd_next_merge_concavity_warning`。

质量轴必须用**独立计算的双向 sampled surface Hausdorff**，且采样密度与 seed 必须固定；
不同密度口径（`5k+5k` vs `20k+10k`）的数值**不能合并成同一 frontier**。

### 7.3 `real_metric` 口径

`real_metric=false` 是**生成候选时**的 CoACD 参数口径；图中的 Hausdorff 是**生成后
独立测得**的几何误差。代码后来把默认改成 `real_metric=true`，但没有产生新的 41 资产
实测结果，因此现有 287 点**不能**被改写成 `real_metric=true` 数据。

---

## 8. 已知未解问题

| 问题 | 影响 | 当前状态 |
|---|---|---|
| ~~frozen MJWarp (50.5%) 与 CPU task0 (86%) 的成功率差距~~ | ~~阻止启动有效 online learning~~ | ✅ **2026-08-08 已归因**。断崖在 **L3→L4（渲染器）**；**STALE/FRESH 已证伪**（−0.10pp，且零速度代价），几何/阴影/headlight/gamma 亦全部排除。域内后训练把跨域差从 46.7pp 收到 **13.7pp**（`cp1400`，78.3% vs 92.0%，CPU 侧无损失）。残余归因为低保真渲染的**信息缺失**，非缺陷。见 [`docs/09`](09-域差归因与裁决.md) |
| `white_yellow_mug` 场景的非零 margin + CCD | 阻塞剩余资产动态验收 | 定位到 **10 个 `microwave_1_g3..g8` / `g14..g17` geom** 非零 margin，撞 MJWarp `put_model` 的 MULTICCD/NATIVECCD 显式兼容门 |
| 与队友 CoACD 曲线口径不一致 | 无法公平比较 Pareto knee | 需匹配 8 阈值、1000/1000 MCTS 预算和独立双向 Hausdorff |
| CoACD 完整管线收益不稳定 | 不能公开为默认 collision | 分支已冻结（见 `03`），后续只接收带 manifest 的外部结果做独立验收 |

### 8.1 `white_yellow_mug` blocker 的诊断结论

在四份独立内存模型上做 `mjw.put_model` 最小诊断（**未写回源 XML**）：

| runtime 变体 | `put_model` | 结论 |
|---|---|---|
| 只关闭 MULTICCD | FAIL | 转而被 NATIVECCD 的同一非零 margin 门拦截 |
| 只把 `microwave_1_g17` margin 归零 | FAIL | 随即暴露 `microwave_1_g3` 的同类错误 |
| 同时关闭 MULTICCD 与 NATIVECCD | PASS | 仅代表模型可上传，**未做任务语义对照** |
| 清零全部非零 geom/pair margin | PASS | 命中 10 个 microwave geom、0 个 pair，**未做语义对照** |

→ blocker 不是单个坏 geom，也不能用「只关 MULTICCD」草率绕过。
**「可上传 MJWarp」≠「动力学语义等价」。**

---

## 9. 公共化规则（写死在 runner 里）

公共版本**不得**写死：服务器 IP、`/root` 路径、GPU 编号、具体显卡型号、单一 task，
或假定所有机器人都是 Panda。suite / task / worlds / budgets / GPU / run path 一律由
环境变量或参数覆盖，runner 从**脚本自身位置**解析项目根目录。

- 核心奖励自动发现双指夹爪，也支持 `--eef_body` / `--finger_tip_bodies` / `--gripper_joints` 显式指定。
- 非 `on(A,B)` 或混合目标**默认 fail-fast**，禁止忽略未实现谓词后对外报完整成功。
- 不同 MJCF、机器人、任务和 GPU 都必须**重新运行 G3/G5**，不得继承本机结论。
- 交付范围**不包括**修改 MuJoCo、MJWarp、LIBERO 或 robosuite 引擎源码。
- 失败样本单独留档，不覆盖旧 run（已有 `invalid_reward_harness_*/` 先例）。

---

## 10. 相关代码

| 用途 | 文件 |
|---|---|
| CoACD 批量分解 + manifest | `pipeline/scripts/coacd_asset_pipeline.py` |
| 候选 MJCF 构造（冻结原编译质量/惯量） | `pipeline/scripts/mjcf_coacd_candidate.py` |
| visual/collision geom 审计 + 官方 viewer | `pipeline/scripts/mjcf_collision_audit.py` |
| 41 资产统一 sweep | `pipeline/scripts/coacd_all_assets_curve.py` |
| 独立双向 Hausdorff | `pipeline/scripts/coacd_surface_metrics.py` |
| 三视图 collision/visual/overlay | `pipeline/scripts/render_coacd_asset_compare.py` |
| MJWarp 批量环境 + torque OSC | `pipeline/scripts/warp_flow_observation.py`、`warp_vec_bench.py` |
| Flow + MJWarp 在线更新 | `pipeline/scripts/flow_mjwarp_ppo.py` |
| frozen 对照评估 | `pipeline/scripts/flow_mjwarp_frozen_eval.py` |
| 公共 runner | `pipeline/scripts/run_flow_mjwarp_ppo_monitored.sh` |
| 门禁回归测试（20+ 个） | `pipeline/scripts/test_*.py` |
| 资产工具依赖 | `pipeline/requirements-assets.txt` |
