# 资产与管线验收标准（v1，2026-07-27）

> **这份文档的用途**：把「什么算做完了」写死，好让 heavy 的资产 / 数采工作可以交给别人做，
> 我们只做验收和攻坚。
>
> **定标原则**：标准一开始定低了，到时候验收只会更难受。所以下面所有门槛都
> **往高了定**，并且全部 **fail-closed** —— 任一项不过即拒收，不允许「大体上没问题」。
>
> **每条门槛都标注了依据**：`[实测]` = 我们自己跑出来的数；`[目标]` = 提高后的标准，
> **当前尚未达成**，是要求交付方达到的；`[常识]` = 工程约定。

---

## 0. 通用规则（适用于所有类别）

| # | 规则 |
|---|---|
| R1 | **不改上游**。不得修改 MuJoCo、MJWarp、LIBERO、robosuite 引擎源码，不得覆盖上游原始 MJCF / mesh / 资产。所有改动通过 immutable artifact + runtime override 注入。 |
| R2 | **提交 frontier，不提交单点**。参数扫描必须给出完整测点，不得只挑一个好看的点交上来。 |
| R3 | **不许平滑**。不做拟合、插值、平滑。图里的不规则是实测结果的一部分。 |
| R4 | **口径必须单列**。不同采样密度 / 不同参数口径的数值**不得合并**成同一条 frontier。 |
| R5 | **失败必须留档**。未通过的候选、失败日志、作废实验目录一律保留，不删不改（先例：`invalid_reward_harness_*/`）。 |
| R6 | **可追溯**。每个产物带 manifest：输入/输出 SHA256、全部参数、工具版本、耗时、几何性质。 |
| R7 | **不许外推**。「LIBERO task 0 通过」不能推出「任意模型兼容」；每个新 MJCF/机器人/GPU 必须重跑保真与稳定性门。 |
| R8 | **单位必须写清**。`control world-step` / `physics world-substep` / `env-step` / `FPS` 是四种不同单位，混用视为不合格。 |
| R9 | **一页结论必须含否定结论**。只报好消息的提交直接退回。 |

---

## A. 环境资产（碰撞几何）

### A.1 几何质量

| 项 | 门槛 | 依据 |
|---|---|---|
| 指标 | **双向 sampled surface Hausdorff / bbox 对角线** | `[实测]` 已有 287 点均用此口径 |
| 采样密度 | 固定 **20k surface + 10k vertex/方向**，seed 固定 | `[实测]` 高密度口径；低密度 `5k+5k` 只能单列 |
| **晋级门（Tier S）** | **≤ 2.0%** 且 `parts ≤ 32` | `[目标]` |
| 训练可用（Tier A） | ≤ 3.0% 且 `parts ≤ 32` | `[目标]` |
| 仅归档（Tier B） | ≤ 4.0% | `[目标]` |
| 拒收 | > 4.0%，或任一动态门失败 | — |
| **几何受限资产的处理** | 达不到 Tier A 的资产**必须显式登记为「几何受限」并保留原生 collision**，**严禁**硬塞一个 4% 的候选进管线 | `[常识]` |

**⚠️ 这个门槛现在有多难 —— 实测校准（41 资产，cap=20，`[实测]`）：**

| 每资产最优 normalized Hausdorff | 达标资产数 |
|---|---|
| ≤ 1.5% | **1 / 41** |
| ≤ 2.0% | **5 / 41** |
| ≤ 3.0% | 13 / 41 |
| ≤ 4.0% | 24 / 41 |
| ≤ 5.0% | 28 / 41 |

分布：min `1.18%`（simple_rack）· median `3.83%` · max `24.38%`（tomato_sauce）。
**且 88/287 = 30.7% 的测点撞上了 20-hull cap**，说明当前分布被 cap 人为压住了。

→ **M2 的第一件事就是把 cap 从 20 放宽到 32 并重测这张表**，确认 Tier S 在
`parts ≤ 32` 下的实际达标率。**不许拍脑袋，必须重测。** 如果重测后 ≤2.0% 的资产仍
不足 40%，就把 Tier S 调到实测 p40 分位，并在文档里写明调整依据。

### A.2 复杂度

| 项 | 门槛 |
|---|---|
| hull 数 | `parts ≤ 32` |
| 三角面数 | ≤ **2 ×** 该资产原生 LIBERO collision 面数 |
| 必须提交的 frontier | `parts ∈ {8, 12, 16, 20, 24, 32}` 全覆盖，每档给最优质量点 |

⚠️ **面数少 ≠ 更快**。凸 mesh 的单次碰撞代价可能高于 primitive box。
**严禁仅凭 hull/面数减少就宣称提速**（`docs/04 §7.1` 有 frypan `0.896x` 的反例）。

### A.3 任务语义（CPU LIBERO 终裁）

| 项 | 门槛 | 依据 |
|---|---|---|
| 规模 | ≥ 5 条官方 demo × ≥ 16 worlds × ≥ 5 个支撑面 Z 平移 | `[目标]`（现行 5×8） |
| 判据 | 终态交官方 `_check_success` |  |
| 门槛 | **≥ 95%**（现行实践是 `40/40 = 100%`） | `[实测]` |
| 禁止 | 忽略未实现谓词后对外报完整成功；非 `on(A,B)` 或混合目标必须 fail-fast | `[实测]` |

### A.4 数值保真

| 对照 | 门槛 | 实测参考 |
|---|---|---|
| MJWarp eager vs CUDA Graph | `qpos ≤ 1e-6`、`qvel ≤ 1e-4` | `1.639e-07` / `4.494e-05` `[实测]` |
| MJWarp vs CPU MuJoCo（原始碰撞、相同 PD 非零控制、100 steps） | `qpos ≤ 2e-5`、`qvel ≤ 2e-4` | `1.00e-05` / `8.41e-05` `[实测]` |
| 确定性 | 同 seed 重跑逐位一致 | `[实测]` PASS |

⚠️ 保真门**必须用原始碰撞模型**。简化包围盒漂移更大，只能用于训练提速，
不得用于 fidelity 结论。

### A.5 稳定性

≥ **512 worlds × 220 control steps**，随机持久 PD 目标压力下：

- `ncon` / `nefc` overflow 计数 = **0**
- non-finite world 计数 = **0**
- `cuda_graph_captured = true`，**禁止静默 eager 回退**

⚠️ **静态或短 smoke 不能代表训练后期行为**。已有教训：v2 的 10-iter 压力 smoke 零
overflow，正式 run 在 iter 10/17 仍要求 `njmax=267/261` `[实测]`。
正式 runner 必须带 watchdog，首次 overflow 自动终止。

### A.6 速度（这是晋级的硬门）

| 口径 | 门槛 | 依据 |
|---|---|---|
| bare MJWarp（N=1024，同任务同参数） | ≥ **1.00×** 原始 collision | `[实测]` |
| **完整闭环 end-to-end** | ≥ **1.10×** 原始 collision **才允许晋级默认** | `[目标]` |
| 复测协议 | 3 轮交错、100 steps、5 repeats、CUDA Graph、`con=1024/jac=1600`，取中位数 | `[实测]` |

**为什么是 1.10× 而不是 1.00×：** 黑碗 h15/v48 的 bare 是 `1.249×`，但完整 frozen
端到端只有 `1.019×`，落在噪声里 `[实测]`。**低于 1.10× 的收益不足以覆盖引入一套新
资产的维护和风险成本。**

⚠️ 吞吐**只能在同一行**（同任务、同模型、同参数）相对比较，**不可跨资产相加**，
更不能由单资产收益推出「整体管线提升 X%」。

### A.7 人工三视图门

必须提交 top / oblique / side 三视图的 collision、visual、overlay 网格图。
人工检查拒收项：

- 细结构被合并成**墙状 hull**（先例：`simple_rack` 在 t≥0.10 因此被红叉 `[实测]`）
- **封闭内腔**（碗/杯的内腔被填死）
- 明显**外穿**（collision 突出于 visual 表面）
- **大裂缝 / 大缺口**

⚠️ `visual_identity_pass=true` 只说明 runtime override 没改 visual mesh，
**它不能量化 collision 与视觉表面的距离，不能替代 A.1 的 Hausdorff**。

---

## B. 并行仿真性能（新环境接入的硬门，RTX 3090 基线）

| 口径 | 门槛 | 依据 |
|---|---|---|
| bare MJWarp，单物体桌面场景，N=1024 | ≥ **200,000 world-steps/s** | `[实测]` 现有 41 资产原始 collision 实测范围 `206k – 673k`，最低点 206,072 |
| **完整闭环**（双相机 CUDA RT + 策略推理 + torque OSC + 25 substeps），N=384 | ≥ **1,000 control world-steps/s** | `[目标]` —— **当前实测中位 `983`，尚未达成**，差 1.7% |
| 新场景相对同复杂度 LIBERO 基线 | 降幅 ≤ **10%** | `[目标]` |
| CUDA Graph | `cuda_graph_captured=true` 必须为真 | `[实测]` |

**⚠️ 跨平台数字的单位陷阱**：ManiSkill3 宣称的 "30,000+ FPS" 与我们的
`control world-steps/s` **不是同一单位**。我们的 983 control world-steps/s
× 25 substeps ≈ `24.6k` physics substeps/s，且还包含双相机 ray tracing 与
策略推理。**在单位对齐之前，任何跨平台快慢结论都无效**（M1 要做这次对齐）。

---

## C. 机器人资产

| # | 门槛 | 依据 |
|---|---|---|
| C1 | URDF / MJCF **双向可编译**，关节数、自由度、命名一致 | `[常识]` |
| C2 | **🔴 严禁批量覆盖 actuator 类型**。转换工具默认**只转换尚非 position servo 的 actuator**，必须保留模型已有 servo 的 gain/bias | `[实测]` —— 一整轮正式 run（v4）因为把 LIBERO 的 `kp=1000` gripper servo 误刷成 `kp=100` 而作废 |
| C3 | 关节限位、惯量、接触参数在 URDF / MJCF / 编译后 `MjModel` **三方对齐**，差异必须显式登记 | `[常识]` |
| C4 | **MJWarp `put_model` 必须通过**。已知坑：非零 geom/pair `margin` + MULTICCD / NATIVECCD | `[实测]` —— `white_yellow_mug` 场景的 10 个 `microwave_1_g3..g8`/`g14..g17` geom 卡住整个验收 |
| C5 | 「可 `put_model`」**≠**「动力学语义等价」。任何 CCD/margin 的 workaround 必须先过 CPU 官方语义对照，且**不得直接改源 MJCF** | `[实测]` |
| C6 | 夹爪必须能被自动发现（或通过 `--eef_body` / `--finger_tip_bodies` / `--gripper_joints` 显式指定），**不得假定是 Panda** | `[实测]` |
| C7 | 新机器人必须**独立重跑 A.4 保真门与 A.5 稳定性门**，不得继承已有结论 | R7 |

---

## D. 数据采集管线

| # | 门槛 | 依据 |
|---|---|---|
| D1 | **一律按 LeRobot v3.0 格式落盘**（多 episode 打包 parquet + mp4，边界走 metadata） | `[文献]` 见 `TRAINING-ECOSYSTEM-SURVEY.md §1.1` |
| D2 | 每 episode 必须带**成功标注**，并记录**判定来源**（官方 `_check_success` / 人工 / 脚本），不许只写 `success=true` | `[常识]` |
| D3 | metadata 必须含：图像朝向、相机内参与外参、控制频率、physics timestep、substep 数、action space 定义 | `[实测]` —— LIBERO 图像被旋转 180° 这件事害过一次 |
| D4 | **同 seed 可重放**：给定 initial state + action 序列，重跑必须复现终态（容差同 A.4） | `[实测]` |
| D5 | 提交前跑一致性校验脚本，输出必须含：episode 数、transition 数、每维 q01/q99、缺帧统计 | `[实测]` —— 官方 spatial 是 `432 episodes / 52,970 transitions`；我们历史上误用过一份 `500/62,250` 的本地变体（见 `docs/01 §9.3`） |
| D6 | 归一化统计与官方口径偏差 ≤ `1e-7`（若声称对齐某官方数据集） | `[实测]` 我们的纯 Torch 路线做到 `7.63e-08` |

---

## E. 工期估算基线

> 全部从我们自己的实测反推，用于给别人派活和排期。**硬件基线：单张 RTX 3090 + 4 CPU 线程。**

| 任务 | 实测依据 | 估算 |
|---|---|---|
| 单资产静态 sweep（7 阈值 + Hausdorff） | 41 资产 × 7 = 287 点约 5 天挂机（≈ 57 点/天） | **≈ 3 h 挂机 / 资产** |
| 单资产动态验收（语义 + Graph + 吞吐） | 8 资产 sweep 中 5 类耗时约 34 h | **5–7 h GPU / 资产** |
| 单资产人工三视图检查 | — | **20–40 min / 资产** |
| **单资产端到端（含返工）** | — | **≈ 1 人天**；流水线化 + 批量挂机后 **≈ 0.3 人天** |
| 41 资产全量重跑（cap 放宽到 32） | 由上推算 | **≈ 2 周挂机 + 5 人天人工** |
| 离线策略训练（Flow-Qwen 量级） | `2.06 it/s × 1925 steps/epoch = 15.6 min/epoch` | **800 epoch ≈ 8.7 天**；2000 epoch ≈ 21.7 天 |
| CPU strict 四套官方评估 | 单套 500 episodes ≈ 2.5–3 h（osmesa 软渲染） | **10–12 h** |
| frozen MJWarp 对照（N=384） | 已完成 | **1–2 h** |
| 新机器人接入（URDF→MJCF→过 C1–C7） | — | **3–5 人天**（首次），熟练后 1–2 人天 |
| 新场景接入（过 A + B 全门） | — | **1–2 人周** |

**排期时请留 30% 缓冲**：本项目实测的作废率是 **4 轮正式 run 里废了 3 轮**
（v1 预算不足、v2 预算+探索双错、v4 控制器语义被覆盖）。这个作废率不是意外，
是探索阶段的常态。

---

## F. 交付与验收流程

### F.1 交付方必须提交

```
<asset_or_scene>/
  manifest.json            输入/输出 SHA256、全部参数、工具版本、耗时
  frontier.csv             parts ∈ {8,12,16,20,24,32} 的完整测点
  hausdorff/*.json         独立计算的双向 Hausdorff（20k+10k 口径，seed 固定）
  gates/
    semantic.json          CPU LIBERO _check_success 明细
    graph.json             eager vs CUDA Graph 差值
    fidelity.json          vs CPU MuJoCo 100 steps 差值
    stability.json         512 worlds × 220 steps 的 overflow/non-finite 计数
    throughput.json        3 轮交错中位数 + 原始基线 + 相对值
  render/                  top/oblique/side × collision/visual/overlay
  rejected/                所有未通过的候选与失败日志（不删）
  CONCLUSION.md            一页结论，**必须含否定结论**
```

### F.2 验收方（我们）执行

1. 跑 `pipeline/scripts/test_*.py` 全套回归 —— 必须全 PASS
2. **抽查 1 个候选完整重跑**，比对 manifest 里的 SHA256 和门禁数值
3. 人工看 `render/` 全部三视图
4. 检查 `CONCLUSION.md` 是否报了否定结论；只报好消息的**直接退回**
5. 检查 `rejected/` 是否为空 —— 一个候选都没被拒过的提交，多半是门没真跑

### F.3 拒收即触发

退回时必须写明：拒收的**具体门**、实测值、门槛值。
**不接受「大体上没问题」「视觉看着还行」这类结论。**

---

## G. 本规范自身的修订规则

- 任何门槛的**放宽**必须附实测依据（例如 A.1 校准后发现 Tier S 达标率不足 40%），
  并在本文件里保留修订前的值和修订理由。
- 门槛的**收紧**可以直接改，但要通知所有在做的人。
- `[目标]` 标记的项在首次被实测达成后，改标为 `[实测]` 并填入实际数值。
