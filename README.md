# embodied-sim-pipeline

**MuJoCo（权威语义）与 MuJoCo-Warp（GPU 批量 rollout）共存的 LIBERO 操作管线。**

两个引擎不互相替代，分工是硬性的：

| | 负责 | 不负责 |
|---|---|---|
| **MJWarp** | 384 世界的 GPU 批量物理与渲染、训练/后训练所在的域 | 判定成败 |
| **CPU MuJoCo** | 编译 MJCF、提供 initial states、`_check_success` **终裁** | 跑批量 |

> ### ⚠️ 方向铁律
> **训练在 MJWarp 域内，判定用 CPU MuJoCo。** 反向（拿 CPU 域训出的策略去 MJWarp 上评估）
> 只有一个正当用途——归因梯子。
>
> 这条写在最前面是因为**违反过多次**：现成 checkpoint 丢进 MJWarp 跑 4 分钟就有数，
> 而正确做法要先域内后训练 30 分钟。**便宜的测量不能用来回答昂贵的问题。**
> 详见 [`docs/11 §1`](docs/11-路线转向-在线RL与mjlab.md)。

---

## 当前路线（2026-08 拍板）

**全面转在线 RL**，基模用 **TurboVLA / OpenVLA-OFT**，**弃用 Qwen 流匹配**那条线。

弃用的三条理由都有实测：① 流匹配线 CPU strict 四套只有 75.5%，TurboVLA 是 94.75%；
② 它的域内后训练 MJWarp +44pp 但 CPU 四套 **−23.4pp** 判负、`libero_object` 五个任务归零；
③ **流匹配没有显式似然**，策略梯度用不了（工程最成熟的实现选择绕过而非解决）。

代码与作废实验全部保留，见 [`docs/09`](docs/09-域差归因与裁决.md)。

---

## 已验证的结论

### 管线本体

| | 数字 |
|---|---|
| ✅ 工程闭环 | 动作进 MJWarp、状态出 reward、CUDA Graph 捕获、梯度非零，全部有门禁证据 |
| ✅ 跨引擎保真 | vs CPU MuJoCo 100 步：`max\|qpos\|=1.00e-05`、`max\|qvel\|=8.41e-05`；CUDA Graph vs eager：`1.639e-07` / `4.494e-05` |
| ✅ 吞吐 | 完整闭环（双相机渲染 + 策略推理 + torque OSC + 25 substeps）中位 **983 control world-steps/s @ N=384** |
| ✅ 参照物可信 | TurboVLA 用它自己的权重跑四套 = **94.75%**（声称 97.7%，差 −2.95pp），缺口集中在两个塌陷任务 |

### ★ GPU 侧奖励：40/40 覆盖，与官方判定零分歧

在线 RL 每步都要奖励。奖励若回落到 CPU `_check_success`，CPU 判定就会卡住 384 路 GPU
rollout，**MJWarp 的吞吐优势正好被吃掉**。此前只实现了 `on` 一个谓词，覆盖 13/40。

| | 之前 | 现在 |
|---|---:|---:|
| 覆盖（40 个 LIBERO 任务） | 13/40（`libero_object` **0/10**） | **40/40** |
| 与 `_check_success` 一致率 | 0.9832 | **1.0000** |
| 误报 / 漏报 | 58 / 7 | **0 / 0** |

三种状态分布分别测，因为它们回答的不是同一个问题：

| 状态来源 | 样本 | 正样本 | 一致率 |
|---|---:|---:|---:|
| 官方演示回放（专家流形） | 4,163 | 有 | **1.0000** |
| **扰动到演示从不经过的位形**（悬空、翻倒、卡进抽屉、互相穿透） | 8,000 | 充足 | **1.0000** |
| 随机动作 rollout | 4,800 | **0** | 1.0000 |
| MJWarp vs CPU 同 qpos 判决（5 任务，覆盖 `in`/`on`/`open`/`close+in`） | 50 | 有 | **1.0000** |

⚠️ **随机动作那一行信息量最低，不要当成第三个独立证据**：随机动作从不成功，
所以它只走到「两边都说失败」那一角，**对漏报一无所知**。扰动模式才是有信息的那个——
它一半样本瞄准**判定边界**（目标附近几厘米，分歧只有一个阈值宽），
单任务正样本最多到 77/200。

语义全部取自 LIBERO，没有一个阈值是调出来的。铰接阈值是**探测**出来的而非转录 ——
各对象类的比较方向互相矛盾（`Microwave.is_open` 是 `qpos < max(负区间)`，
`ShortCabinet` 是 `qpos > min(正区间)`），手抄一张表就是在等一个符号错误。

> 📌 **这项检验抓到的比它本身更重要。** 首轮 0.9832，分歧全在**原有的** `on` 上：
> 58 个误报是接触判定根本没做；**7 个漏报**里，`libero_goal` t6「把奶油奶酪放进碗里」
> **6 次成功一次都没认出来**——代码里有个 `dz <= 0.02` 上界，而 **LIBERO 根本没有这个条件**。
> 奶酪在碗里比碗体原点高 40.2mm，直接出局。
>
> **一个谓词可以在 40/40 上「支持」，同时在其中 1 个上是【错的谓词】，
> 任何自洽的单测都发现不了——只有与打分器比对才行。**
> 两类错误代价还不对称：误报是奖励能被刷，**漏报是那个任务根本学不会**。

详见 [`docs/11 §4.2–4.3`](docs/11-路线转向-在线RL与mjlab.md)，证据在
[`results/gpu_reward_coverage/`](results/gpu_reward_coverage/)。

### ★ 域内后训练 TurboVLA：方向摆对后的第一个完整实验

| | 官方权重 | 域内后训练 | Δ |
|---|---:|---:|---:|
| **MJWarp L4@384**（`libero_spatial` t0） | 194/384 = 50.5% | **361/384 = 94.0%** | **+43.5pp** |
| CPU `libero_spatial` 全套（剔除 t5） | 98.7% | 96.2% | −2.4pp |
| CPU `libero_object` 全套 | 488/500 = 97.6% | 487/500 = 97.4% | −0.2pp |
| CPU `libero_goal` 全套 | 477/500 = 95.4% | 478/500 = 95.6% | +0.2pp |
| CPU **`libero_10`** 全套 | 452/500 = 90.4% | 422/500 = 84.4% | **−6.0pp** |
| **CPU 四套合计** | 1871/2000 = 93.6% | 1847/2000 = 92.4% | **−1.2pp** |

**没有任务归零**（流匹配线在同一位置是 CPU 四套 −23.4pp、`libero_object` **五个任务直接归零**）。
⚠️ **但四套并非都没事**：`libero_10` 退了 **6.0pp**，是 `object` 的 30 倍，
单任务最多掉 18 个 episode。退化集中在**双目标**任务上（四个双谓词任务合计 −41，
六个单谓词任务净 +11）—— **提示而非定论**，n=4 且「多目标」与「长程」在本批分不开。

> **跨套件必须同起点配对。** 后训练的起点是 `spatial.pth`，若拿后训练版去跟官方
> `object.pth` 比，分低了**无法归因**——可能只是「spatial.pth 本来就不擅长 object」。
> 所以两个 checkpoint 各跑三套，唯一变量是那 2200 步。

详见 [`docs/12 §6bis`](docs/12-域内后训练-TurboVLA.md)。

### 语料转换

MJWarp 重渲染语料 → **RLDS**（TurboVLA 与 OpenVLA-OFT 都只吃这个格式）。
派生自官方已验证工具 `moojink/rlds_dataset_builder`（MIT），`conversion_utils.py` 225 行原样未改。
验收：**1,690 episode / 273,062 步，与源 parquet 逐帧一致，差 0**。

### 资产（CoACD）

| | |
|---|---|
| ✅ 41 资产 **287 点** sweep 完整可复现 | `41 × 7 = 287/287`，failures=0；30.7% 测点撞 20-hull cap |
| ✅ 凸包精度的杠杆已定量 | 抽稀到 64 顶点**不花精度**却省 2.8~6.2× 碰撞顶点；精度只由 **hull cap** 决定。四资产膝点 **9~42 片**，**统一 cap 必然是妥协** |
| ⚠️ **本轮无候选晋级默认 collision** | 黑碗 bare `1.249×` → 端到端 `1.019×` 不是没兑现，是 **Amdahl 稀释**：物理只占闭环 **11.88%**。端到端 ≥`1.10×` 的门**结构上不可达**——碰撞开销降到 0 的上限只有 `1.135×`。该门已废止，改为 `bare ≥ 1.00×` 非回退门 + 几何/语义门。frypan `0.896×` 是真回退，出局 |

### 生态

**它们不在同一层，不是二选一**（`docs/11 §3.1` 更正了此前一句层次混淆的排序）：

- **mjlab**（Apache-2.0）：官方 FAQ 指向的「用 MJWarp 直接 PyTorch 训练」路径，
  GPU 像素观测 + 针对 MJWarp 的域随机化。但它的 RL 侧是 **`rsl-rl-lib`**
  （Isaac Lab / legged-gym 血统的小 MLP actor-critic），任务只有
  cartpole / manipulation / tracking / velocity，**没有 VLA、没有语言条件、没有分块动作**。
  它强在**我们已经解决的那一层**；且它钉 `mujoco~=3.11`，迁过去要付一次版本跳变
  ——而版本跳变在本项目是**已知会改变成绩口径**的动作（见上）。
- **RLinf**（Apache-2.0，RSS 2026）：LIBERO 上 OpenVLA-OFT + GRPO **98.11%**，
  环境接口带 **`chunk_step(chunk_actions)`** —— 分块动作正是 VLA RL 的核心。
  它的 LIBERO 环境是 CPU 多进程 `SubprocVectorEnv`，**正是我们要取代的东西**，
  所以「给 RLinf 接一个 MJWarp env backend」是位置清晰的贡献。

> **我们缺的是算法层，不是环境层。**
- **3DGS**：gsplat 在 3090 上 384×2×256² 跑 **4,342 images/s = MJWarp 渲染器的 1.19×**
  （通过线 1/3）。⚠️ 用的是随机高斯，**非真实重建**。

> 本仓库刻意保留全部**否定结论**与**作废实验**。这不是败绩记录，
> 是 fail-closed 门禁真的在起作用的证据。

---

## 目录

```
docs/
  01-libero-openvla-oft-复现.md        LIBERO + OpenVLA-OFT 环境、训练、评估、踩坑
  02-coacd-参数与验证.md                CoACD 工具链、参数口径、首轮验证
  03-coacd-41资产成果与停止线.md        41 资产成果表 + 原始测点图 + 冻结决定
  04-mjwarp共存管线-方法与结论.md   ⭐  共存管线的方法、契约、门禁定义、实测结论
  05-域内后训练-共同适应与回退.md       流匹配线的域内后训练（路线已弃用，留档）
  06-coacd-autofit-整合与阈值曲线.md    抽稀免费 / cap 是唯一杠杆 + 四资产曲线
  07-turbovla-批量适配器与推理成本.md   N=384 批量推理：4,106 MiB / 1448ms
  08-turbovla-复现门禁.md           ⭐  四套均值 94.75%，参照物可信
  09-域差归因与裁决.md              ⭐  断崖锁定在渲染器；三条机理解释全部证伪
  10-验收门槛的定义.md                  门槛与样本量推导；CoACD 门为何结构上不可达
  11-路线转向-在线RL与mjlab.md      ⭐  方向铁律 / MJWarp 文档 / mjlab / 在线 RL / GPU 奖励
  12-域内后训练-TurboVLA.md         ⭐  方向摆对后的第一个完整实验

results/
  gpu_reward_coverage/                 奖励覆盖率与保真度（修复前后混淆矩阵）
  turbovla_domain_ft_20260809/         域内后训练的原始结果
  turbovla_gate/                       TurboVLA 四套复现门禁原始 json
  rlds_conversion_20260809/            RLDS 转换的三道验收
  domain_gap_20260808/  crosstask_/    域差归因与跨任务
  mixed_domain_20260808/               混合域共同适应（判负，留档）
  mjwarp_coexist/                      观测门、归因图对、吞吐日志
  mjwarp_docs_20260809/                MJWarp 官方文档核查
  coacd_*/                             资产管线的全部 sweep 与实验

assets/coacd_candidates/               我们产出的凸包 collision mesh + manifest + audit

pipeline/
  scripts/                             106 个自研脚本（含 36 个门禁/回归测试）
  rlds_builder/                        MJWarp 语料 → RLDS（派生自官方工具）
  prismatic_patches/torch_libero.py    纯 Torch LIBERO 数据路线（去 TensorFlow 依赖）
  upstream_patches/*.patch             对 moojink/openvla-oft 5 个文件的改动
  upstream_patches/rlinf/              对 RLinf 的改动（**顶层 glob 不匹配子目录**，须单独应用）
  requirements-*.txt                   资产工具链 / 纯 Torch 训练依赖

COACD_Automatical-form-main/           coacd-autofit：单物体快速探索 CLI（与 pipeline/scripts
                                       的正式产线是不同严格度的两层工具）
```

**建议阅读顺序**：`README` → [`docs/11`](docs/11-路线转向-在线RL与mjlab.md)（当前路线与方向铁律）
→ [`docs/04`](docs/04-mjwarp共存管线-方法与结论.md)（技术全貌）
→ [`docs/12`](docs/12-域内后训练-TurboVLA.md)（最新实验）。

本仓库只收**证据**：可复核、带哈希、不再变动的代码与实测数据。
排期与尚未定稿的判断不在此处。

---

## 怎么复跑

### 环境

```bash
pip install -r pipeline/requirements-assets.txt
# 关键版本（有实测根因，不要随意升降）
#   coacd 1.0.11 | trimesh 4.12.2 | numpy 1.26.4
#   mujoco 3.9.0 | mujoco-warp 3.10.0.2 | warp-lang 1.14.0
```

⚠️ **`mujoco-warp` 必须用官方 PyPI 包且 `>= 3.10.0.2, < 4`**。旧 checkout `f2203cb`
在 500-world 压力测试中会产生 non-finite world（两台机器分别在 step 7 / 19 复现）。

⚠️ **MuJoCo 版本会改变成绩口径**：仅更换 MuJoCo 版本，同一 checkpoint 的
`libero_object` 就从 88.0%（3.2.3）塌到 13.6%（3.9），落差 **74.4pp**。
**报成绩必须写清 MuJoCo 版本。**

### GPU 侧奖励的覆盖率与保真度

```bash
python pipeline/scripts/measure_gpu_reward_coverage.py            # 应为 40/40
python pipeline/scripts/check_reward_agreement.py --demos 3 --stride 5 -v
python pipeline/scripts/check_reward_agreement.py --mode stress --samples 200 -v
python pipeline/scripts/check_reward_agreement.py --mode backend \
       --suites libero_goal --task_id 6                           # 需要 GPU
```

### 门禁回归测试

**先跑这个**（量物理与行为，不量形状）：

```bash
cd pipeline/scripts
python3 check_pipeline_health.py --physics-only            # 不需要 checkpoint
python3 check_pipeline_health.py --ckpt <turbovla.pth> --dinov3 <dir> --bert <dir>
```

它把两类静默配置错误分开：末端权限（物理配错，如 `substeps`）与贪心成功率
（观测/动作约定配错）。两条都带实测参照值；对不上就别再往下跑。

```bash
cd pipeline/scripts
pytest test_warp_region_predicates.py            # 奖励谓词 vs LIBERO 自己的函数
# 在线 RL（需 GPU；部分需 rlinf-train 环境）
pytest test_rlinf_mjwarp_env.py                  # 环境契约 + substeps/回合预算/平行光护栏
pytest test_turbovla_residual_actor.py           # 冻结 VLA + 残差 actor + twin critic
pytest test_rlinf_metric_fix.py                  # approx_kl 归一化修正（含防双重修正）
pytest test_rlinf_turbovla_policy.py test_rlinf_integration.py
python3 test_coacd_asset_pipeline.py
python3 test_mjcf_coacd_candidate.py
python3 test_mjcf_collision_audit.py
python3 test_coacd_surface_metrics.py
# 需要 GPU
python3 test_warp_torque_osc_graph.py
python3 test_warp_torque_osc_libero.py
python3 test_warp_staged_reward.py               # ⚠️ 是 CLI 脚本，不是 pytest 模块
```

⚠️ `test_warp_staged_reward.py` 名字像 pytest 模块，实际是带 `main()` 的 CLI 脚本，
`pytest` 从它收集到 **0 个测试**。在该目录直接跑 `pytest` 会看到"通过"而它从没运行过。

### 只读重建 41 资产的最终图表

```bash
python3 results/coacd_41assets/final_aggregate/build_existing_results.py
# 该脚本不 import coacd、不起 subprocess，可自行核验：
rg -n 'import coacd|subprocess|os\.system|Popen' \
  results/coacd_41assets/final_aggregate/build_existing_results.py
```

### 应用上游 patch

⚠️ 顶层 glob **只匹配 openvla-oft 的 5 个补丁**，不含子目录。RLinf 的补丁在
`upstream_patches/rlinf/`，须对 RLinf 的 checkout 单独应用（见该目录的 README）。

```bash
git clone https://github.com/moojink/openvla-oft.git && cd openvla-oft
for p in ../pipeline/upstream_patches/*.patch; do git apply "$p"; done
cp ../pipeline/prismatic_patches/torch_libero.py prismatic/vla/datasets/
cp ../pipeline/scripts/* scripts/
```

---

## 边界（重要）

**从未验证过的：**

- **零实车。** 全部结果都是仿真。
- **在线 RL 尚未启动。** SFT 基线已就位、GPU 奖励已就位，但三块工作还没做：
  给 TurboVLA 套随机策略头（它是**确定性 L1 回归头，没有 log-prob**）、
  写 RLinf 模型适配器、把 MJWarp 接成 RLinf 环境后端。
- **奖励保真度的两个缺口**：`turnoff` 已实现但 40 个任务里一次都没出现，从未被检验；
  后端一致性只在 **1 world** 上测过，384 world 下 mjwarp 接触缓冲（`nacon`）溢出行为没测
  （溢出时**抛异常而不是静默截断**——截断会低报接触，正好是造成漏报的方向）。
- **`libero_10` 上 −6.0pp 的机理未查**。形态提示是双目标任务（四个全部变差、合计 −41），
  但 n=4，且「多目标」与「长程」在本批分不开。
- **3DGS 用的是随机高斯**，不是真实重建；只证明了光栅化吞吐，没证明画质。

**工程约束：**

- **没有修改**任何上游引擎源码（MuJoCo / MJWarp / LIBERO / robosuite）。
  CoACD 候选通过 immutable artifact + runtime override 注入。
- **LIBERO 原始 collision 仍是默认资产**，本轮无候选晋级。
- 本仓库**不含** LIBERO 派生的源 visual mesh（41 个 `.obj`, 74.8 MB）、大体积纹理
  和 MuJoCo 编译产物（`.msh`）——可从 LIBERO 重新取得，且分发许可存疑。
  CoACD **输出**的凸包 mesh 是我们的产物，已包含。
- `results/**` 的 provenance 中，源数据树的绝对路径前缀已统一替换为 `<source-root>/`，
  **相对路径与全部 `sha256` 原样保留**——`sha256` 是文件内容摘要，路径只是位置标签。
  （替换时逐文件比对过 `source_manifest.json` 的 2,711 条摘要与
  `existing_points.csv` 的 785 行，一条未变。）**记录中不含任何凭据。**

---

## 下一步

1. **在线 RL**：策略侧已接进 RLinf 并跑通一个完整训练 step（`docs/11 §4.4–4.5`）。
   但 ⚫ **advantage 与 grad_norm 全为 0**（24 步冒烟配置下没有任务可能成功），
   且 ⚫ **参数没变时 `approx_kl≈17~27`，病因未知**（`docs/11 §4.6`）：
   已证伪「数值抖动」（前向逐位确定）与「样本错配」（行指纹相对差 1e-4~2e-2）。
   **这是块三之前的硬前置**：一旦有奖励信号，就会在错误的重要性权重上更新。
   剩下 MJWarp 作为 RLinf 环境后端
2. **查 `libero_10` 的 −6.0pp**：把「目标个数」与「时长」拆开
   （拿 `goal` 的单目标任务与 `libero_10` 里长度相近的单目标任务配对比较）
3. **`libero_spatial` t5 的机理**：域内后训练后 20% → 54%。已确认它是**环境缺陷任务**
   （沉降使碗滑离 ramekin 37.1mm > 半径 23mm，指令失去区分力），四个 seed 证明 20% 是稳定值，
   所以 +17 不是噪声。**最该排除的是「模型学会了绕开语言线索」** ——
   把指令换成另一个黑碗的描述即可判定，还没做
4. **`white_yellow_mug` 的 margin/CCD blocker**：非零 margin + MULTICCD 下过不了稳定性门，
   必然在其他场景重现，需要通用解
5. **hull cap 放宽后重测 41 资产**：当前 30.7% 测点撞 cap；四资产膝点 9~42 片，
   **单一数字对它们没有一个是最优**，应逐资产扫曲线
6. **域随机化接线**：MJWarp 的光照/材质/相机/几何数组本就是逐世界 `array2d`，
   **零吞吐代价**，目前无任何接线

---

## 许可与致谢

见 [`NOTICE.md`](NOTICE.md)。本仓库自有代码与文档为私有，未选定开源许可证。
