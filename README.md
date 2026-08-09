# embodied-sim-pipeline

**MuJoCo + MuJoCo-Warp 共存的 GPU 并行后训练管线**，及其环境资产自动化预处理层。

暑研（2026-06-23 → 07-27）的完整成果归档：代码、实测数据、门禁证据、以及后续路线规范。

---

## 这是什么

一条把 **LIBERO 任务语义**、**MuJoCo CPU 权威判定** 和 **MJWarp GPU 批量 rollout**
组合在同一个训练闭环里的管线：

```text
LIBERO BDDL / assets / initial states
            ↓
CPU MuJoCo 编译 MjModel，提供语义与数值金标准
            ↓
MJWarp 复制为 N 个 GPU worlds ──→ 双相机 CUDA 图像 + 8D proprio
            ↓                              ↓
   split step + torque OSC  ←──  PyTorch 策略推理（16×7 动作，执行前 8 步）
            ↓
   GPU reward / done / 局部 reset ──→ rollout / 在线更新
            ↓
episode 终态 ──→ CPU LIBERO 官方 _check_success 终裁
```

**设计要点**：MuJoCo 负责**权威语义**，MJWarp 负责**并行速度**，两者不互相替代。
这是有意的共存设计，不是「还没来得及全 GPU 化」。

---

## 当前实测结论（诚实版）

| 结论 | 数字 |
|---|---|
| ✅ 管线**工程闭环**成立 | 动作进 MJWarp、状态出 reward、CUDA Graph 捕获、梯度非零，全部有门禁证据 |
| ✅ 跨引擎**保真**成立 | vs CPU MuJoCo 100 steps：`max\|qpos diff\|=1.00e-05`、`max\|qvel diff\|=8.41e-05` |
| ✅ 离线策略**质量**达标 | cp800 四套 LIBERO strict **overall 80.3%**（Spatial 89.4 / Object 88.0 / Goal 91.4 / Long 52.4）。⚠️ **这组数出自 MuJoCo `3.2.3`，不可与当前口径直接比**：仅更换 MuJoCo 版本，同一 cp800 的 `libero_object` 就从 `88.0%`（3.2.3）塌到 `13.6%`（3.9），落差 **74.4pp**，其余三套变动均在 5pp 内。当前环境是 **3.9.0**，`cp1400` 在其上的四套是 Spatial 92.6 / **Object 38.4** / Goal 94.0 / Long 77.0 = **overall 75.5%** |
| ⚠️ **闭环保真门 6 个任务只过 1 个（产出门 6/6 通过）** | 当前 checkpoint（共适应 1 轮 + 回退 UNet）在 `libero_spatial` 上逐任务对照 CPU 官方：只有 **task2 落差 6.5pp 通过** 7pp 门；其余 11.7 / 12.9 / 23.3 / 27.9 / **44.3pp** 均未通过。task3 两个 checkpoint 各 3/3 non-finite，**无法评估**。门槛定义与样本量推导见 [`docs/10`](docs/10-验收门槛的定义.md)。历史值 `cp800` 冻结态 50.5% vs 86% 保留备查，不再作为当前口径 |
| ✅ **域差已归因；域内后训练在 5/5 个任务上改善** | 断崖锁定在渲染器（L3→L4）；STALE/FRESH、几何、阴影、headlight、gamma 全部排除；残余画面差异是**上游明示的低保真设计**，不是缺陷。域内共同适应 **1 个 epoch** 后把 UNet **换回**微调前，`libero_spatial` 逐任务配对：**5/5 改善、逐 seed 全部同向**，Δ 中位 **+44.4pp**（task1 最戏剧：**0.7% → 87.1%**）。详见 [`docs/09`](docs/09-域差归因与裁决.md)。⚠️ **但方向正确 ≠ 达标**（见上一行），⚠️ 且**尚未通过修改策略权重候选的 CPU strict 四套前置门** —— 首个完整任务 `libero_object` t0 已显示 **54% → 20%**，整套结果出来前不得宣称"无损失" |
| ⚠️ **CoACD 不晋级（决定不变，理由更正）** | 黑碗 bare `1.249x` → 端到端 `1.019x` **不是没兑现，是 Amdahl 稀释**：物理只占闭环 **11.88%**，预测 `1.024x` 与实测差 0.5%。而端到端 ≥`1.10x` 的门**结构上不可达**——碰撞开销降到 0 的上限只有 **`1.135x`**，达标需 bare `4.26x`。该门已废止，改为 `bare ≥ 1.00x` 非回退门 + 几何/语义门。frypan `0.896x` 是真回退，仍出局。推导见 [`docs/10`](docs/10-验收门槛的定义.md) |
| ✅ **凸包精度的杠杆已定量** | 抽稀到 64 顶点**不花精度**（片数与 Hausdorff 均不变）却省 **2.8~6.2×** 碰撞顶点；精度只由 **hull cap** 决定（78→15 片时 +262%）。四资产膝点 **9~42 片，差 4.7 倍** —— 统一 cap 必然是妥协，详见 [`docs/06`](docs/06-coacd-autofit-整合与阈值曲线.md) |
| ✅ 41 资产 **287 点** sweep 完整可复现 | `41 × 7 = 287/287`，failures=0；但 30.7% 测点撞 20-hull cap |
| ✅ **TurboVLA 参照物已验证** | 用它自己的权重跑 LIBERO 四套，均值 **94.75%** vs 声称 97.7%（差 −2.95pp）。缺口集中在两个塌陷任务，其余 92–100%。详见 [`docs/08`](docs/08-turbovla-复现门禁.md) |
| ✅ **3DGS 光栅化吞吐达标** | gsplat 在 3090 上 384×2×256² 跑 **4,342 images/s = MJWarp 渲染器的 1.19×**，通过线是 1/3。⚠️ 用的是随机高斯，非真实重建 |
| ⚠️ **闭环 harness 只实现了 LIBERO 四个目标谓词里的一个** | `warp_libero_reward.py` 只支持 `on(A,B)`，且 A、B **都必须是有 body 的实体**。后果：`libero_object` **整套 10/10 跑不了**（全是 `In`）；`libero_goal` 多数任务的目标是**区域**（`flat_stove_1_cook_region`）→ `KeyError: no body`。**当前只有 `libero_spatial` 可在闭环里评估**，跨套件验证暂时无法进行 |

**域差已归因并大部收回**（`cp1400`，`libero_spatial/task0`，两侧终裁都是官方 `_check_success`）：

| 模型 | CPU 官方 L0 (n=50) | MJWarp L4@384 (k=10) | 同模型跨域差 |
|---|---:|---:|---:|
| `cp1400` | 90.0% | 43.3% | **−46.7pp** |
| **共适应 1 轮 + 回退 UNet** | **92.0%** | **78.3%** | **−13.7pp** |

**MJWarp 侧 +34.95pp，CPU 侧无可检测变化 —— 纯增益，不是拿一个域换另一个域**，
跨域差收回 **70.7%**，且推理通路一个算子都没加（吞吐不受影响）。

归因链：七级梯子把整个断崖锁定在 **L3→L4（渲染器）**，`runner`／`torque OSC`／
`MJWarp 物理` 全部无罪；**STALE/FRESH 观测约定已证伪**（−0.10pp，且零成本）；
几何／阴影／headlight／gamma 四项均已排除。剩下的画面差异是 MJWarp
**上游明示的低保真设计**（single-hit raycaster、无 PBR 材质），**不是缺陷、不该修**。
完整证据链与验收规则见 [`docs/09`](docs/09-域差归因与裁决.md)。

> ⚠️ 仍未解决的是**剩余 13.7pp**：同一个模型在 CPU 图像上 92.0%、在它自己的训练域
> （MJWarp 图像）上只有 78.3% —— 这是**低保真渲染的信息缺失**，不是"没适应好"。

> 本仓库刻意保留全部**否定结论**和**作废实验**（4 轮正式 RL run 废了 3 轮）。
> 这不是败绩记录，是 fail-closed 门禁真的在起作用的证据。

---

## 目录

```
docs/
  01-libero-openvla-oft-复现.md          LIBERO + OpenVLA-OFT 环境、训练、评估、踩坑
  02-coacd-参数与验证.md                  CoACD 工具链、参数口径、首轮验证
  03-coacd-41资产成果与停止线.md          41 资产完整成果表 + 三张原始测点图 + 冻结决定
  04-mjwarp共存管线-方法与结论.md         ⭐ 共存管线的方法、门禁定义、全部实测结论
  05-域内后训练-共同适应与回退.md         ⭐ 共适应1轮+回退UNet：43.3%→78.3%，含冻结对照与轮数曲线
  06-coacd-autofit-整合与阈值曲线.md      coacd-autofit 整合：抽稀免费/cap 是唯一杠杆 + 四资产 threshold↔精度曲线
  07-turbovla-批量适配器与推理成本.md     N=384 批量推理：4,106 MiB / 1448ms，显存强次线性
  08-turbovla-复现门禁.md                 ⭐ 四套均值 94.75% vs 声称 97.7%，参照物可信

results/
  coacd_41assets/curve_sweep_287pts/     41×7=287 点统一 sweep、Hausdorff、人工检查
  coacd_41assets/final_aggregate/        最终聚合：3 张图 + CSV/JSON + 来源哈希 + 只读重建脚本
  coacd_multi_asset/                     八资产动态 sweep（静态 88/88、动态 55/88）
  coacd_targeted/  coacd_expanded/       定向与扩展实验
  mjwarp_coexist/                        观测门、cp800 观测归因图对、吞吐日志
  coacd_autofit_sweeps/                  四资产 threshold↔精度曲线（json/md/csv/png）
  turbovla_gate/                         TurboVLA 四套 LIBERO 复现门禁原始 json + 日志

assets/coacd_candidates/                 我们产出的凸包 collision mesh + manifest + audit

pipeline/
  scripts/                               96 个自研脚本（含 25 个门禁回归测试、18 个 runner）
  prismatic_patches/torch_libero.py      纯 Torch LIBERO 数据路线（移除 TensorFlow 依赖）
  upstream_patches/*.patch               对 moojink/openvla-oft 5 个文件的改动
  requirements-assets.txt                资产工具依赖
  requirements-pure-torch.txt            无 tf/dlimp/tfds 的训练依赖

COACD_Automatical-form-main/             coacd-autofit：单物体快速 CoACD 探索 CLI（跟
                                          pipeline/scripts 的正式产线是不同严格度的两层
                                          工具，关系见该目录自己的 README）
```

**建议阅读顺序**：`README` → `docs/04`（技术全貌）→ `docs/09`（域差归因与裁决）
→ `docs/05`（域内后训练的完整对照）。

本仓库只收**证据**：可复核、带哈希、不再变动的代码与实测数据。
排期、选型讨论与尚未定稿的判断不在此处。

---

## 怎么复跑

### 环境

```bash
# 资产工具链
pip install -r pipeline/requirements-assets.txt
# 关键版本（有实测根因，不要随意升降）
#   coacd 1.0.11 | trimesh 4.12.2 | numpy 1.26.4
#   mujoco 3.9.0 | mujoco-warp 3.10.0.2 | warp-lang 1.14.0
```

⚠️ **`mujoco-warp` 必须用官方 PyPI 包，且 `>= 3.10.0.2, < 4`**。
旧的仓库 checkout `f2203cb` 在 500-world 压力测试中会产生 non-finite world
（两台不同机器分别在 step 7 / step 19 复现）；官方 3.10.0.2 是 220/220 全程干净。
详见 [`docs/04 §3.1`](docs/04-mjwarp共存管线-方法与结论.md)。

### 只读重建 41 资产的最终图表

```bash
python3 results/coacd_41assets/final_aggregate/build_existing_results.py
```

该脚本**不 import coacd、不起 subprocess**，只读取已有 JSON/CSV/log 聚合。可自行核验：

```bash
rg -n 'import coacd|subprocess|os\.system|Popen' \
  results/coacd_41assets/final_aggregate/build_existing_results.py
```

### 完整性核验

```bash
ROOT=results/coacd_41assets/final_aggregate
wc -l "$ROOT/asset_summary.csv"                                   # 1 header + 41 assets
awk -F, 'NR>1 && $1=="complete_41x7_cap20_5k" {n[$2]++} END {for (k in n) print k, n[k]}' \
  "$ROOT/existing_points.csv" | sort                              # 每资产 7 点
jq '{source_file_count, source_bytes, methodologies}' "$ROOT/source_manifest.json"
```

### 门禁回归测试

```bash
cd pipeline/scripts
python3 test_coacd_asset_pipeline.py
python3 test_mjcf_coacd_candidate.py
python3 test_mjcf_collision_audit.py
python3 test_coacd_surface_metrics.py
# 需要 GPU 的门禁
python3 test_warp_torque_osc_graph.py
python3 test_warp_torque_osc_libero.py
python3 test_warp_staged_reward.py
```

### 应用上游 patch

```bash
git clone https://github.com/moojink/openvla-oft.git && cd openvla-oft
for p in ../pipeline/upstream_patches/*.patch; do git apply "$p"; done
cp ../pipeline/prismatic_patches/torch_libero.py prismatic/vla/datasets/
cp ../pipeline/scripts/* scripts/
```

---

## 边界（重要）

- **没有修改**任何上游引擎源码（MuJoCo / MJWarp / LIBERO / robosuite）。
  所有 CoACD 候选通过 immutable artifact + runtime override 注入。
- **LIBERO 原始 collision 仍是默认资产**。本轮无任何候选晋级公开默认 collision set。
- 本仓库**不含** LIBERO 派生的源 visual mesh（41 个 `.obj`, 74.8 MB）、大体积纹理
  （8 份 7–13 MB `.png`）和 MuJoCo 编译产物（`.msh`）——它们可从 LIBERO 重新取得，
  且分发许可存疑。CoACD **输出**的凸包 mesh 是我们的产物，已包含。
- `results/**` 里的 provenance 记录中，源数据树的绝对路径前缀已统一替换为
  `<source-root>/`，**相对路径与全部 `sha256` 原样保留**。
  可核验性不受影响：`sha256` 是**文件内容摘要**，路径只是位置标签，
  而那个前缀指向的是本机私有目录，对外本就无法访问、没有核验价值。
  （替换时逐文件比对过：`source_manifest.json` 的 2711 条摘要、
  `existing_points.csv` 的 785 行，一条未变。）
  记录中**不含任何凭据**——主机地址、账号、密钥、密码从未出现在结构化数据里。
- 训练机的连接信息不写入本仓库；用 `~/.ssh/config` 别名，见 [`docs/01 §7.1`](docs/01-libero-openvla-oft-复现.md)。

---

## 下一步

本仓库范围内尚未关闭的技术项：

1. **`white_yellow_mug` 的 margin/CCD blocker** —— 非零 margin + MULTICCD 组合下无法通过
   稳定性门，且必然在其他场景重现，需要通用解而不是逐个 hack
2. **hull cap 放宽后重测 41 资产** —— 当前 30.7% 测点撞 20-hull cap，
   `docs/03` 的资产分级校准表要用放宽后的结果重算。
   ⚠️ [`docs/06`](docs/06-coacd-autofit-整合与阈值曲线.md) 实测四个资产的膝点是
   **9~42 片**，**单一数字（含 32）对它们没有一个是最优** —— 应逐资产扫曲线定片数
3. **域差的剩余 13.7pp** —— 已归因为 MJWarp 低保真渲染的**信息缺失**
   （见 [`docs/09 §6`](docs/09-域差归因与裁决.md)），但**没有修**。
   两条候选：①域随机化（MJWarp 光照数组本就是逐世界 `array2d`，**零吞吐代价**，目前无任何接线）；
   ②超采样把抗锯齿加回来（**要付渲染吞吐**，与管线主旨冲突，需先测代价曲线）
4. **`docs/05` 结论的跨任务/跨套件验证** —— 现有结果只在 `libero_spatial/task0` 上取得
5. **两个「微调后回退 UNet」产物差 80 分**（220.2 vs 300.6，k=10，而评估噪声仅 ±10）——
   训练侧敏感度未查，见 [`docs/09 §8`](docs/09-域差归因与裁决.md)

---

## 许可与致谢

见 [`NOTICE.md`](NOTICE.md)。本仓库自有代码与文档为私有，未选定开源许可证。
