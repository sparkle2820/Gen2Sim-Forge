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
| ✅ 离线策略**质量**达标 | cp800 四套 LIBERO strict **overall 80.3%**（Spatial 89.4 / Object 88.0 / Goal 91.4 / Long 52.4） |
| ❌ **闭环成功率未达标** | frozen MJWarp N=384 只有 `194/384 ≈ 50.5%`，而同 checkpoint 的 CPU 官方 task0 是 `43/50 = 86%` |
| ✅ **域内后训练大幅收窄该差距** | `cp1400` 的 L4@384 从 **43.3% → 78.3%**（+34.95pp，k=10，完全分离，`p=1.08e-05`）。做法：域内共同适应 **1 个 epoch** 后把 UNet **换回**微调前 |
| ❌ **CoACD 无候选晋级** | 黑碗 bare `1.249x` 但端到端仅 `1.019x`；frypan `0.896x`（实际变慢）。LIBERO 原始 collision 仍是默认 |
| ✅ 41 资产 **287 点** sweep 完整可复现 | `41 × 7 = 287/287`，failures=0；但 30.7% 测点撞 20-hull cap |

**最大的未解问题**：50.5% vs 86% 的差距。旧 CPU-renderer 对照实际是
FRESH 对 FRESH，未覆盖 checkpoint 训练和官方评估采用的 STALE 观测，因此不能排除
观测路径；只有 `0.232x` 的 CPU-rendering 速度结论仍成立。归因见
[`docs/04 §6.3`](docs/04-mjwarp共存管线-方法与结论.md)。

> ⚠️ 上表新增行**不等于该问题已解决**：`50.5%/86%` 那组数字出自 `cp800`，
> 而域内后训练的 `43.3%→78.3%` 出自 `cp1400`，**两者不是同一 checkpoint**，
> 且本仓库没有 `cp1400` 对应的 CPU 官方参照值。它说明的是
> **"域内后训练能把闭环成功率提上去"**，不是"渲染/观测差距已归因"。
> 归因问题仍然开放。方法与全部对照见
> [`docs/05`](docs/05-域内后训练-共同适应与回退.md)。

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

results/
  coacd_41assets/curve_sweep_287pts/     41×7=287 点统一 sweep、Hausdorff、人工检查
  coacd_41assets/final_aggregate/        最终聚合：3 张图 + CSV/JSON + 来源哈希 + 只读重建脚本
  coacd_multi_asset/                     八资产动态 sweep（静态 88/88、动态 55/88）
  coacd_targeted/  coacd_expanded/       定向与扩展实验
  mjwarp_coexist/                        观测门、cp800 观测归因图对、吞吐日志

assets/coacd_candidates/                 我们产出的凸包 collision mesh + manifest + audit

pipeline/
  scripts/                               92 个自研脚本（含 24 个门禁回归测试、21 个 runner）
  prismatic_patches/torch_libero.py      纯 Torch LIBERO 数据路线（移除 TensorFlow 依赖）
  upstream_patches/*.patch               对 moojink/openvla-oft 5 个文件的改动
  requirements-assets.txt                资产工具依赖
  requirements-pure-torch.txt            无 tf/dlimp/tfds 的训练依赖

COACD_Automatical-form-main/             coacd-autofit：单物体快速 CoACD 探索 CLI（跟
                                          pipeline/scripts 的正式产线是不同严格度的两层
                                          工具，关系见该目录自己的 README）
```

**建议阅读顺序**：`README` → `docs/04`（技术全貌）→ 规划文档（见下）。

### 规划文档不在本仓库

三份**活文档**维护在私有笔记库 `~/Desktop/notes/OpenVLA-OFT LIBERO暑研/`，会随进展持续
修改，因此不放进这个**冻结归档**仓库：

| 文件 | 内容 |
|---|---|
| `ROADMAP.md` | 纵横两条路线 + 六阶段排期 + 论文 claim 与差异化叙事 |
| `ACCEPTANCE_SPEC.md` | 环境资产 / 机器人资产 / 数采的验收标准 + 工期估算基线 |
| `TRAINING-ECOSYSTEM-SURVEY.md` | 训练仓库与开源基模调研（采纳 / 只做对照 / 不采纳） |

本仓库负责**证据**（可复核、带哈希、不再变），笔记库负责**决策**（会变）。
两边通过本 README 与各文档顶部的互指说明关联。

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
- `results/**/*.json` 里的 `/root/...` 与 `/home/...` 路径是**机器生成的 provenance
  记录**，刻意保留原样以维持 SHA256 链的可核验性。它们**不含任何凭据**
  （主机地址、账号、密钥、密码已全部剔除，且从未出现在结构化数据里）。
- 训练机的连接信息不写入本仓库；用 `~/.ssh/config` 别名，见 [`docs/01 §7.1`](docs/01-libero-openvla-oft-复现.md)。

---

## 下一步

详见笔记库 `ROADMAP.md §4`。本周最高性价比的四件事：

1. **定死 LeRobot v3.0 作为唯一数采格式**（一句话决定，影响后面全部工作）
2. **解 `white_yellow_mug` 的 margin/CCD blocker**（挡着两个阶段，且必然在别的场景重现）
3. **把 hull cap 放宽到 32 重测 41 资产**（纯挂机 ≈2 周，验收门槛的校准全靠它）
4. **TurboVLA 接入前置**：离线权重预取 + 用它自己的权重复现 LIBERO 97.7%
   （2026-08-04 基模选型由 OpenVLA-OFT 改为 TurboVLA；**复现不了就不往下走**）

---

## 许可与致谢

见 [`NOTICE.md`](NOTICE.md)。本仓库自有代码与文档为私有，未选定开源许可证。
