# Stage1 A（资产导入与非生成正控）状态报告与交接

日期：2026-09-06。决策包：`/home/sparkle1128/Desktop/notes/GEN2SIM2REAL_STAGE1_PLAN_2026-09-05`。
代码基线：main `9172944`。本报告只覆盖提示 A 的范围；B（生成 pilot）/ C（视频）/
D1（独立验收）未执行。

## 结论（TL;DR）

**A_CPU 与 A_GS 正控全部通过，gates 已在看到任何生成结果之前冻结。**
按执行计划 §8 的调度依赖，B（本地生成 pilot）现在可以立即启动，无需等待任何
后续授权；A_GS 通过，GS 编译与 C 视频试验的前置也已满足。

| 交付项 | 状态 | 证据 |
|---|---|---|
| A01/A04/A06 导入：米制 body-local canonical mesh + 物理快照 + 语义约束 | PASS | `canonical_asset/*/provenance.json`、`physics_snapshot.json`（MuJoCo 3.9.0 CPU 编译） |
| A06 独立 wrapper（从 kitchen.xml 抽取单 body，不复制整套厨房） | PASS | `canonical_asset/A06/wrapper/basic_popup_toaster_wrapper.xml`，编译通过；kitchen 原位姿记录在案 |
| 相机清单 train 72 / dev 12 / test 32 @512px，确定性可重建 | 冻结 | `camera_{train,dev,test}_<AID>.json`；逐相机 look-at 重投影断言 0.0px 误差 |
| 三条件渲染 orig/gref/coll（+A06 proctruth）× 116 相机 | PASS | `conditioning/*/`；RGB + camera-z 深度（f16，量化误差 ≤2e-4 m）+ 精确分割掩码（非颜色阈值） |
| 回烘焙正控：几何（灰模）与外观（纹理）经 OBJ 导出→重导入→重渲染 | PASS | IoU 1.0、edge p95 0.0px；纹理 MAE 0.11/255（A01）、0.0（A06） |
| 负控 15/15 被 gates 抓住（轴翻转/像素偏移/+3% 尺度/相机抖动/身份交换/柄孔填充） | PASS | `metrics_per_attempt.jsonl` 全部 `CAUGHT` |
| gates.json 冻结 | 完成 | sha256 `22264402dc13580e...`，`generator_status: NOT_RUN` |
| A_GS：固定相机 GS 训练/导出/重读/重渲染（三样本，独立 appearance 环境） | PASS | test PSNR 35.0/34.4/35.0 dB，峰值显存 ≤2.3GB，单样本 ≤14s（RTX 3090） |

## 过程中发现并修复的问题（都已钉在代码/数据里）

1. **MJCF 引用的网格 ≠ 清单里的 OBJ。** LIBERO 的 MJCF 实际用 `visual/*.msh`。
   以编译模型为准重建 canonical；`geometry_hash`（位姿/均匀尺度不变）作为身份桥：
   A06 精确匹配清单候选 hash；A04 与 OBJ 同形异剖分（表面差异 p95 0.2% 对角线）；
   **A01 与源 OBJ 同外包络但表面局部偏差 p95 1.7%** —— 奶油奶酪盒的 OBJ 与 MSH
   是不同几何版本，清单的 `candidate_geometry_hash` 不能当作 MJCF 几何的身份。
2. **MSH→OBJ 的 vt 翻转。** MuJoCo 内部纹理坐标是左上原点，OBJ 是左下；导出必须
   写 `vt=(u, 1-v)`。实测：不翻转回烘焙 MAE 2.45/255，翻转后 0.005/255。
   第一轮正控 A04 纹理回烘焙 MAE 64/255 即此 bug，已被正控抓住 —— 正控有效。
3. **相机轴约定。** 初版 `look_at_c2w` 把相机轴写进行而非列，注入相机不看向目标；
   渲染冒烟（mask=0）暴露。修复后加入逐相机 look-at 重投影断言（<0.5px，现为
   0.0px）。这正是 S0 的教训：朝向靠断言钉住，不靠记忆。
4. **A04 白瓷纹理的直方图地板。** 回烘焙直方图交叠 0.913 < 初设 0.98：白瓷纹理
   加法线重算的微小明暗差使直方图质量移动。阈值按实测地板校准为 0.90，校准依据
   写进 gates.json；身份交换负控实测 ~0.2，余量 4 倍以上。
5. **身份交换负控第一版无判别力**（白瓷纹理换到白奶酪盒上）。改用高对比程序化
   棋盘作为身份破坏输入，负控被 MAE+直方图双门抓住。

## 限制与未测项（不夸大）

- **外观产物全部是 R0 工具链正控，不是生成质量。** 没有运行任何生成模型、没有
  计费 API、没有外传任何资产。`generation_status: NOT_RUN`。
- A_GS 的 gsplat CUDA 扩展来自 GPU 机缓存（sha256 `b3636c6f…`），**不等于** S0
  PASS run 记录的 `485ca037…`（缓存被后来的构建覆盖）。数字按冒烟级对待；
  从源重建 gsplat 的步骤写在 `pipeline/requirements-appearance.txt` 头注。
- 深度约定经实测为 camera-z（MuJoCo 3.9 原生），无 ray-distance 修正路径被激活。
- A01 的 OBJ↔MSH 偏差意味着：若 B 需要源 OBJ 纹理，其 UV 与 MJCF 网格不逐点对应，
  identity-recovery 应以 canonical（MJCF 网格）+ 原纹理为准（本轮正是这样做的）。

## 交接给 B（本地生成 pilot）的入口

- 唯一输入：本 run_dir。先读 `gates.json`（已冻结，不得改阈值）与
  `camera_*.json`（不得改相机）。
- R1 输入：`conditioning/<AID>/orig/`（A06 用 `proctruth/`，声明为工具真值）。
- R2 输入：固定前方斜视图；从 `camera_train_<AID>.json` 任选一视角生成，
  G_ref 只用于评测。
- E_coarse_recovery（A03 黑碗 15-hull 配对）不在本 run_dir 内，按决策包 §5-R2
  与 `asset-inventory.json` 的 `coarse_probe_manifest_path` 另行核验 part hash 后
  在本地跑。
- 产物写 `raw_outputs/`，逐尝试记账进 `metrics_per_attempt.jsonl`，验收对照
  `gates.json`。

## 资源账目（A 阶段）

- 付费 API：0。GPU：3 样本 × ~12s 训练（3090），峰值显存 2.3GB；
  渲染全部 CPU（本地 openvla-oft env 的 MuJoCo 3.9 EGL）。
- 人工/机时全部本地；双 3090 本次并行跑两样本，余量充足。
