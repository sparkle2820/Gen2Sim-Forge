# A06 淘汰 · A07 接入 · 三资产 CoACD · MJWarp 渲染定性

日期：2026-09-11。代码基线：main `8cbc6af` + 本轮四处补丁。
环境：`openvla-oft`（唯一同时具备 coacd / trimesh / rtree / mujoco 3.9 /
mujoco_warp 3.10.0.2 / warp 1.14.0 合 pin 的环境）。

## 结论（TL;DR）

**A06 淘汰、A07 接入并通过 R0 正控；三个在用资产全部过了仓库 CoACD 管线；
MJWarp 对条件渲染有 9.15× 实测加速，但其像素不能替代 CPU 标定的参照。**

接入 A07 的过程暴露并修复了一个**潜伏的管线 bug**：条件渲染假设资产的 base body
位于世界原点。

## 1. A06 淘汰的依据

| 资产 | `results/coacd_*` 中提及它的文件数 | 源纹理 |
|---|---:|---|
| porcelain_mug (A04) | 411 | 有 |
| cream_cheese (A01) | 24 | 有 |
| **basic_popup_toaster (A06)** | **0** | **无** |

A06 是三者中唯一从未进过仓库 CoACD 管线的，且无源纹理——Stage1 A 只能为它合成
双色棋盘格作「工具真值」，而 `s4b` 轮次已测得其 held-out GS 质量最差
（PSNR 24.93 / SSIM 0.872，对 A04 的 34.41 / 0.965）。

代码中 A06 的路径**保留不删**（`KNOWN_IDS` 仍含 A06），以免破坏冻结 Stage1 A 的
可复现性；停用通过 `ACTIVE_IDS = ("A01", "A04", "A07")` 显式表达。

## 2. A07 akita_black_bowl 接入

选自 `results/coacd_41assets` 的 41 个已处理资产（全部 `complete` 覆盖），
理由：真实扫描纹理、CoACD 已证可处理（20 hulls、Hausdorff 5.59 mm）、
**凹面几何**——A01 的盒与 A04 的杯都不覆盖的轴。

导入结果：顶点 127,566 / 面 42,522 / 包围盒对角线 0.1663 m。
身份桥 `MISMATCH`（canonical `2bfba156…` vs 清单 `4b5da937…`），与 A01 同类：
MJCF 引用 `visual/*.msh`（scale 0.7）而清单哈希算在源 OBJ 上，是同一物体的不同
几何版本，已如实记入 provenance。

## 3. 被 A07 暴露的管线 bug：base body 位姿假设

**现象**：A07 的 R0 正控全面失败 —— silhouette IoU **0.093**（应 1.0）、
edge p95 **207 px**（门 2.0）、depth p95 **0.128 m**（门 ~0.002）。
且**负控与正控数字几乎相同**（相机抖动负控 IoU 0.0928 vs 正控 0.0927），
整套控制毫无判别力。

**根因**：

| 资产 | `base_body_pos` |
|---|---|
| A04 | `[0, 0, 0]` |
| A01 | `[0, 0, 0]` |
| **A07** | **`[0, -0.1, 0]`** |

`stage1a_asset_import` 正确地把 canonical 网格重建到 body-local 帧
（`body_pos`/`body_quat` 已移除），相机也按该帧规划；但 `stage1a_conditioning`
渲染的是**原始 MJCF**，其中网格位于世界坐标 y = −0.100。物体因此偏离相机注视点
0.1 m —— 相对其 0.166 m 的包围盒对角线是自身尺寸的 60%，与实测 IoU 0.09、
depth 0.128 m 一致。

A01/A04/A06 的 `base_body_pos` 恰好都是零，**三个通过的资产从未暴露它**。

**修复**：`make_condition_xml` 新增 `base_body_name` 参数，把该 body 的
`pos`/`quat` 归零，使条件渲染与 canonical 网格、相机规划共处同一帧。

**修复后**：

| 控制 | 结果 | 关键指标 |
|---|---|---|
| `orig_rebake` | **PASS** | IoU 1.0 / edge 0.0 px / depth 8.94e-08 m / MAE 3.20 |
| `gref_rebake` | **PASS** | IoU 1.0 / edge 0.0 px |
| `neg_pixel_shift_4px` | CAUGHT | edge p95 4.0 |
| `neg_scale_plus3` | CAUGHT | IoU 0.941 / depth 0.0051 |
| `neg_identity_swap` | CAUGHT | hist 0.302 |
| `neg_axis_flip` | **NOT_CAUGHT** | IoU 0.983 / hist 0.983 / MAE 18.0（门 18.9） |
| `neg_camera_jitter3deg` | **NOT_CAUGHT** | IoU 0.9985 / edge 1.0 / depth 0.0007 |

### 3.1 两个负控在该资产上是空洞的，不是失效

碗近似旋转对称：3° 偏航后 IoU 仍有 **0.9985**，镜像后 IoU **0.983**。扰动对该物体
不产生可观测差异，任何基于渲染图的指标都分辨不出——这是资产属性，不是门禁弱点。
朝向覆盖由 A01（盒）与 A04（带把手的杯）在套件层面保留。

⚠️ `neg_axis_flip` 的 MAE 18.0 距门 18.9 只有 **5% 余量**，该边际本身记录在案。

## 4. 门禁归属：A07 独立冻结

`stage1a_controls` 原先整体覆写 `gates.json`。一个门禁文件承载的是
`frozen_at: BEFORE_ANY_GENERATION_OUTPUT` 这一条对**文件内全部资产**的承诺；把
A07 并入一个其他资产已完成生成的文件会让该承诺整体失效。

因此新增 `--gates-out`，A07 写入 `gates_A07.json`（MAE 18.9 / depth 0.001663），
冻结的 `gates.json`（A01/A04/A06）原样不动；`stage1b_texturing` 优先读
`gates_<ASSET>.json`，回落到共享文件。

⚠️ 过程记录：首次运行时我确实覆写了工作目录的 `gates.json`，已从仓库归档
（`stage1a-20260906T110500Z-9172944/gates.json`）恢复并校验资产列表。
`import_report.json` 同样改为合并而非覆写。

## 5. 三资产 CoACD

`coacd_asset_pipeline.py --real-metric`，输入为三个 canonical 网格，
输出内容寻址（目录名即 canonical.obj 的 sha256 前缀）：

| 资产 | 目录 | 凸块 | 面数 | 耗时 |
|---|---|---:|---:|---:|
| A01 | `canonical-43248c4c33` | 1 | 2,822 | 0.13 s |
| A04 | `canonical-40bf35bd2b` | 3 | 9,500 | 14.61 s |
| A07 | `canonical-5a6ff19153` | 4 | 9,620 | 12.07 s |

三者输入均 `watertight=False`（与 `流程手册` 必知 4 一致，CoACD 不要求水密）。

## 6. MJWarp 渲染：9.15× 加速，但不能替代参照

A07 的冻结 `orig` 条件 XML（已含 116 相机），512²，同一 `MjModel`：

| 路径 | 时间 | 每相机 |
|---|---:|---:|
| CPU MuJoCo EGL，逐相机 | 基线 | — |
| MJWarp，`cam_active` 全开，**一次 `render()`** | 0.071 s 渲染 + 0.12 s 回读 | 1.7 ms |
| **加速比** | **端到端 9.15×**（纯渲染 **25.2×**） | |

`cam_active` 提供**相机级**批量，所以「MJWarp 只并行世界、帮不上单世界多相机」这个
担忧是错的，已证伪。

**但像素不一致**（掩膜内，116 相机）：

- MAE 均值 **10.20** / 最大 **13.45**（/255）
- MJWarp/CPU 亮度比 **0.997**（min 0.985 / max 1.006）

`mjwarp_gl_clamp` 记录的 LIBERO 场景 0.852–0.857 比值在这里**没有出现**，符合该模块
自己的预测：两种合成顺序在 Σlight ≤ 1 时代数等价，而单物体默认头灯不进入饱和区。
所以差异**不是全局增益**，而是高频明暗细节（光追 vs 光栅、采样/抗锯齿）；
背景也不同（CPU 黑底 vs MJWarp 天空盒深蓝，见 `warp_vs_cpu/`）。

对照本线门禁：

| 资产 | MAE 门 | MJWarp 引入的 MAE |
|---|---:|---|
| A01 | **3.058** | 10.20 — **超出 3.3 倍** |
| A04 | 13.553 | 13.45 最大值 — **几乎贴平** |
| A07 | 18.9 | 有余量 |

**结论**：MJWarp 可用作加速器，但**只限两侧同为 MJWarp 的自洽比较**（如 4a 的
200–500 视角生成、轨迹视频）；**不能**替换 CPU 标定的条件渲染参照，否则渲染器
差异本身就吃掉甚至超出 A01/A04 的整个误差预算。这与 CLAUDE.md「CPU MuJoCo 是
语义裁判」一致。

## 7. 未做

- A07 未跑 `stage1a_gs_r0`，也未跑 R1（Stage1 B）。
- CoACD 产物未接入 appearance 线的 provenance，也未做碰撞行为冒烟测试。
- MJWarp 的深度/分割通道未与 CPU 对比，只比了 RGB。
- 付费 API：0。
