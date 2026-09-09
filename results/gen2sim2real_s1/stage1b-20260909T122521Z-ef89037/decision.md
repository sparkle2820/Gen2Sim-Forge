# Stage1 B（R1 受约束重纹理 pilot）第一批通过样本与判定

日期：2026-09-09。代码基线：main `ef89037` + 本次提交的 `weld_for_cumesh` 补丁。
输入 run_dir：Stage1 A 的 `stage1a-20260906T110500Z-9172944`（远端 `/root/stage1a_run`），
gates（sha256 `22264402…`）与相机清单**未改动**。

## 结论（TL;DR）

**Stage1 B 首次产出通过的生成样本；几何门全过，外观门全不过 —— 但两个资产
不过的原因不同，其中一个疑似是我们自己的光度问题、不是生成失败。**

| 资产 | 几何门 | 外观门 | 判定原因 |
|---|---|---|---|
| A04 白瓷杯 | PASS | **FAIL** | 疑似色彩空间/gamma 错配；杯型、凹点浮雕、色相均已恢复 |
| A01 奶油奶酪盒 | PASS | **FAIL** | **真实生成失败**：logo 文字糊成不可读团块、红色条带位置错误 |

上一轮（`ef89037`）记录的"未产出任何通过的生成样本"至此解除；`generation_status`
从 `NOT_RUN` 变为已运行，gates 仍为冻结原值。

## 1. 崩溃根因：canonical.obj 未焊接，不是 attention backend

`ef89037` 记录的假设是「xformers 数值差异导致 CuMesh 崩溃（上游 #89）」。本轮先执行了
那条已声明但从未跑过的复测（flash-attn 2.7.3 于 04:27 装成，而最后一次失败运行在
04:23 —— 复测从未执行）。

**复测证伪该假设**：两种 backend 报同一个错。

| 样本 | backend | generation_s | 结果 |
|---|---|---|---|
| A04 | xformers | 91.0 | `connectivity.cu:721` err 9 |
| A04 | flash-attn | 45.5 | `connectivity.cu:721` err 9 |
| A01 | xformers | — | `connectivity.cu:721` err 9 |
| A01 | flash-attn | 14.3 | `connectivity.cu:721` err 9 |

证据：`*/generate_report.FAILED_{xformers,flashattn}.json`；backend 生效见运行日志
`[ATTENTION] Using backend: flash_attn`。

**真因（读源码定位，非猜测）**：

1. `connectivity.cu:721` 是 `set_manifold_face_adj_kernel`（714 行启动）之后的
   `CUDA_CHECK(cudaGetLastError())`；grid 维度为
   `(manifold_edge_count + BLOCK_SIZE - 1)/BLOCK_SIZE`，`BLOCK_SIZE=256`（`cumesh.h:10`）。
2. `manifold_edge_count == 0` ⇒ grid 维度 0 ⇒ 恰为 `cudaErrorInvalidConfiguration`(9)。
   另一理论成因（count 超 grid 上限）需 >5×10¹¹ 条边，7.8GB 显存下不可能。
3. 实测 canonical.obj 拓扑：**A01 V=48711 F=16237、A04 V=49932 F=16644，均为 V=3F**，
   边→邻面直方图 `{1: V}`，**流形边数恰为 0**。成因是 stage1a 从编译后 MJCF 的 MSH
   导出 OBJ 时带 `vt`，按面复制顶点。
4. TRELLIS.2 `preprocess_mesh` 以 `process=False` 重建（`trellis2_texturing.py:120`），
   该拓扑原样到达 CuMesh。

**修复**：`stage1b_texturing.py` 新增 `weld_for_cumesh`，在交给 TRELLIS.2 前合并重合顶点。
A01 → 23661 条流形边，A04 → 24730 条，面数不变。函数内**断言**包围盒不变（否则
center/scale 与冻结的 canonical bbox 不再可比），并在焊接后仍为 0 时 fail-closed。

与上游 #181（4B 输出非 manifold）也无关：CuMesh 此处处理的是**我们的输入 mesh**，
不是生成几何。这也解释了为何两资产 × 两 backend 下错误完全一致且确定性复现 ——
它是数据属性，不是随机生成失败。

## 2. 几何：通过，且往返精度到纳米级

| | A04 | A01 |
|---|---|---|
| silhouette IoU (min/mean) | 1.0 / 1.0 | 1.0 / 1.0 |
| edge p95 @512 | 0.0 px | 0.0 px |
| depth p95 | 0.001835 m（门 0.001989） | 0.000613 m（门 0.000952） |
| bbox 最大绝对误差 | 9.38e-10 m | 1.21e-09 m |
| 面数 in→out | 16644→16644 | 16237→16237 |

这一并验证了 `ef89037` 最担心的 `restore_original_frame` 反算：TRELLIS.2 的
preprocess（居中/缩放/换轴）→ 生成 → postprocess（只换轴）→ 本模块反算缩放居中，
整条链把包围盒还原到 ~1e-9 m。

## 3. 外观：两个资产都不过，但原因不同

| 指标 | 门限 | A04 | A01 |
|---|---|---|---|
| masked RGB MAE (mean/max) | A04 ≤13.553 / A01 ≤3.058 | 39.62 / 44.04 | 15.04 / 25.43 |
| 直方图交叠 min | ≥0.90 | **0.107** | **0.173** |

Stage1 A 记录的**身份交换负控**实测直方图交叠约 0.2。两个生成结果为 0.107 / 0.173，
即**按该冻结指标衡量，其对原始身份的忠实度不高于「故意贴错物体纹理」**。

人工核查（`*/render_compare/`，dev 相机 cam072，orig vs variant）把这两个分数拆成了
两种不同的失败：

- **A04**：同一杯型、同样的凹点浮雕、同样中性色相，**仅整体暗约 2 倍**。掩膜内三通道
  均值 orig `[78.1,79.2,80.3]` → variant `[40.1,41.3,39.9]`，比值 1.95/1.93/2.00 ——
  近乎均匀、色相不变。**身份实质已恢复**。
- **A01**：盒型与配色大方向对，但 "Cream Cheese" 文字糊成不可读团块、蓝色椭圆变形、
  红橙条带从底部前脸移到顶面斜角。亮度仅偏 1.10–1.20 倍，解释不了 0.173 的分数。
  **这是真实的生成保真失败**（扩散式纹理模型无法复现可读文字/商标的已知短板）。

### 3.1 待验证的怀疑（不要当结论用）

A04 那种「三通道均匀 2 倍变暗、色相不变」是 **sRGB / 线性空间 gamma 错配**的典型签名
（TRELLIS.2 输出 PBR baseColor，若按线性值直接当 sRGB 贴图喂进 MuJoCo，中灰约差 2 倍）。
**尚未在 `variant_render.xml` 与贴图写入路径中验证**，本轮标记为【未核实】。
若成立，A04 修完光度后可能直接过门 —— 但那属于下一轮，本轮判定不因此改写。

## 4. 方法学发现：当前外观门无法区分这两种失败

MAE 与直方图交叠对**全局光度偏移不具不变性**，A04 这种「纹理对、曝光错」被判得比
身份交换负控还差。冻结门禁正确地拒绝了两者（这是它该做的），但**判定理由不可诊断**。
真要判 identity recovery，需要补一个亮度不变量（归一化互相关 / 梯度域比较），
或在比较前做光度归一化。

⚠️ gates 已冻结，新指标只能作**诊断**用途，不得回改本轮判定。

笔记 `流程手册.md` §2.4 的验收要求是「FID/LPIPS + **人工抽检**」—— 恰恰是人工看图
这一步分出了标量指标分不出的两种失败，该设计得到实证支持。

## 5. 未做与限制

- 只跑了 A01/A04 两个资产、单 seed（17）、dev split（12 相机）。A06 未跑。
- 条件图仍为**单张**（`camera_index_reference_image: 0`）。经核查，TRELLIS.2 的纹理管线
  **结构上不支持多视角条件**：`run()` 收单张 `Image.Image`，`get_cond` 的
  `list[Image.Image]` 只是 `torch.stack` 的 batch 管道；TRELLIS v1 的
  `run_multi_image(mode=stochastic|multidiffusion)` 在 TRELLIS.2 中已被移除
  （全包搜索 `multidiffusion|stochastic|ensemble|multi_image` 仅命中排版用的
  `general_utils.num_images`）。该管线的几何条件由 mesh 经 `encode_shape_slat` 提供，
  图像只作外观提示词。
- 未做 test split 评测、未做 R2 路线、未产出任何 GS 资产。
- 付费 API：0。GPU：双 3090 并行，峰值显存 A04 7.8GB / A01 3.4GB。
