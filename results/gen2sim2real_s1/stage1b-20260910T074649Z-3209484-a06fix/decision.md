# Stage1 B / R1 · A06 修复与 A04 过冲定性

日期：2026-09-10。代码基线：main `3209484` + 本次的材质对齐补丁。
对照组：`../stage1b-20260909T133603Z-ae4329c-unlit/`（无光照条件图轮次）。

## 结论（TL;DR）

**四次运行全部通过 Stage1 B 的实际门禁。A06 已可评测，但它作为身份恢复对象本身不成立；
A04 的反照率过冲跨 seed 可复现，根因在 TRELLIS.2 内部，我方无法修复。**

| 资产 | 运行 | IoU | edge p95 | 门禁 | MAE（报告） | hist（报告） | 贴图均值 |
|---|---|---:|---:|:---:|---:|---:|---:|
| A04 | seed17 | 1.0000 | 0.00 | **PASS** | 12.57 | 0.6889 | 252.4 |
| A04 | seed42 | 1.0000 | 0.00 | **PASS** | 12.89 | 0.6843 | 254.5 |
| A01 | seed17 | 1.0000 | 0.00 | **PASS** | 28.64 | 0.3172 | 130.2 |
| A06 | seed17 棋盘格 | 1.0000 | 0.00 | **PASS** | 63.71 | 0.0813 | 185.9 |

## 0. 前几轮的框架错误，在此更正

`stage1b_texturing.py` 在门禁块上方写着：

```python
# masked_rgb_mae / hist_intersection are calibrated for EXACT round-trip
# recovery (R0), not generative identity-recovery -- report, don't gate.
```

**Stage1 B 只判定 `silhouette_iou_min` 与 `edge_p95_px_max_at_512` 两项**
（`shape_gate_checks` / `shape_gates_pass`）。`gates.json` 里的 MAE 与直方图阈值是
Stage1 A 给 R0 精确往返正控用的，B 阶段有意降级为诊断量。

先前多轮把「A04 MAE 门通过、直方图门未过」当作判定结论叙述，**属框架错误**：不存在
直方图门，A01/A04 自首轮起 `shape_gates_pass` 即为 true。本文件按实际门禁重述。

## 1. A06：三处缺陷已修，现可评测

### 1.1 深度图恢复（原为硬阻塞）

`conditioning/A06/proctruth/` 只有 116 rgb + 116 mask，深度为 0，而 `evaluate_pair`
需要深度。冻结的 `manifests.sha256` **记录了 116 条 `A06/proctruth/depth/`**，说明深度
当初产出并被哈希，是工作目录里丢失了。

条件自身的 `model.xml` 幸存，故可确定性重现。该 XML 用原机器绝对路径引用网格，
重映射 `/home/sparkle1128/` → `/root/` 后，网格 sha256
`e84319defc5ebf96c5d24f6b1f4f2117e9b1a09976d79b91f0d75b49fb2703d9` 与
`provenance.source_files_sha256.source_obj` **精确匹配**。

恢复门（重渲 vs 幸存 RGB，116 相机）：

| 相机 | 掩膜 IoU | 掩膜内 MAE |
|---|---:|---:|
| cam000 | 1.0000 | 0.33 |
| cam036 | 1.0000 | 0.27 |
| cam072 | 1.0000 | 0.36 |

逐位相同为 0/116，但那是抗锯齿边缘的单像素极值（全集最大 78/255）所致；按资产自身
门限 2.0 衡量，0.33 有 6 倍余量。深度已写回工作目录（232 个文件）。

### 1.2 条件图用错了纹理

上一轮以 `texture_path=None` 渲 A06 的平光条件图，得到纯材质灰
（139.7，std 4.2）。但 A06 的反照率是 Stage1 A 程序化合成的双色棋盘格
（`make_procedural_checker`，深 `[25,25,60]`、浅 `[205,205,220]`、左上红色方向标记
`[220,30,30]`，声明 `SYNTHETIC_TOOL_TRUTH_NOT_A_PHOTO`）。

改用棋盘格重渲后，平光条件图还原反照率至 **0.977–0.988**。

### 1.3 材质与正控对齐

变体回烘焙硬编码 `{"texrepeat":"1 1","texuniform":"true"}`，而 R0 正控用的是
A06 分支 `{"texrepeat":"1 1","texuniform":"false","shininess":"0.1"}`
（`stage1a_controls.py:308`），A01/A04 分支则从源 MJCF 复制
`reflectance="0.5" texrepeat="1 1" texuniform="false"`（同文件 :315）。

**实测：`texuniform` 与 `reflectance` 在这条路径上是 no-op** —— 两种配置给出逐位相同的
MAE 8.95 / hist 0.7929 / 增益 1.1015。原因是 `build_rebake_xml` 建的是 `type="2d"`
纹理，MuJoCo 的 `texuniform` 只作用于 `type="cube"`，而 `reflectance` 只对平面/盒体
产生可见反射。`shininess` 不是 no-op，故 A06 需要它。三个资产的材质均已对齐正控。

> 副产品：该实验同时证伪了「A01 的 logo 错乱源于 UV 映射被 texuniform 旁路」这一竞争
> 假设。variant.obj 带 9454 个 vt，走的是自身 UV；A01 的 logo 失败是生成保真问题。

### 1.4 修复后的结果：A06 不是有效的身份恢复对象

门禁 PASS，但 MAE 63.71、hist 0.0813。人工核查
（`A06/render_compare/`）：模型完全无视棋盘格，按物体先验画了一台朴素灰色烤面包机。

这不是缺陷而是设定问题 —— **A06 的「待恢复身份」是一张合成工具真值，不是真实外观**，
而纹理生成器只会产出合理的物体外观。该资产无原始纹理（`has_texcoords: False`），
其 MAE 门 2.0 由棋盘格回烘焙（MAE 9.27e-05）标定，编码的是往返工具噪声。
**结论：A06 可评测，但其 R1 结果不承载身份恢复的信息量。**

## 2. A04：过冲跨 seed 可复现，根因在上游

| seed | 渲染增益 | 增益匹配后 MAE | 增益匹配后 std（orig 28.32） |
|---|---:|---:|---:|
| 17 | 1.1015 | 3.06 | 28.72 |
| 42 | 1.1050 | 3.03 | 28.62 |

两个 seed 的增益相差 0.3%，**是确定性的系统行为而非采样噪声**。而**除去增益后重建质量很高**：
MAE 3.0/255、标准差与原图相差约 1%。

机制（逐像素回归，62.7 万掩膜内子像素）：过原点增益 1.1014、自由拟合斜率 1.1005
截距 0.09、线性 RMSE 5.44 优于 gamma 6.18、各亮度段比值近乎平坦、渲染图零饱和。

贴图分位数揭示了真相：

| 分位 | 原始纹理 | 生成纹理 |
|---|---:|---:|
| p5 | 212 | 245 |
| p50 | 227 | **254** |
| p95 | 242 | **255** |

**模型把近白瓷杯判成了纯白（0.996），真值是 0.884**，比值 1.127 ≈ 实测渲染增益。
截断发生在 TRELLIS.2 内部：

```python
# trellis2_texturing.py:336  postprocess_mesh
base_color = np.clip(attrs[...].cpu().numpy() * 255, 0, 255).astype(np.uint8)
```

浮点值在 `postprocess_mesh` 返回前即被钳位，**我方提取环节无从挽回**。

先前记录的「排除截断」只适用于渲染图（0.000% 饱和），不适用于贴图；本文件更正之。

## 3. 限制

- A04/A01 未用对齐后的材质重跑，因该差异已被证明为 no-op（逐位相同）。
- A06 仅 dev split、单 seed。
- A04 的绝对反照率水平无我方修复路径；若要在报告指标上收敛，需要换生成器或
  接受该偏差作为该模型的已知特性。
- 付费 API：0。GPU：单卡与双卡混合。
