# appearance/ — Gen2Sim2Real 外观线路

**这是一条独立于 LIBERO/MJWarp 主线的在研线路，状态不同、门禁不同，不要跟
`assets/` 混着读。**

上一层：[`../meta/INDEX.md`](../meta/INDEX.md) ·
决策：`docs/adr/0003-gen2sim2real-external-gsplat-backend.md`（docs 分支） ·
证据：`docs/research/GEN2SIM2REAL_P0_TDD_EVIDENCE.md`、
`docs/research/GEN2SIM2REAL_P1_GSPLAT_SPIKE.md`

## 跟 `assets/` 的分工

| | 管什么 | 归谁 |
|---|---|---|
| `assets/` | **碰撞几何与物理身份** —— 网格、CoACD 凸分解、目录、注册表准入 | 主线，已产出 41 资产正式结果 |
| `appearance/` | **像素** —— 依附在已注册物理资产上的外观产物，及其渲染契约 | Gen2Sim2Real，在研 |

边界在 `appearance_manifest.py`：`assets/asset_registry.py` 和
`assets/source_catalog.py` 只依赖它（`APPEARANCE_KINDS` /
`AppearanceAssetManifest`），即只依赖**身份与来源记录**，不依赖任何渲染实现。
反过来 `appearance/` 不 import `assets/` 的任何东西。这条单向依赖是故意的——
外观后端换成 gsplat 也好、换成别的也好，都不该动到物理资产的准入路径。

⚠️ `assets/test_appearance_registry.py` 和 `assets/test_overlay_appearance.py`
测的是 `asset_registry` 的外观准入，所以留在 `assets/`，没有跟着搬过来。

## 状态

| 阶段 | 状态 |
|---|---|
| P0：严格清单、SE(3) 变换 oracle、类型化注册表准入/回读、后端中立渲染器、CPU-only 假渲染器、原子配对录制器 | **完成**，180 个 CPU 测试通过 |
| Survey S0：MuJoCo mocap 相机 → c2w/K → 真实 gsplat CUDA → 原生像素配对 | **PASS，已退出 S0、进入 S1**；证据见 [`results/gen2sim2real_s0`](../../results/gen2sim2real_s0/README.md) |
| P1：真实资产 CUDA gsplat spike | **完成（并入 Stage1 A）** —— 见下 |
| Stage1 A：三样本资产导入 + 非生成正控 + gates 冻结 + 固定相机 GS 冒烟 | **PASS（2026-09-06）**；证据见
  [`results/gen2sim2real_s1/stage1a-20260906T110500Z-9172944`](../../results/gen2sim2real_s1/stage1a-20260906T110500Z-9172944/decision.md)。
  `stage1a_*.py` 六模块；回烘焙正控全过、15 个负控全被抓住、gates 在任何生成输出前冻结
  （sha256 `22264402…`）；A_GS 三样本 test PSNR 34.4–35.0 dB（3090，≤2.3GB，
  扩展来自缓存重构建、≠ S0 记录，数字按冒烟级对待）。 |
| Stage1 B：R1 受约束重纹理 pilot（TRELLIS.2） | **几何 PASS / 外观 FAIL（2026-09-09）**；证据见
  [`results/gen2sim2real_s1/stage1b-20260909T122521Z-ef89037`](../../results/gen2sim2real_s1/stage1b-20260909T122521Z-ef89037/decision.md)。
  首批通过的生成样本（A01/A04，seed 17）。几何门全过（IoU 1.0、edge 0.0px、bbox 误差 ~1e-9 m）；
  外观门全不过，但**两者原因不同**。崩溃根因已定位：canonical.obj 未焊接（V=3F）
  → 流形边 0 → CuMesh 零尺寸 grid → CUDA err 9，**与 attention backend 无关**（已复测证伪）。
  C（视频）路线仍未运行。 |
| Stage1 B / R1：无光照条件图（干预实验） | **A04 MAE 门 PASS（2026-09-09）**；证据见
  [`results/gen2sim2real_s1/stage1b-20260909T133603Z-ae4329c-unlit`](../../results/gen2sim2real_s1/stage1b-20260909T133603Z-ae4329c-unlit/decision.md)。
  只改条件图光照：A04 生成 baseColor 116.1→252.3、渲染 40.1→86.7（目标 78.1），
  MAE max 44.04→**12.57**（门 ≤13.553）、直方图 0.107→0.689（门 0.90 仍未过）。
  **烘焙光照的归因由此从推断变为结论**。平光配方
  `<headlight ambient="1 1 1" diffuse="0 0 0" specular="0 0 0"/>` 还原反照率至 1–2%。
  A01 直方图翻倍但 logo 仍不可读，**其失败是结构性的**。 |
| Stage1 B / R1：A06 修复与 A04 过冲定性 | **四次运行全部通过实际门禁（2026-09-10）**；证据见
  [`results/gen2sim2real_s1/stage1b-20260910T074649Z-3209484-a06fix`](../../results/gen2sim2real_s1/stage1b-20260910T074649Z-3209484-a06fix/decision.md)。
  ⚠️ **MAE 与直方图在 Stage1 B 不是门禁**（只判 IoU 与 edge p95，见门禁块上方注释），
  先前把它们当判定结论叙述属框架错误。A06 三处缺陷已修（深度恢复并对幸存 RGB 验到
  0.33/255、条件图改用棋盘格反照率、材质对齐正控），现可评测，但其「身份」是合成工具真值，
  **不是有效的身份恢复对象**。A04 的 1.10× 过冲跨 seed 可复现（1.1015/1.1050），
  除去增益后 MAE 仅 3.0，根因是模型把近白瓷判成纯白且 TRELLIS.2 在
  `postprocess_mesh:336` 内部钳位，**我方无修复路径**。 |
| Stage1 A：A06 淘汰 / A07 接入 / 三资产 CoACD / MJWarp 定性 | **PASS（2026-09-11）**；证据见
  [`results/gen2sim2real_s1/stage1a-20260911T103000Z-8cbc6af-A07`](../../results/gen2sim2real_s1/stage1a-20260911T103000Z-8cbc6af-A07/decision.md)。
  A06 淘汰（从未过 CoACD 管线、无源纹理），A07 `akita_black_bowl` 接入（真实扫描纹理、
  凹面几何）。接入过程暴露并修复一个**潜伏 bug**：条件渲染假设资产 base body 在世界原点，
  A07 的 `base_body_pos = [0,-0.1,0]` 使 R0 正控全面失败（IoU 0.093），且负控与正控数字
  几乎相同——整套控制毫无判别力。MJWarp 对条件渲染有 **9.15×** 实测加速，但其像素
  （掩膜内 MAE 10.20/255）**不能**替代 CPU 标定的参照。 |
| **S2 物理化：碰撞冒烟测试** | **PASS（2026-09-11）—— S2 退出条件达成**；证据见
  [`results/gen2sim2real_s1/s2-20260911T190000Z-057aced-collision-smoke`](../../results/gen2sim2real_s1/s2-20260911T190000Z-057aced-collision-smoke/decision.md)。
  三资产带 CoACD 凸块落地，稳态穿透 0.11–0.22 mm（容差 1 mm），无报错无 NaN。
  判别对照拒绝了「单凸包」负控（MuJoCo 对单个 mesh 碰撞体静默取凸包）：A07 空腔点
  在分解下穿透 **0.000**、单凸包下 -10.8 mm；A04 差 12.6 倍。A01 记 VACUOUS——
  CoACD 只返回 1 块，分解与负控是同一个模型。
  ⚠️ CoACD 产物**仍未接进 provenance**（引用数 0），S2→S3 接口契约只完成了一半。 |
| S3 渲染面生产：密集视角 + SSIM + floater + `.splat` | **指标达标 / 基线未换（2026-09-11）**；证据见
  [`results/gen2sim2real_s1/s3-20260911T162718Z-7a461c5-dense`](../../results/gen2sim2real_s1/s3-20260911T162718Z-7a461c5-dense/decision.md)。
  300 视角训练集：held-out PSNR 37.1–38.5 dB、SSIM 0.977–0.984。**密集化的收益必须用
  迭代预算买**——等算力只值 +0.3～1.1 dB 且最差视角三个资产全部退化；拉平每视角访问
  次数才值 +2.7～4.0 dB。**floater 是被视角覆盖治好的，不是被迭代治好的**：A01 从 12.01%
  掉到 1.93%，而等算力档纹丝不动。新增 `appearance_gsplat_ply`（`.splat` 互换导出，
  颜色约定为必填参数）。
  ⚠️ 退出条件要求「无 floaters」，实测 1.6–1.9%；且**基线未换**，出厂仍是 72 视角那批。 |
| S4 / 4b：ADR 0003 四项「尚未知」全部有状态 | **两项已建立、一项结论为否、一项已设计（2026-09-11）**；证据见
  [`s4b-…-adr-facts`](../../results/gen2sim2real_s1/s4b-20260910T085000Z-9c86acf-adr-facts/decision.md)、
  [`s4b-…-isolation`](../../results/gen2sim2real_s1/s4b-20260911T164500Z-7a461c5-isolation/decision.md)、
  [`s4b-…-geomgate`](../../results/gen2sim2real_s1/s4b-20260911T180000Z-1cea301-geomgate/decision.md)。
  **renderer ON/OFF physics isolation 的结论是否**：step 循环中调用 `render()` 会让 MJWarp
  物理**不可复现**——两次都开渲染、初态相同的 rollout 彼此在第 216 步分叉，1.6 s 内差到
  8.4e-2；而不渲染跑两次逐位相同，`refit_bvh` 单独跑也逐位相同。
  **silhouette/depth-edge/occlusion 门已设计并冻结**：2 mm 刚性错位在三资产上全部拒收，
  但三条子门只有两条能过门（G2 depth-edge 经测量证明只能报告）。
  ⚠️ **三个出厂的 72 视角渲染面全部被该门拒收。**
  ⚠️ S4 的退出条件（策略成功率对比实验）**未开始**，且物理不可复现这一条直接威胁该对比
  实验的可比性。 |

Survey S0 的位姿/真实光栅化校准由 `s0_gsplat_alignment.py` 负责。最终 7 帧运行的
关键点误差 p50/p95/max 为 `0.088929/0.137395/0.164365 px`，三种负控均未通过
正例门，53 个清单内文件经独立重算没有哈希差异。它使用项目自写的解析式非对称
校准靶，只证明相机/光栅坐标约定，不声称产生了 S3 资产。

⚠️ 不要把 S0 的解析校准结果读成「外观资产管线可用」。截至 2026-09-11：真实物体 GS
与画质 QA 已有（见上表 S3 行），但**训练闭环证据仍然没有**，且出厂渲染面过不了
几何门。S4 仍是 `INCOMPLETE`。

## 设计约束

- 渲染器只收 detached 的值，**不收模拟器或环境对象**（`appearance_renderer.py`）。
  这样外观后端不可能反过来改物理状态，也就不可能出现「看起来是渲染问题、实际
  改了 qpos」这类需要重跑全部成绩才能排除的耦合。
- `appearance_gsplat_adapter.py` 是纯 NumPy 的相机边界：MuJoCo/OpenGL 的
  camera-to-world 是 +X 右、+Y 上、视线沿 −Z，跟 gsplat 的约定不同，转换在这里
  一次性做掉并有 oracle 测试钉住。朝向靠穷举验证确定，不靠记忆假定——这条管线
  已经因为「让朝向取默认值」吃过 0/20 和 0/16 两次。
- 生产 MJWarp 保持不变（ADR 0003）：gsplat 走独立 backend，不进主线渲染路径。
