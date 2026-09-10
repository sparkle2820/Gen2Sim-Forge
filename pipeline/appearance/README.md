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

Survey S0 的位姿/真实光栅化校准由 `s0_gsplat_alignment.py` 负责。最终 7 帧运行的
关键点误差 p50/p95/max 为 `0.088929/0.137395/0.164365 px`，三种负控均未通过
正例门，53 个清单内文件经独立重算没有哈希差异。它使用项目自写的解析式非对称
校准靶，只证明相机/光栅坐标约定，不声称产生了 S3 资产。

⚠️ P1 真实资产没有跑过。不要把 S0 的解析校准结果读成「外观资产管线可用」——
它没有 producer、真实物体 GS、画质 QA 或训练闭环证据，P1/S3 仍是 `INCOMPLETE`。

## 设计约束

- 渲染器只收 detached 的值，**不收模拟器或环境对象**（`appearance_renderer.py`）。
  这样外观后端不可能反过来改物理状态，也就不可能出现「看起来是渲染问题、实际
  改了 qpos」这类需要重跑全部成绩才能排除的耦合。
- `appearance_gsplat_adapter.py` 是纯 NumPy 的相机边界：MuJoCo/OpenGL 的
  camera-to-world 是 +X 右、+Y 上、视线沿 −Z，跟 gsplat 的约定不同，转换在这里
  一次性做掉并有 oracle 测试钉住。朝向靠穷举验证确定，不靠记忆假定——这条管线
  已经因为「让朝向取默认值」吃过 0/20 和 0/16 两次。
- 生产 MJWarp 保持不变（ADR 0003）：gsplat 走独立 backend，不进主线渲染路径。
