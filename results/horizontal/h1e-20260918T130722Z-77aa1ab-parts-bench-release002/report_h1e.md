# H1e 报告 —— 片数上限基准（MJWarp/GPU0）+ release-002 签发 + 拒收 6 件补救诊断

- 执行方：横向（中继机 → LXC），卡头模型 `deepseek-4.1-flash`（Codex 接入）
- 基准 HEAD：`77aa1ab`（见「偏差」第 1 条）；本卡 `pipeline/` 零改动
- 结果目录：`<lxc>/cwmj-horizontal/results/horizontal/h1e-20260918T130722Z-77aa1ab-parts-bench-release002/`

## 0. 结论摘要

1. **42 不是成本拐点**：单物体 1→150 片，`nworld=64` 下每步耗时 4.02–5.79 ms（全区间 1.44×），
   显存峰值恒为 944 MiB。**片数在这段区间里对步进成本没有可分辨影响**。
2. **真正的台阶在多物体同场**：同一世界放 4 件 ≈ 8 件 ≈ 330–390 ms/步（相对单片约 76–91×），
   且与副本数、与片数几乎无关，而随 `nconmax` 近似线性 —— 说明它被 MJWarp convex narrowphase
   的容量缓冲主导，**不能当作真实场景的步进代价**。
3. **容量参数的硬限制**：门禁 8 用的 `nconmax = nworld × 512` 在 4/8 物体同场时直接失败
   （需要一次性分配 1.7–1.9 GB），而 GPU0 当时空闲约 23 GB；384/256/128 都能跑通。
4. **release-002 已签发**：`status: SIGNED`，在册 44 件（release-001 的 39 + 裁决放行 5）、
   holds 11 件；44 + 11 = 55 与 H1b-3 分诊 v3 的 `ADMITTED_STANDARD` 件数一致；
   44 件 × 7 项旧戳核验 308 行全部通过。
5. **拒收 6 件**：实际是 4 件数值凸修复超限 + 1 件碎片 + 1 件源包损坏。修复限值放宽到 0.01
   **一件也救不回来**；放宽到 0.02 能救回全部 4 件，最坏情形碰撞体与视觉网格差 0.33 mm。
   碎片件（072-e 的 4 顶点退化片）丢掉后双向距离 p95 变化 ≤ 0.0005 mm。

## 1. 偏差与前提（先看这里）

1. **卡内基准 sha `594c429` 在仓库里不存在**：`git cat-file -t 594c429` 返回
   `fatal: Not a valid object name`。19 号交付后两端 HEAD 是 `77aa1ab`，
   故以 `77aa1ab` 为基准执行，bundle 也以它为 base。**未改动任何已有提交。**
2. **50–60 分钟 GPU 占用通知写成 20 分钟**：卡里要求「提前写明连续占用 30–60 分钟」，
   实际 B 节 22 个配置跨了 81 分钟（13:11Z→14:33Z），因为多物体档每个配置要 3–4 分钟
   （最初用 512 容量时的档直接失败重跑）。释放通知已按实际时间写入 `<lxc>/team_log/`。
3. **卡里写的样本 `065-e_cups`/`065-f_cups`（150 片，h1a3 薄壁）不存在**：h1a3 薄壁档只有
   `065-a_cups`、`065-b_cups`、`065-d_cups`。改用实际存在的 `065-a_cups`、`065-d_cups`（同为 150 片），
   并在 `bench_parts.csv` 的 `source_dir` 里留了来源。
4. **卡里对拒收 6 件的分组不对**：`MJCF_DEGENERATE_PART` 只有 `072-e_toy_airplane` 一件；
   `073-f_lego_duplo` 实际是 `COACD_REPAIR_REFUSED`（与三件杯子同类）。本报告按**实际拒收码**分组，
   两类数据都给了。
5. **release-001 的 `044_flat_screwdriver` 记录缺 `manifest_rel`**（H1a-4 遗留）：
   C 节按 registry 搜索回填了 manifest 指针，回填依据写在新 `release.json` 的
   `manifest_resolved_by` / `backfilled_by` 字段里，**没有改 release-001 本身**。
6. `065-b_cups` 在 registry 里有两份 manifest（标准档 42 片 / 薄壁档 72 片，后者 coacd 门禁本就不过）。
   C 节按「与签发记录自带的门禁结论一致」选 manifest，选择规则写在 `sign_release_002.py::resolve_manifest`。
7. 折线图与 D 节柱图用**同事 `openvla-oft-mj313` 环境里的 matplotlib** 渲染（只读使用，未装包），
   因为横向 venv `<lxc>/venvs/cwmj-assets` 没有 matplotlib。

## 2. B 节：片数上限基准

完整表与判定见 `bench_summary.md`，原始逐配置数据见 `bench_parts.csv` / `bench_parts.json`，
图中拐点见 `bench_parts.png`。

- **方法**：CPU 编译 → `mjw.put_model` → `nworld=64`、`nconmax=njmax=nworld×256`，
  预热 20 步，计时 200 步 × 3 取中位数；显存用 20 Hz 后台采样 `nvidia-smi -i 0`，
  记录跑前基线 / `put_data` 后 / 步进峰值。多物体用 `MjSpec.attach`（`copy_during_attach=True`）
  复制，副本按 1.5×水平尺寸的网格错开摆放、初始不重叠，生成的 world XML 存档在 `logs/specs/`。
- **接触数口径**：MJWarp 的 `Data` 没有 `ncon` 字段，取 `Data.ncollision` 的 64 世界均值
  （broadphase 碰撞计数，不等价于 MuJoCo 的 `ncon`）。CSV 里 `contact_field=ncollision`。
- **单物体**：1/2/8/19/22/42/72/80/150 片的每步耗时 4.02–5.79 ms，显存峰值 944 MiB（全部相同），
  22 个配置 `finite=True`。
- **多物体**：8 片 ×4 = 386.6 ms、8 片 ×8 = 382.0 ms；42 片 ×4 = 332.7 ms、×8 = 345.7 ms；
  80 片 ×4 = 329.3 ms、×8 = 330.1 ms。
- **容量探测**（`logs/capacity_probe.txt`）：`cups_x1` 在 512 下 PASS（1.59 s/20 步）；
  `cups_x4` 在 512 下 ERROR（`Failed to allocate 1711276032 bytes`），384/256/128 PASS
  且 20 步耗时 10.7 / 7.1 / 3.6 s（近似线性）；`wood_blocks_x8` 同样 512 失败、其余 PASS。
- **预测对照**：B-H1 不成立（非单调，1.44× 全程噪声级）；B-H2 成立（42→80 = 1.037×）；
  B-H3 成立（150 片峰值 944 MiB < 8 GiB）；B-H4 不成立（8 件 ≈ 单片 76–91×，不是 4–8×）。
- **B5 建议表**（不下结论）：定 42 = 4.177 ms/步、944 MiB、8 件同场 382 ms；
  定 80 = 4.331 ms/步（1.04×）；定 150 = 4.274 ms/步（1.02×）。
  收益 A（隔离区新回收，按现有产物最省片数统计）= **0 件**（隔离理由不是片数上限，是
  THIN_WALL / COMPLEX_RIGID / INTERACTIVE / SIMPLE_RIGID）；
  收益 B（现有 >42 片产物可用）= 80 档 4 件、150 档 6 件（详见 `bench_summary.md`）。

## 3. C 节：release-002 签发

- 裁决文件 `<verdicts-h1b3-20260918T115524Z-2026-09-18T12-56-41-358Z.json>`
  （sha256 `c681e650…5b60`）由 `sign_release_002.py` **脚本解析**：放行 5 件
  （`048_hammer`、`065-b_cups`、`065-g_cups`、`065-h_cups`、`065-j_cups`）、
  继续保留 6 件（`005_tomato_soup_can`、`050_medium_clamp`、`059_chain`、
  `070-a_colored_wood_blocks`、`072-a_toy_airplane`、`077_rubiks_cube`），
  分诊规则「接受新规则」、release-002「同意签发」。
- 产物：`<lxc>/embodied-data/release/ycb/release-002/`（从 draft 复制后修改，
  **draft 原样保留**）。`status: SIGNED`；`signed_off = {by: 负责人, at: 2026-09-18T12:56:41.358Z,
  card: H1e, verdicts_file, verdicts_sha256, gates: 1-8}`。
- **在册 44 件**（release-001 的 39 + 放行的 5）；**holds 11 件**（原 5 件：
  `030_fork`、`037_scissors`、`037-a_scissors`、`037-b_scissors`、`038_padlock`
  + 继续保留 6 件）。`050`、`059` 保持 `ARTICULATED_CANDIDATE`；
  `005`、`070-a`、`072-a`、`077` 增加 `HOLD_PENDING_H4`；**未改任何门禁结果与产物**。
- **44 × 7 = 308 行旧戳核验全部通过**（`release_checks_v4.csv`，0 不通过）；
  44 + 11 = 55 = 分诊 v3 的 `ADMITTED_STANDARD` 件数。
- 进出逐件依据（含 note 原文）见 `release_002_diff.md`。

## 4. D 节：拒收 6 件补救诊断（只出数据）

### D1 数值凸修复超限（4 件，不是 3 件）

`repair_refusals.csv` / `repair_limits.md`（原始 JSON 由脚本从日志正则解析）：

| 资产 | 被拒片 | scale m | raw 顶点 | rel_vol_gap / 限 | rel_area_gap / 限 | surface_gap/scale / 限 | surface_gap mm |
|---|---|---:|---:|---|---|---|---:|
| `065-a_cups` | part_007 | 0.028427 | 501 | 1.70e-11 / 1e-6 | 1.09e-12 / 1e-4 | 0.011072 / 0.005 | 0.3148 |
| `065-d_cups` | part_030 | 0.028257 | 222 | 1.29e-10 / 1e-6 | 1.47e-12 / 1e-4 | 0.011695 / 0.005 | 0.3305 |
| `065-i_cups` | part_022 | 0.023391 | 306 | 1.39e-10 / 1e-6 | 3.10e-13 / 1e-4 | 0.010790 / 0.005 | 0.2524 |
| `073-f_lego_duplo` | part_022 | 0.013844 | 270 | 2.14e-11 / 1e-6 | 9.07e-13 / 1e-4 | 0.015795 / 0.005 | 0.2187 |

- 4 件的唯一违反项都是 `surface_gap_over_scale`；体积/面积相对差比限值小 6–8 个数量级（纯数值噪声）。
- 只放宽 `surface_gap_over_scale`：**0.01 → 0 件由拒转受；0.02 → 4 件全部由拒转受**，
  此时最坏 `surface_gap` = **0.33 mm**（0.02 × scale ≈ 0.00028–0.00057 m 的允许差值下实测值）。
- 卡里的 0.01 档救不回任何一件，是因为实测值都落在 0.0108–0.0158。
- **D-H1 成立**（4 件全在 0.005–0.02）；**D-H2 不成立**（scale/mean = 1.022 / 0.839 / 0.524 / 0.634，
  被判据 `scale/mean < 0.75` 卡掉；`065-a_cups` 的被拒片甚至**大于**该资产平均片尺寸，
  分位 61.9%）。被拒的不是"小片"，而是 CoACD 在 42 片上限下**恰好落在阈值边缘**的片。
- 注：产物目录里存的是修复后的分片，顶点数与日志里的 `raw_vertices` 不同，被拒片用
  bbox 对角线最近匹配定位（`rejected_part_match` 列写明匹配方式与误差）。

### D2 碎片件（1 件）

`072-e_toy_airplane` 被 MuJoCo 拒绝：`mesh volume is too small: ycb_072-e_toy_airplane_col025`。
两轮日志（h1b2 / h0y）点名的是**同一个 4 顶点 4 面退化片**（体积、bbox 逐位相同，
只是编号次序不同：`col025` / `col016`）：

- 体积 3.25e-07 mm³，占整体 1.5e-09%；bbox `[0.0263, 0.0042, 0.0183]` mm。
- 丢弃前后双向距离 p95：3.0573 → 3.0573 mm（变化 0.0000 mm）与 3.0387 → 3.0393 mm（0.0005 mm）。
- **D-H3 成立**（变化 < 1 mm）。

### D3 `076_timer`

本地源包 `<lxc>/embodied-data/archives/ycb/google_16k/076_timer_google_16k.tgz` 只有 **45 字节**：
合法 gzip 头、`tar tzf` 0 条目（同目录正常包 6.5–11.7 MB、7 条目、含 `textured.obj`）。
sha256 `f7ae1992…e555`，mtime 2026-09-16 16:23。本地清单只有 `google_16k` 一种分辨率
（管道取包的 URL 规则 `<lxc>/cwmj-horizontal/pipeline/assets/ingest_ycb.py` 的 `YCB_URL`）。
**结论：本地不可救，只能重新下载该包**（下载不在本卡范围内）。证据：`evidence/D3-076_timer.txt`。

## 5. 产物清单（结果目录）

`report.md`、`bench_parts.py`、`run_bench.py`、`capacity_probe.py`、`bench_summary.py`、
`bench_parts.csv`、`bench_parts.json`、`bench_summary.md`、`bench_parts.png`、
`sign_release_002.py`、`release_checks_v4.csv`、`release_002_diff.md`、
`repair_limits.py`、`repair_refusals.csv`、`repair_limits.md`、
`degenerate_parts.py`、`degenerate_parts.csv`、`degenerate_parts.md`、
`make_review_page_h1e.py`、`samples_b2.json`、`samples_b3.json`、
`verdicts-h1b3-*.json`、`logs/`（`bench.log`、`driver.log`、`capacity_probe.txt`、
`gpu_snapshots.txt`、`per_config/`、`specs/`）、`review_page/`。

## 6. 待裁决

1. **`max_part_count` 定多少**：42（维持）/ 80 / 150 / 再测别的配置。
   数据支持「42 不是成本拐点」，但本卡没有测「多物体 + 小 `nconmax`」的组合，
   也没有测真实任务场景（多物体 + 机械臂）的成本。
2. **`surface_gap_over_scale` 是否放宽到 0.02**（0.01 无效果）：放宽后 4 件收回，
   最坏碰撞体外扩 0.33 mm。是否值得，需要与纵向共评。
3. **`072-e_toy_airplane` 是否改为「丢弃退化片后重跑」**（实测 p95 变化 ≤0.0005 mm）。
4. **`076_timer` 是否重新下载源包**（需要网络授权，本卡未做）。
5. **capacity 参数是否纳入门禁 8 的默认值**：现在门禁 8 的 `nconmax=nworld×512`
   在多物体场景下会直接失败，建议至少写成「按场景自适应」。
6. `release-002` 已按裁决签发；如需复议在册 44 / holds 11 的名单，请出具新的裁决文件。

## 7. 复现命令

见 `review_page/index.html` 第 10 节（含基准、签发、两类诊断的完整命令行）。

## 8. 环境

- LXC：`<lxc>/cwmj-horizontal`（分支 `horizontal/h1`），同事副本 `<lxc>/ConvexWarp-MJ`
  status 全程 40（无改动）。
- GPU：只用 GPU0；基线进程是同事常驻 `w3_gs_service.py`（pid 440268，约 348 MiB）；
  全程未碰 GPU1。开跑前后与每个配置后都采了 `nvidia-smi`（`logs/gpu_snapshots.txt`），
  没有出现不属于本卡的新进程。
- 环境 B（只读）：`mujoco 3.13.0 / mujoco_warp 3.13.0 / warp 1.17.0`。
- 团队日志：占用 `2026-09-18_横向_占用-GPU0-H1e.md`、释放 `2026-09-18_横向_释放-GPU0-H1e.md`。
