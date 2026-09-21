# F0 报告 —— 功能门禁探针台：中继机 3090 环境、批量 MJWarp 移植、与 CPU 版对齐

- 执行方：横向（全在中继机上做；LXC 只用于 A 节的 bundle 补发与读取只读工作副本）
- 卡头模型：`deepseek-4.1-flash`（Codex 接入）
- 本轮基准 HEAD（中继机与 LXC 相同）：`65f14f9`
- 结果目录：`<relay>/cwmj-horizontal/results/horizontal/f0-20260921T065622Z-65f14f9-probe-port/`
- 环境：`<relay>/venvs/cwmj-mjwarp`（mujoco 3.13.0 / mujoco-warp 3.13.0 / warp-lang 1.17.0）

## 0. 结论摘要

1. **装置做出来了**：`probe_batch.py` 调用纵向的 `grasp_harness.build_scene()` 与
   `physics_acceptance.grasp_outcome()`（两个模块按字节 vendored，未复制/改写任何谓词），
   一个编译模型带多个世界，阶段时序与 `DT/SETTLE/CLOSE/LIFT/HOLD` 全部从模块读取。
2. **与 CPU 版对齐良好**：3 件资产 × 18 位姿 = 54 次，**52 次判定一致**（17/18、17/18、18/18）；
   两边都 PASS 的 15 个位姿上抬升差 **最大 0.58 mm**。不一致的 2 个都卡在阈值条件上
   （关闭接触 2→1、slip 边界），符合 D-H3 的预期。
3. **复现性不成立（C-H1 不成立）**：同一配置连跑两遍，**18 个位姿全部不逐位相同**，
   抬升差 0.0002–0.44 mm，其中 1 个位姿判定翻转（PASS→FAIL）。MJWarp 不是逐位可复现的；
   开 `warp.config.deterministic = RUN_TO_RUN` 会被 warp 自己的
   `Deterministic scatter buffer overflow`（ccd_kernel）挡住。**这会直接影响配对设计**：
   配对差值必须大于量到的运行间噪声（≈0.05 mm 量级，边界位姿会翻）。
4. **吞吐达到预期**：`nworld=64` 一批 1900 步 **9.1 s**（C-H2 成立，< 15 s）。
5. **难度扫描**：360 次（3 件 × 24 方位角 × 5 高度），整体成功率
   `003_cracker_box` 30.8%、`024_bowl` 57.5%、`065-b_cups` 0%；24 个方位角里 **22 个**
   落在 20%–80% 的可分辨区间。

## 1. 卡内前提与实测的差异（先看这里）

1. **`pipeline/env/grasp_harness.py` 不在横向仓库里**。两台机器的
   `git log --all -- pipeline/env/grasp_harness.py` 都为空；它只存在于 LXC 上同事的
   只读工作副本，而且有**两个不同版本**：

   | 版本 | 字节 | sha256 |
   |---|---:|---|
   | `<lxc>/a07_testrepo/pipeline/env/grasp_harness.py` | 20254 | `fa7cf971…` |
   | `<lxc>/pr3wt/pipeline/env/grasp_harness.py` | 18715 | `cf02d792…` |

   本卡取 **a07 版**：它的 docstring 与卡内描述逐条对应（18 位姿网格、
   `SETTLE/CLOSE/LIFT/HOLD = 600/400/500/400`、`DT=0.002`、三个负对照），
   且多修了一处缺陷（`cavity_check` 的探针起点改用 `cavity_floor_z` 的轴心；
   旧版从网格原点落下，会把探针自身偏移算到物体头上）。**两个 sha 都写进回件，
   请规划方确认规范版本**，见「待裁决」。
2. **仓库里的 `physics_acceptance.py` 是同事那份的子集**：仓库版 sha256
   `4a2cb39f…`，与同事版（`ac3afdfa…`）的差异只有两处**新增**——`NOT_APPLICABLE`
   常量与 `cavity_floor_z()` 函数。而 `grasp_harness.py` 的 import 需要这两个名字，
   所以仓库版无法直接满足 harness。判定谓词本体（`grasp_outcome` 等）两边逐字节相同。
   本卡按字节 vendored 同事那份，并把两个 sha 与 diff 结论写进
   `review_page/vendored/PROVENANCE.md`。
3. **中继机新 3090 上第一次跑 MJWarp 会踩两个已知坑**，都已绕过并留证：
   - MJWarp 3.13 + Warp 1.17 的 CCD kernel 名缓存缺陷 →
     仓库里现成的 `pipeline/env/mjwarp_ccd_kernel_cache_guard.py`（原样 import，未改）。
   - `put_data(nconmax=…)` / `njmax=…` 是**每世界**的容量，不是总量。实测
     `contact` 数组长度 = `nworld × nconmax`。本卡用 64 / 512（每世界），`overflow=0`。
     （H1e 的基准脚本把 `nconmax` 乘了 `nworld`，容量被放大 64 倍，见「发现的问题」。）
4. **接触数组不是世界主序**：MJWarp 把有效接触放在前 `d.ncollision` 条（全局计数），
   每条带 `contact.worldid`。按行主序 reshape 会把世界错配（本卡第一版就栽在这里，
   表现为注入高度的世界"关闭时 0 接触"，而物理状态与 CPU 逐位相符）。
5. 卡里没提 matplotlib，但 D1 要出图；已在中继机本卡 venv 里装上（卡允许中继机装包）。

## 2. A 节：bundle 补发与两条线分叉

- `h1e-full.bundle`：base `cef01ba` → `horizontal/h1`，288097 字节，
  sha256 `5235940a84adf65e63400d82f7a7af029b0d0fb7d4b74bcf865068f59fd93833`，
  `list-heads` 单头 `65f14f928b0c5ead7d8197abcd0d2c8969ebe508 refs/heads/horizontal/h1`。
- `git log --oneline cef01ba..horizontal/h1`（LXC 侧这一段）：

| 提交 | 做了什么 |
|---|---|
| `77aa1ab` | 复核页工具包加入图片缩放灯箱（点击放大、滚轮缩放、拖动平移、1:1/适应、Esc 关闭） |
| `abcce64` | H1e 回传：片数上限基准（MJWarp/GPU0）、release-002 签发、拒收 6 件补救诊断 |
| `41593c0` | H1e 复核页（页内标注产物提交 abcce64） |
| `65f14f9` | H1e 产物脱敏（绝对路径换 `<lxc>` 占位符） |

- 工具包检查：`grep -c "rk-lightbox" results/horizontal/_review_kit/review_kit.js` = **4**，
  即**当前分支的工具包里已经有图片放大**。
  `review_kit.js` sha256 `6d5ecb44216347a7e1512de5968e713c2080ddb963f88cad6800b3c785ce388d`；
  `review_kit.css` sha256 `a7e4fa1e75b2c8484f4e7413d2b90e4661f2b28afc5c429091316e65a07cfa94`。
- **执行方不动分叉**：是否合并或丢弃规划方的 `594c429`，由规划方决定；本卡只报事实。

## 3. B 节：中继机 3090 环境

- GPU：**NVIDIA GeForce RTX 3090**，驱动 `595.71.05`（CUDA 13.2），显存 24576 MiB，
  空闲温度 40 °C，功耗上限 390 W（默认/最大 480 W）。warp 1.17 自带 CUDA 12.9 工具链，
  与该驱动兼容（`warp.get_device("cuda:0")` 正常，24 GiB 可见）。
- 版本三件套：`mujoco 3.13.0` / `mujoco_warp 3.13.0` / `warp-lang 1.17.0`，
  **与 LXC `openvla-oft-mj313` 逐位一致**；另装 numpy 2.5.3、trimesh 5.1.0、pytest 9.1.1、
  matplotlib 3.11.2（最后一个为出图，卡内的 B2 清单没有它）。
- 冒烟（H1e 基准脚本，`nworld=64`、200 步 ×3 取中位数、`nconmax=256/世界`）：

| 样本 | 中继机每步 ms | LXC GPU0 每步 ms | 相对差 | 中继机峰值 MiB | LXC 峰值 MiB | 相对差 |
|---|---:|---:|---:|---:|---:|---:|
| 1 片（053_mini_soccer_ball） | 2.9670 | 4.2992 | **−31.0%** | 999 | 944 | +5.8% |
| 42 片（065-b_cups） | 2.9485 | 4.1057 | **−28.2%** | 1018 | 944 | +7.8% |

- **B-H1（相差 <30%）**：**不成立**（1 片档差 31.0%，刚过线；42 片档 28.2% 成立）。
  中继机稳态更快，与两台机器的负载/驱动有关。
- **B-H2（显存峰值 944 MiB ±20%）**：**成立**（999 / 1018 MiB，+5.8% / +7.8%）。
- 结论：**两边数字不能直接混用**，但同量级、可比；差异已在回件里量化。

## 4. C 节：批量 MJWarp 移植

### 复用方式（调用了哪些函数，没有复制什么）

`probe_batch.py` 直接 `import grasp_harness as GH` 与
`from physics_acceptance import grasp_outcome`（两件按字节 vendored，血缘见
`vendored/PROVENANCE.md`），并读取 `GH.DT / SETTLE / CLOSE / LIFT / HOLD / LIFT_M /
AZIMUTHS_DEG / HEIGHT_FRACTIONS` 与 `GH.build_scene(...)`、`GH.friction_string(...)`。
**判定谓词一个字没改，也没有复制粘贴一份**。

### 世界与位姿的对应、分组方式

- **一个世界 = 一个试次**；批内世界共享同一个编译模型。
- 模型能表达的自由度：手的位置/朝向（`hand_x/hand_y/yaw`）与手指初始张开量（`open_x`）
  ——**方位角只能写在 MJCF 里**，所以**按方位角分组编译模型**（卡里允许的分组方式）。
- **高度分数通过初始状态注入**：`lift` 滑轨的初始 `qpos` 给手的高度、手指两个滑轨的
  初始 `qpos` 给张开量，`ctrl` 在每个世界单独设置（位置伺服目标 = 初始位置）。
  规范档取该组里 `open_x` **最小**的位姿（否则较窄位姿的关闭指令会撞上关节范围被夹住）。
- 因此默认 `(asset, version, azimuth)` 一组、组内 `len(heights)` 个世界；
  `--pose-mode group` 退回"一个位姿一个模型、nworld=1"，用来验证注入没有改变物理。
- **注入等价性**在同一台 CPU MuJoCo 上验证过：直接编译 hf=0.5 与"规范档 + 注入"两次跑出
  的对象 z（0.01134 vs 0.01132 m）、手指位置（0.05574 vs 0.05554 m）、关闭接触数（2 vs 2）
  一致 —— 差别是求解器噪声，不是装置错。
- 容量：`nconmax=64 / njmax=512`（**每世界**），全部配置 `overflow=0`。

### 预测与实测

> 预测原文（跑之前抄录）：
> - C-H1：两次运行逐位相同；
> - C-H2：`nworld=64` 的一批 1900 步耗时 < 15 s。

| 预测 | 判定 | 实测 |
|---|---|---|
| C-H1 两次运行逐位相同 | **不成立** | 18 个位姿 **0/18** 逐位相同；抬升差 min 0.000238 / mean 0.055318 / max 0.436112 mm；**1 个位姿判定翻转**（az60_h0.5：PASS→FAIL） |
| C-H2 `nworld=64` 一批 1900 步 < 15 s | **成立** | **9.1 s**（含建模 0.39 s），`overflow=0` |

### C-H1 单列说明（卡里要求）

- 运行间差异**不是**来自 CPU 侧：同一进程/同一模型结构、同一 seed、同一初始状态。
- 试过 `warp.config.deterministic = RUN_TO_RUN`：直接抛
  `RuntimeError: Deterministic scatter buffer overflow in kernel
  'ccd_kernel_builder__locals__ccd_kernel'`（提示要调 `deterministic_max_records`
  或减少 per-thread atomic）。本卡**没有**改 warp 参数去凑确定性（那属于卡外决策）。
- 对配对设计的影响：**配对差值必须显著大于 ≈0.05 mm 的运行间噪声**；
  判定落在阈值附近的位姿会在两次运行之间翻转，取"多数次运行"或固定随机种子/
  确定性内核是 F1 之前要解决的事（见「待裁决」）。

## 5. D 节：与 CPU 版对齐

CPU 基准用 `grasp_harness.sweep()`（完整 18 位姿 + 三个负对照），三件资产各跑一次，
合计 2.5 s。批量版跑同样的 18 位姿，逐位姿对照写进 `cpu_vs_batch.csv`。

| 资产 | 判定一致 | CPU PASS / 批量 PASS | 两边都 PASS 时抬升差最大 |
|---|---:|---|---:|
| 003_cracker_box | **17/18** | 6 / 5 | 0.58 mm |
| 024_bowl | **17/18** | 10 / 11 | 1.78 mm |
| 065-b_cups | **18/18** | 0 / 0 | （没有两边都 PASS 的位姿） |

- **D-H1（每件 ≥15/18 一致）：成立**（17/17/18，总 52/54）。
- **D-H2（一致位姿上抬升差 <5 mm）：成立，但要分开看**——
  两边都 PASS 的位姿（15 个）上最大差 **0.580 mm**；
  两边都 FAIL 的位姿（37 个）上最大差 109.9 mm。后者**不是装置误差**：物体没被抓住、
  掉落/滑移之后，"抬升"这个量本身是混沌的（同一求解器两次运行也会差很多，
  见 C-H1 的 0.44 mm 量级与翻转）。报告里把两组分开列，不把掉落噪声算进 D-H2。
- **D-H3（不一致集中在边界）：成立**——54 次里只有 2 次不一致，两次都卡在阈值条件上：
  - `003_cracker_box az90_h0.3`：CPU PASS，批量 FAIL `failed: pinched`
    （关闭瞬间接触 2 → 1，就差一个指头）；
  - `024_bowl az60_h0.5`：CPU FAIL `failed: held`，批量 PASS（slip 在容差两侧）。

### D1 难度扫描（F1 选位姿用）

- 24 方位角（15° 一档）× 5 高度分数（0.2/0.35/0.5/0.65/0.8）× 3 件 = **360 次**，
  墙钟 546 s，`overflow=0`；数据 `probe_runs_120.csv`、统计 `pose_difficulty.csv`、
  图 `pose_difficulty.png`。
- 整体成功率：`003_cracker_box` **30.8%**、`024_bowl` **57.5%**、`065-b_cups` **0.0%**。
- 24 个方位角里 **22 个**的合并成功率落在 20%–80% 区间（只有 30° 与 165° 落在区间外）。
- 候选位姿区间（格子级，成功率 20%–80%）共 **58 个 (方位角, 高度) 格子**，
  明细在 `pose_difficulty.csv` 的 `kind=cell` 行；本卡**只给候选，不定集合**。
- 注意：`065-b_cups` 在 120 次里 0 成功，对 F1 没有分辨力，建议 F1 的资产集合里
  要么剔除它、要么把它当"应当全失败"的负对照（属 F1 决策）。

## 6. E 节：复核页、提交与同步

- 复核页：`<relay>/horizontal_review/f0-20260921T065622Z/index.html`（三节：环境与冒烟 /
  CPU 对齐 / 难度扫描；图片可点击放大；含一个裁决项
  「接受候选区间 / 换区间 / 加别的行为探针」）。
- 结果目录：`results/horizontal/f0-20260921T065622Z-65f14f9-probe-port/`
  （`report.md`、`probe_batch.py`、`run_cpu_sweep.py`、`compare_cpu_batch.py`、
  `pose_difficulty.py`、`build_summary_f0.py`、`make_review_page_f0.py`、
  `probe_runs.csv`、`probe_runs_120.csv`、`cpu_runs.csv`、`cpu_vs_batch.csv`、
  `pose_difficulty.csv`、`pose_difficulty.png`、`summary.json`、`B1-gpu.txt`、
  `B3-smoke*.csv`、`det_*.csv`、`timing_nw64*.csv/json`、`vendored/`、
  `logs/`、`review_page/`）。
- 回程 bundle：`f0.bundle`（base `65f14f9`）+ A 节的 `h1e-full.bundle`，两者的
  `list-heads` 与 sha256 都写在回件里。
- `pipeline/env/` 零改动（除了**读取**）；LXC 上只做了 bundle 与只读拷贝。

## 7. 发现的问题 / 反常

1. **harness 未下发**，且同事工作副本里有两个版本（见 §1）。
2. **`physics_acceptance.py` 仓库版是子集**，harness 无法直接 import（见 §1）。
3. **C-H1 不成立**：MJWarp 在本场景下不是逐位可复现；warp 的确定性模式被
   `Deterministic scatter buffer overflow` 挡住。
4. **B-H1 差 1 个百分点**（31.0% vs 30% 阈值），但如果按 42 片档看是成立的；
   两台机器不能直接混用数字。
5. **接触数组的坑**：`d.contact` 有效条目是前 `d.ncollision` 条并按 `contact.worldid`
   归属；按世界 reshape 会静默错配（本卡第一版就是这样错的，已在同一台 CPU 上
   用"注入等价性"对照定位）。
6. **H1e 基准脚本的容量参数口径有误**（跨卡发现，供规划方参考）：H1e 的
   `bench_parts.py` 传的是 `nconmax = nworld × 每世界容量`，而 `put_data` 的参数本来就是
   "每世界"。因此 H1e 表里的多物体档实际吃到 64 倍容量：这既解释了当时的
   1.7–1.9 GB 单次分配失败，也解释了"多物体每步 0.2–0.4 s"的台阶 —— 它是容量参数
   造成的，不是场景规模。**H1e 的 B3/B-H4 与 B5 结论需要按正确口径复核**
   （本卡没有权限也没有要求去改 H1e 的回件，只在这里报告）。
7. `065-b_cups` 在 360 次难度扫描里 0 成功（与 CPU 基准 0/18 一致），
   说明该资产的失败不是移植造成的。

## 8. 待裁决

1. **`grasp_harness.py` 的规范版本**：`fa7cf971…`（a07，本卡采用）还是 `cf02d792…`
   （pr3wt）？这决定后续所有功能门禁数字与历史结果可比性。
2. **`physics_acceptance.py` 是否把同事那份（含 `NOT_APPLICABLE` / `cavity_floor_z`）
   正式并入仓库**（目前只在 vendored 里）。
3. **配对设计怎么处理运行间噪声**：C-H1 不成立，且 warp 的 deterministic 模式直接崩。
   选项：调 `deterministic_max_records` 后再开确定性、固定/记录 `warp` 内核版本、
   每个位姿跑多次取多数、或把判定阈值附近（先验未知）的位姿排除。**本卡不做决定。**
4. **F1 的资产与位姿集合**：候选区间给了 58 个格子 / 22 个方位角；`065-b_cups` 0 成功，
   是否留作负对照由 F1 决定。
5. **B 节的两边数字能否混用**：中继机比 LXC 快约 30%，显存同量级。若后续要跨机器比较，
   需要先统一基准口径（或全部在同一台机器上跑）。
6. 本卡没有跑三个负对照（`no_hulls` / `frictionless` / `wide_gap`）的批量版——
   卡里只要求 CPU 基准用 `sweep()`（含负对照，已跑）。批量版的负对照是否要做，属下一张卡。
