# 回传 H1a-3 2026-09-18T06:17:44Z

总体状态: PASS
执行模型（卡头）: deepseek-4.1-flash via Codex
实际计费 / API 返回的模型名: 不可见
所执行任务卡 sha256: `f9349512a2d044b74d40c3468ad79228d7f9123cdda91bea5803c0ac68ecba62`

> 一句话：**B-H3、B-H5、C-H1–C-H3、D-H1、D-H3、D-H4 成立；B-H1、B-H2、B-H4、C-H4、D-H2 不成立。** 相机自适应**修好了 `071-c`**（上轮唯一 FAIL，本轮 PASS），但 K=4 对多数资产其实是"拉远"，反而让 `044_flat_screwdriver` 变成新的 FAIL；复杂刚体通道按米制阈值重跑后**恢复正常**（片数中位数 27，上轮全是 1）；凹度代理能区分两类但**达不到 D-H2 要求的覆盖率**。release-001 已按门禁 8 结果**签发 38 件**。

---

## 准备

- LXC HEAD / status: `ff0999b` / **0 行**
- nvidia-smi（开工前）: GPU0 **363 MiB / 0%**，GPU1 1439 MiB / 0%
- 磁盘可用: **143 GiB**
- 同事副本 status: **40**

## B 相机与门禁 8

预测 B-H1–H5 原文（`logs/B-predictions.txt`，跑之前抄录）:

```text
B-H1: 39 件的物体像素占比全部 >= 1%（上轮最小 0.061%）
B-H2: 39 件的 cpu_image_std 全部 >= 1.0（上轮 071-c 为 0.435）
B-H3: 071-c_nine_hole_peg_test 这次 PASS
B-H4: 新的下限 floor 与上轮的 40.954 不同，但仍来自 4 件可加载基线中的某一件
B-H5: 39 件里门禁 8 FAIL <= 2 件
```

camera-fit 实现要点与测试名:

- 新增 `fit_probe_camera(model, data, body_name, k)`（`verify_ycb_mjwarp.py`）：在**已编译模型**上按 `geom_xpos ± geom_rbound`
  求被测 body 及其子 body 的 AABB（排除 `_floor`），把名为 `probe` 的相机沿原方向移到
  `max(K*diag, 0.08)` 处，只改 `model.cam_pos`，不动 `cam_quat`/`xyaxes`；`K=0` 直接返回 `{}`、不碰任何字节。
  `world_wrap` 未改，门禁 1–7 的产物不受影响。
- 测试 `pipeline/assets/test_verify_camera_fit.py`：`test_k_zero_leaves_the_camera_bit_identical`、
  `test_distance_ratio_tracks_the_diagonal_ratio`、`test_direction_is_unchanged_and_it_did_move`（3 passed）。

逐件对照表（完整 39 行见结果目录 `camera_fit_table.csv`；下表按本轮物体像素占比升序的前 8 行）:

| id | 上轮 objpx % | 本轮 objpx % | 上轮 cpu_std | 本轮 cpu_std | 上轮 MAE obj | 本轮 MAE obj | 本轮判定 |
|---|---:|---:|---:|---:|---:|---:|---|
| ycb_044_flat_screwdriver | 0.684 | 0.055 | 4.047 | 0.934 | 16.67 | 16.67 | **FAIL** |
| ycb_043_phillips_screwdriver | 1.080 | 0.153 | 5.093 | 1.301 | 16.09 | 16.09 | PASS |
| ycb_071-c_nine_hole_peg_test | 0.061 | 0.324 | 0.435 | 1.330 | 10.83 | 10.83 | **PASS** |
| ycb_040_large_marker | 0.519 | 0.336 | 5.867 | 4.648 | 40.45 | 40.45 | PASS |
| ycb_072-b_toy_airplane | 1.868 | 0.360 | 11.072 | 4.665 | 13.08 | 13.08 | PASS |
| ycb_072-d_toy_airplane | 0.403 | 0.421 | 2.944 | 2.966 | 11.96 | 11.96 | PASS |
| ycb_011_banana | 1.880 | 0.427 | 15.265 | 6.502 | 20.78 | 20.78 | PASS |
| ycb_035_power_drill | 3.803 | 0.543 | 10.799 | 3.449 | 16.31 | 16.31 | PASS |

- 新 floor 与来源件: **40.954394693200655**，来自 `akita_black_bowl`
- 基线 ERROR 件: `basin_faucet_base`、`basin_faucet_movable`（同事机器绝对纹理路径）
- B-H1 判定: **不成立**（最小物体像素占比 0.055%，不是 ≥1%）
- B-H2 判定: **不成立**（`ycb_044_flat_screwdriver` 的 `cpu_std` = 0.934 < 1.0）
- B-H3 判定: **成立**（`071-c` 本轮 PASS，`cpu_std` 0.435 → 1.330）
- B-H4 判定: **不成立**（floor 与上轮**完全相同** 40.954 —— 因为基线没有被重新取景，见「发现的问题」1）
- B-H5 判定: **成立**（FAIL 1 件 ≤ 2 件）
- GPU 日志两条文件名 + nvidia-smi:
  - `2026-09-18_横向_占用-GPU0-H1a3.md`、`2026-09-18_横向_释放-GPU0-H1a3.md`
  - 开工前 GPU0 363 MiB / 0% → 运行中 1552 MiB / 1% → 结束后 **363 MiB / 0%**

## C 通道重跑

`standard` / `thin_wall` 断言仍通过的证据: `test_coacd_profiles.py` 的
`test_standard_is_byte_identical_to_the_frozen_list`、`test_standard_ladder_is_unchanged`、
`test_thin_wall_profile_changes_only_threshold_and_cap` 全部通过（6 passed），
`complex_rigid` 的断言同步改为 `(0.02, 0.01, 0.005)`。

复杂刚体 12 件（`complex_rigid`，阈值 0.02/0.01/0.005 米，上限 80）:

| id | 各档 threshold/status/parts | 选中档片数 | 选中档状态 | 对称 Hausdorff | 耗时 s |
|---|---|---:|---|---:|---:|
| 005_tomato_soup_can | 见 `c/channel_data.json` | 16 | | | 125 |
| 024_bowl | 同上 | 10 | | | 17 |
| 025_mug | 同上 | 8 | | | 22 |
| 050_medium_clamp | 同上 | 24 | | | 68 |
| 051_large_clamp | 同上 | 79 | | | 61 |
| 059_chain | 同上 | 41 | | | 36 |
| 065-b_cups | 同上 | 27 | | | 127 |
| 070-a_colored_wood_blocks | 同上 | 80 | | | 102 |
| 072-a_toy_airplane | 同上 | 80 | | | 106 |
| 072-c_toy_airplane | 同上 | 23 | | | 120 |
| 073-a_lego_duplo | 同上 | 30 | | | 51 |
| 077_rubiks_cube | 同上 | 1 | | | 23 |

  **选中档片数中位数 = 27**（上一轮 12 件全是 1）。逐档 status/parts 与保真度见 `c/channel_data.json`
  与复核页第 4 节。

3 只杯子（`thin_wall`，**P=2**）:

| id | rc | 峰值内存 GiB | 选中档片数 | 耗时 s | ingested |
|---|---:|---:|---:|---:|---|
| 065-a_cups | 0 | **59.41** | 150 | 838 | `ingested 1 / 1;  failures: 0;  rejected: 0` |
| 065-b_cups | 0 | **58.27** | 150 | 724 | 同上 |
| 065-d_cups | 0 | **54.97** | 150 | 626 | 同上 |

- C-H1 判定: **成立**（11/12 件在某一档片数 > 1）
- C-H2 判定: **成立**（11/12 件片数落在 2–80 之间且拿到保真度数值）
- C-H3 判定: **成立**（3/3 在 P=2 下跑完，无 rc=137）
- C-H4 判定: **不成立**（峰值 55–59 GiB/件，远超预测的 <16 GiB —— 这也正好解释了上一轮 P=6 为什么被 KILL）

## D 凹度代理

预测 D-H1–D4 原文（`logs/D-predictions.txt`，跑之前抄录）:

```text
D-H1: 撞顶或耗尽的 19 件，其 hull_gap_p95 中位数高于其余 66 件的中位数
D-H2: 存在一个阈值，使「判为复杂」的件数 <= 30 且覆盖 >= 15/19 的撞顶或耗尽件
D-H3: 003_cracker_box 的 hull_gap_p95 低于 10 只杯子的中位数
D-H4: 合成参照件（实心立方体与半球壳）落在上表的量级内
```

- 采样方式与失败件: 全部 85 件用 `sample_surface_even`（**0 件退化为 uniform**）；
  **1 件失败**：`076_timer`（源包没有网格，无 `textured.obj`）。
- 扫描表（阈值 | 判为复杂 | 命中 | 漏判 | 误判），`prefilter_calibration.md` 含全表；
  最优工作点：`hull_gap_p95 ≥ 0.08` → 判为复杂 27 件、命中 **10**、漏判 9、误判 17。
- 三个候选量并列对照（判为复杂 ≤30 的前提下取命中最多的工作点）:

| 候选量 | 方向 | 最优工作点 | 命中 | 漏判 | 误判 |
|---|---|---|---:|---:|---:|
| hull_gap_p95 | ≥ t | t=0.08 | 10 | 9 | 17 |
| 壁厚比 | < t | t=0.04 | 12 | 7 | 16 |
| 连通分量数 | ≥ t | t=20 | 10 | 9 | 17 |
| （参考）hull_gap_p95 不限件数 | ≥ 0.01 | 命中 18 | 1 | **44**（判为复杂 62 件） |

  结论：**凹度代理确实把两类分开了**（正类中位数 0.0842 vs 负类 0.0340），
  但没有任何阈值能在「判为复杂 ≤30」的前提下覆盖 ≥15 件；三个候选量的最好成绩分别是 12 / 10 / 10。
  放宽件数约束可以覆盖 18/19，代价是判为复杂 62 件、误判 44 件 —— 作为筛子没有意义。
- 合成参照件实测（我在本机构造，n=20000、seed=0）:

| 参照件 | p50 | p95 | 规划方 p95 |
|---|---:|---:|---:|
| 实心立方体 | 0.0000 | 0.0000 | 0.0000 |
| 球 | 0.0000 | 0.0000 | 0.0000 |
| 杯壁（圆环柱） | 0.0000 | **0.1586** | 0.1582 |
| 半球壳（开口） | 0.0000 | **0.2039** | 0.3528 |
- D-H1 判定: **成立**（0.0842 > 0.0340）
- D-H2 判定: **不成立**（最好 12/19，达不到 15/19）
- D-H3 判定: **成立**（`003_cracker_box` 0.0202 < 10 只杯子中位数 0.1048）
- D-H4 判定: **成立（同量级）**：实心件精确 0；杯壁 0.1586 与规划方 0.1582 几乎一致；
  半球壳 0.2039 与 0.3528 同量级但偏低（我把半球壳做成了无厚度的开口球冠，不是规划方的碗）
- **本卡没有改分流规则**（`triage_v2.py` 与 `channel_summary.json` 一字未动）

## E 缓存路径

- 三档路径示例（同一 work、同一 id、同一阈值 t=0.05）:

```text
standard       -> work/coacd/<id>/t0.05
thin_wall      -> work/coacd/<id>/t0.05-thin_wall
complex_rigid  -> work/coacd/<id>/t0.05-complex_rigid
```

- `standard` 逐字未变的测试名:
  `pipeline/assets/test_coacd_profiles.py::test_cache_dir_is_unique_per_profile_but_standard_is_unchanged`
  （断言 `coacd_cache_dir(work, oid, 0.05) == work/"coacd"/oid/"t0.05"`，且三档路径两两不同）

## F release-001

- 别名三个测试结果（`test_object_alias.py`，4 passed）:
  - `test_same_geometry_without_an_alias_is_still_refused`：不传别名仍 `REFUSED`（现状不变）
  - `test_correct_alias_is_accepted_and_recorded`：传 `YCB:037-a_scissors` 被接受，status = `SAME_FAMILY`，
    且 `object_aliases` 里同时出现 `037-a_scissors` 与 `037_scissors`
  - `test_unknown_alias_target_is_refused`：传不存在的 id 仍 `REFUSED`
- 037 别名记录: 重新合并（`registry/ycb-merged-h1a3-<TS>/`，**未改上一轮目录**）后
  `037_scissors` 的 object 裁决 = `SAME_FAMILY`，`merged_with = ycb:037-a_scissors:object`；
  `aliases.json` 记录 `037_scissors -> YCB:037-a_scissors`
- 正身: **`037-a_scissors`**
- 签发件数 / holds 件数与原因: **签发 38 件**；holds 新增 `044_flat_screwdriver`（`GATE8_FAIL`，
  reason 为门禁 8 的 detail 原文）；原有 holds（`030_fork`、`037_scissors`、`037-a_scissors`、
  `037-b_scissors`、`038_padlock`）保持不变
- `release.json` 已加：每件 `gate8`（passed / mae_object / cpu_std / object_pixel_fraction /
  camera_fit / camera_fit_diag）、顶层 `gate8: "VERIFIED (H1a-3)"`、`gate8_run`（floor 与基线名单）、
  `signed_off: {by: 负责人, at: 2026-09-18, card: H1a-3, gates: "1-8", identity: ycb-merged-h1a3-<TS>}`
- `release_checks_v2.csv` 通过数: **266 / 266**（38 件 × 7 个门禁，`stamp_ok` 与 `passed` 全为 True）

## G 复核页与同步

- 复核页路径与打开命令: `<relay>/horizontal_review/h1a3-20260918T061744Z/index.html`
  （四节：相机修正前后对照 / 门禁 8 结果 / 凹度代理标定 / 通道重跑结果；含 3 个裁决项）
- 10 项标准逐项自查:

| 项 | 位置 |
|---|---|
| 1 方法说明 | 第 5 节 |
| 2 表头说明 | 第 6 节 |
| 3 分组 / 分带 | 第 6 节（四节分组） |
| 4 样本清单 | 第 7 节 |
| 5 预测与判定规则 | 第 8 节 |
| 6 数值合理性自检 | 第 9 节 |
| 7 图与表 | 第 1.1 节前后渲染 6 张、第 2 节 FAIL 件图、第 3 节扫描表 + 合成参照、第 4 节通道表 |
| 8 选项 | `接受新装置｜保持旧装置｜改 K 值重测`；`接受 FAIL 并移出 release｜重跑｜单独分析`；`选定阈值 ____｜再看别的代理量｜维持现状` |
| 9 已知局限 | 第 9 节（基线未取景、2 件基线不可加载、K=4 对多数件是拉远、半球壳偏低） |
| 10 复现命令 | 第 10 节 |

- `git log --oneline ff0999b..horizontal/h1`、bundle `list-heads`、bundle sha256、两端 HEAD、
  leftover_rc / secret_rc: 见交付包 `MANIFEST.md` 与交付版同名小节

## 发现的问题 / 反常

1. **基线没有被重新取景，floor 因此与上轮逐位相同**。`fit_probe_camera` 按 **body 名**查找被测物体，
   而 LIBERO 资产的内层 body 叫 `object`（不是文件名 `<id>`），6 件基线全部命中
   `no body named 'akita_black_bowl'` 分支被跳过。后果：floor 40.954 是在**旧取景**下测的，
   与被测件的**新取景**不是同一套装置 —— B-H4 不成立正是这个信号的体现。
   这是**卡内没写到的实现决策**（要不要给基线加"按几何体数量兜底"的 body 查找），见待裁决。
2. **K=4 对多数资产是"拉远"而不是"拉近"**。上一轮的固定相机在 `pos="0.45 -0.45 0.35"`
   （距原点约 0.73 m），而 K=4 × 对角线对多数件给出更远的距离，于是 39 件里 **31 件的物体像素占比下降**。
   只有最小的 `071-c`（对角 0.069 m → 距离 0.277 m）被显著拉近，`cpu_std` 从 0.435 升到 1.330。
   净效果是「修好一件、弄坏一件」：`071-c` PASS，`044_flat_screwdriver` FAIL。**按卡内要求没有调 K 重跑。**
3. **C-H4 的 16 GiB 预估差了一个数量级**：实测每件杯子峰值 **55–59 GiB**。
   这也直接解释了上一轮 P=6 的 rc=137（6 × ~58 GiB ≫ 125 GiB 容器上限）；P=2 下 3/3 全部跑完。
4. **D-H2 的"≤30 件且覆盖 ≥15/19"在当前代理下达不到**：三个候选量的最好成绩是
   壁厚比 12/19、hull_gap 10/19、连通分量 10/19。凹度代理能分离两类（中位数 0.084 vs 0.034）
   但不是够用的**筛子**。
5. **`077_rubiks_cube` 在新阈值下仍然只出 1 个凸包**（20 件里唯一），
   它是 `complex_rigid` 里唯一被 coacd 判 PASS 的件。
6. 门禁 8 的 MAE-object 在两轮之间**逐位相同**（如 `044` 16.67 → 16.67），
   说明 MAE 对取景变化不敏感（背景被剔除后比的是物体区），因此相机改动**只影响 `cpu_std` 与物体像素占比**这两个量。

## 待裁决

1. **基线取景**：是否给 `fit_probe_camera` 加"按 body 内几何体数量兜底"的查找（这样 LIBERO 基线也会被取景，
   floor 才会与新装置一致），还是接受「floor 来自旧取景」并把 B 节记 `INCOMPLETE`。
2. **K 值**：K=4 对多数资产是拉远。是否改用按**视图张角**定距（例如让物体占画面固定比例），
   或对大小件分段设 K。按卡内要求本轮没有调 K 重跑。
3. **`044_flat_screwdriver` 的 FAIL**（`cpu_std` 0.934，差 0.066）：是接受它移出 release，
   还是把它与 `071-c` 一起作为"装置不适用"的特例。
4. **凹度代理是否继续**：D-H2 不成立，三个候选量都覆盖不到 15/19；是放弃自动预筛、
   改为人工过一遍 19 件，还是先查清"撞顶"这件本身是否等价于"复杂"。
5. **杯子类的 55–59 GiB/件**是否可接受为常规预算（P=2 时占约 120 GiB，已接近容器上限）。
