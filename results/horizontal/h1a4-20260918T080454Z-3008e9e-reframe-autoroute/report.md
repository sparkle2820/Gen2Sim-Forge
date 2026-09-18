# 回传 H1a-4 2026-09-18T08:04:54Z

总体状态: PASS
执行模型（卡头）: deepseek-4.1-flash via Codex
实际计费 / API 返回的模型名: 不可见
所执行任务卡 sha256: `bb3f6561b794d0975a494de45806a58da274282cc4bbbd360f95117cf08979b8`

> 一句话：**B-H1–B-H6、C-H1–C-H4 全部成立。** 取景按真实 AABB + 视角定距重做后，4 件基线全部被取景（floor 由 40.954 变为 **40.179**）、39 件**零 FAIL**，`044_flat_screwdriver` 与 `071-c_nine_hole_peg_test` 都 PASS（兜底重渲只在 `044` 触发一次）；按结果分流在 3 件端到端上验证通过。release-001 已按本轮结果更新（**39 件在册**，`044` 从 holds 移回）。

**上一轮的错误修正**：上一轮回传的三轮摘要表把"本轮"列填成了旧值（`camera_fit_table.csv` 本身是对的）。本轮所有表格的每一列都用脚本从对应轮次的 JSON 现读，并用算术自检断言"本轮列 == 本轮 JSON"（`self-check mismatches: []`）。

---

## 准备

- LXC HEAD / status: `3008e9e` / **0 行**
- nvidia-smi（开工前）: GPU0 **363 MiB / 0%**，GPU1 1439 MiB / 0%
- 磁盘可用: **143 GiB**
- 同事副本 status: **40**
- 备注：上轮 `horizontal_runs/h1a3-*/worlds/` 目录本身是空的（上轮实际用的是同目录的 `worlds.list`，指向 H1b-2 派生目录里的原始世界文件）。本轮沿用 `worlds.list`（39 条），并把 `baseline_worlds/` 与 `baseline_src/` 复制进本轮 run 目录。

## B 取景与门禁 8

预测 B-H1–B-H6 原文（`logs/B-predictions.txt`，跑之前抄录）:

```text
B-H1: 4 件可加载的基线全部被取景（camera_fit_skipped 不出现在这 4 件上）
B-H2: 39 件的物体像素占比全部 >= 1%（必要时靠兜底重渲达成），且最小值高于上轮的 0.055%
B-H3: 39 件的 cpu_image_std 全部 >= 1.0
B-H4: 044_flat_screwdriver 与 071-c_nine_hole_peg_test 都 PASS
B-H5: 新的 floor 与 40.954 不同（基线这次被取景了）
B-H6: 39 件中门禁 8 FAIL <= 2 件
```

四个（实为六个）测试名与结果（`test_verify_camera_fit.py`，6 passed）:

| 测试 | 断言 |
|---|---|
| `test_fill_zero_leaves_the_camera_bit_identical` | `--camera-fill 0` 时 `model.cam_pos` 逐位不变 |
| `test_true_aabb_beats_the_bounding_sphere_on_a_slender_box` | 220×16×16 mm 盒的 AABB 对角线与解析值差 <1%（0.221161 vs 0.221161），rbound 法 0.383061，**比值 1.7321**（=√3，盒子情形；H1a-3 的 2.44× 来自网格外接球） |
| `test_body_lookup_falls_back_to_the_world_child_with_geoms` | 内层 body 叫 `object` 的 LIBERO 式 XML 能被兜底找到，不再 skip |
| `test_fill_distance_uses_the_field_of_view` | 距离 = diag/(2·fill·tan(fovy/2)) |
| `test_both_camera_flags_are_refused` | 同时给 `--camera-fit` 与 `--camera-fill` 报错退出 |
| `test_only_camera_fill_is_accepted` | 只给 `--camera-fill` 时参数解析通过 |

合成参照件：**未单独做**（卡里标为可选）；细长盒的解析对照已含在上表第 2 行。

三轮对照表（39 行；**列来源**：H1a-2 ← `horizontal_runs/h1a2-20260918T042816Z/gate8.json`；H1a-3 ← `horizontal_runs/h1a3-20260918T061744Z/gate8_camfit.json`；本轮 ← `horizontal_runs/h1a4-20260918T080454Z/gate8_fill.json`。前两轮的物体像素占比用模态背景法，本轮用**分割图**计数，两者不是同一个量）：

| id | H1a-2 objpx% | H1a-3 objpx% | H1a-4 objpx% | cpu_std 2/3/4 | MAE 2/3/4 | 判定 2/3/4 | refit |
|---|---:|---:|---:|---|---|---|---|
| ycb_043_phillips_screwdriver | 1.080 | 0.153 | 1.459 | 5.09/1.30/5.96 | 11.31/16.09/12.16 | PASS/PASS/PASS | False |
| ycb_011_banana | 1.880 | 0.427 | 2.094 | 15.27/6.50/17.03 | 13.21/20.78/11.37 | PASS/PASS/PASS | False |
| ycb_070-b_colored_wood_blocks | 0.262 | 0.726 | 2.228 | 1.74/3.06/5.54 | 5.69/4.51/3.77 | PASS/PASS/PASS | False |
| ycb_071-c_nine_hole_peg_test | 0.061 | 0.323 | 2.271 | 0.43/1.33/5.20 | 16.40/10.83/4.85 | FAIL/PASS/PASS | False |
| ycb_016_pear | 1.123 | 0.549 | 2.295 | 7.40/4.77/11.58 | 12.05/14.99/8.31 | PASS/PASS/PASS | False |
| ycb_072-b_toy_airplane | 1.868 | 0.360 | 2.307 | 11.07/4.67/12.48 | 8.84/13.08/8.73 | PASS/PASS/PASS | False |
| ycb_056_tennis_ball | 1.196 | 0.806 | 2.380 | 11.54/9.33/17.39 | 17.31/19.26/13.14 | PASS/PASS/PASS | False |
| ycb_014_lemon | 0.787 | 0.787 | 2.509 | 10.23/10.16/19.00 | 9.17/9.50/6.60 | PASS/PASS/PASS | False |
| ycb_015_peach | 0.861 | 0.781 | 2.551 | 8.68/7.98/15.81 | 10.02/10.10/6.31 | PASS/PASS/PASS | False |
| ycb_053_mini_soccer_ball | 3.754 | 0.824 | 2.570 | 24.08/10.30/20.09 | 18.68/28.54/19.30 | PASS/PASS/PASS | False |
| ycb_040_large_marker | 0.519 | 0.336 | 2.576 | 5.87/4.65/15.84 | 32.91/40.45/21.26 | PASS/PASS/PASS | False |
| ycb_071_nine_hole_peg_test | 3.601 | 0.543 | 2.753 | 18.78/6.13/16.63 | 12.47/22.26/12.26 | PASS/PASS/PASS | False |
| ycb_012_strawberry | 0.537 | 0.763 | 2.930 | 4.52/5.53/11.37 | 14.11/12.17/9.13 | PASS/PASS/PASS | False |
| ycb_018_plum | 0.659 | 0.714 | 3.040 | 2.78/2.86/6.40 | 8.15/7.66/5.80 | PASS/PASS/PASS | False |
| ycb_017_orange | 1.300 | 0.824 | 3.046 | 9.88/7.80/15.68 | 8.50/8.81/6.27 | PASS/PASS/PASS | False |
| ycb_063-b_marbles | 0.311 | 0.781 | 3.064 | 2.72/4.53/9.50 | 12.99/11.76/7.59 | PASS/PASS/PASS | False |
| ycb_013_apple | 1.562 | 0.793 | 3.088 | 7.86/5.48/11.60 | 6.68/8.38/5.29 | PASS/PASS/PASS | False |
| ycb_055_baseball | 1.361 | 0.824 | 3.235 | 16.07/12.23/25.71 | 15.70/19.45/12.38 | PASS/PASS/PASS | False |
| ycb_057_racquetball | 0.916 | 0.824 | 3.302 | 5.95/5.63/11.93 | 6.16/5.88/4.24 | PASS/PASS/PASS | False |
| ycb_035_power_drill | 3.802 | 0.543 | 3.448 | 10.80/3.45/10.39 | 10.78/16.31/11.30 | PASS/PASS/PASS | False |
| ycb_022_windex_bottle | 5.719 | 0.549 | 3.607 | 12.40/3.70/9.91 | 11.82/16.34/12.72 | PASS/PASS/PASS | False |
| ycb_072-d_toy_airplane | 0.403 | 0.421 | 3.864 | 2.94/2.97/10.95 | 11.66/11.96/6.04 | PASS/PASS/PASS | False |
| ycb_058_golf_ball | 0.464 | 0.812 | 4.010 | 9.33/12.58/30.16 | 14.61/12.06/7.43 | PASS/PASS/PASS | False |
| ycb_071-b_nine_hole_peg_test | 3.473 | 0.946 | 4.285 | 18.64/8.91/21.22 | 11.56/19.92/10.96 | PASS/PASS/PASS | False |
| ycb_044_flat_screwdriver | 0.684 | 0.055 | 4.291 | 4.05/0.93/11.22 | 12.56/16.67/7.77 | PASS/FAIL/PASS | True |
| ycb_006_mustard_bottle | 3.503 | 0.592 | 4.456 | 16.14/5.73/18.72 | 10.31/14.98/8.78 | PASS/PASS/PASS | False |
| ycb_019_pitcher_base | 10.400 | 0.885 | 4.486 | 14.96/4.61/10.25 | 4.02/10.18/4.65 | PASS/PASS/PASS | False |
| ycb_054_softball | 2.130 | 0.830 | 4.547 | 16.81/9.94/25.54 | 17.31/22.05/13.37 | PASS/PASS/PASS | False |
| ycb_008_pudding_box | 2.252 | 1.031 | 4.663 | 11.52/7.64/16.83 | 24.65/27.42/20.45 | PASS/PASS/PASS | False |
| ycb_021_bleach_cleanser | 6.189 | 0.610 | 5.469 | 21.36/6.35/20.39 | 10.82/17.96/11.25 | PASS/PASS/PASS | False |
| ycb_026_sponge | 1.288 | 0.647 | 5.634 | 15.58/10.46/36.05 | 24.95/30.64/15.26 | PASS/PASS/PASS | False |
| ycb_009_gelatin_box | 1.483 | 1.025 | 5.908 | 11.88/9.78/24.09 | 24.55/26.55/19.41 | PASS/PASS/PASS | False |
| ycb_007_tuna_fish_can | 1.440 | 0.970 | 5.920 | 6.83/5.34/14.67 | 17.04/17.63/14.50 | PASS/PASS/PASS | False |
| ycb_002_master_chef_can | 4.950 | 1.080 | 7.538 | 15.01/6.00/18.95 | 13.91/21.40/13.03 | PASS/PASS/PASS | False |
| ycb_036_wood_block | 8.893 | 1.294 | 7.703 | 17.86/6.52/16.77 | 5.01/10.10/5.37 | PASS/PASS/PASS | False |
| ycb_004_sugar_box | 5.328 | 1.141 | 8.325 | 16.07/7.13/20.40 | 11.94/17.80/10.71 | PASS/PASS/PASS | False |
| ycb_010_potted_meat_can | 2.588 | 1.270 | 8.344 | 8.31/5.50/15.69 | 14.07/17.33/12.24 | PASS/PASS/PASS | False |
| ycb_061_foam_brick | 1.581 | 1.324 | 8.496 | 2.92/2.60/7.06 | 4.41/4.65/2.85 | PASS/PASS/PASS | False |
| ycb_003_cracker_box | 11.395 | 1.251 | 10.541 | 15.58/4.83/15.21 | 10.63/14.94/10.85 | PASS/PASS/PASS | False |

（完整机器可读版：`camera_three_rounds.csv`。）

`camera_refit_applied` 件清单（本轮）: **`ycb_044_flat_screwdriver`（唯一一件）**。

- 新 floor 与来源件: **40.1788908765653**，来自 `akita_black_bowl`
- 基线取景情况（4 件是否都被取景）: **4/4 全部取景**，`camera_body_lookup` 全部为 `fallback`，
  `camera_fit_skipped` 未出现
- 基线 ERROR 件: `basin_faucet_base`、`basin_faucet_movable`（同事机器绝对纹理路径）
- B-H1 判定: **成立**（4/4 取景）
- B-H2 判定: **成立**（最小分割物体像素占比 **1.459%** ≥ 1%，高于上轮的 0.055%）
- B-H3 判定: **成立**（最小 `cpu_std` **5.204** ≥ 1.0）
- B-H4 判定: **成立**（`044` 与 `071-c` 都 PASS）
- B-H5 判定: **成立**（40.179 ≠ 40.954）
- B-H6 判定: **成立**（FAIL **0** 件 ≤ 2）
- GPU 日志两条文件名 + nvidia-smi:
  - `2026-09-18_横向_占用-GPU0-H1a4.md`、`2026-09-18_横向_释放-GPU0-H1a4.md`
  - 开工前 363 MiB / 0% → 运行中 → 结束后 **363 MiB / 0%**

## C 按结果分流

预测 C-H1–C-H4 原文（`logs/C-predictions.txt`，跑之前抄录）:

```text
C-H1: 065-b_cups 触发路由且去向 thin_wall
C-H2: 050_medium_clamp 触发路由且去向 complex_rigid
C-H3: 008_pudding_box 不触发路由，产物与 H1b-2 的一致（片数相同）
C-H4: 三件都不出现异常（failures: 0）
```

五个（实为六个）测试名与结果（`test_auto_route.py`，6 passed）:

| 测试 | 断言 |
|---|---|
| `test_auto_route_off_does_not_trigger_a_second_run` | 关闭时只跑标准档 3 档，不触发第二次 |
| `test_capped_and_thin_routes_to_thin_wall` | 撞顶 + 壁厚比 0.01 → `thin_wall`，且第二次调用用该档参数（`--max-convex-hull 150`） |
| `test_exhausted_and_thick_routes_to_complex_rigid` | 耗尽 + 壁厚比 0.10 → `complex_rigid`（`80` + `--real-metric`） |
| `test_a_passing_asset_never_routes` | 正常 PASS 不触发 |
| `test_routing_section_has_every_field` | `routing` 七个字段齐全 |
| `test_non_standard_profiles_never_route` | 非 standard 档不路由 |

`--auto-route` 关闭时逐字节不变的证明:
（1）`route_after_ladder(False, …)` 直接返回 `triggered=False`，`routed_to=None`，测试断言调用次数仍为 3；
（2）`ingest_one` 里 `needs_route` 的第一个条件就是 `auto_route and profile == "standard"`，
所以关闭时**连壁厚都不会算**（`_thickness_ratio` 不被调用）；
（3）该分支之外没有其他改动：`git diff` 显示新增的只有 `route_after_ladder` / `_thickness_ratio` /
`needs_route` 守卫块 / `--auto-route` 参数，标准档的参数列表逐字未动（`test_coacd_profiles.py` 仍全过）。

三件端到端（数据来源：`c/routing.json` 与 `C-status.tsv`）:

| id | 是否路由 | 去向 | 标准档片数/状态 | 分流后片数/状态 | 峰值内存 GiB | 耗时 s |
|---|---|---|---|---:|---:|---:|
| `065-b_cups` | **是**（`part_cap_hit`） | `thin_wall` | 42 / PASS | 72 / FAIL | 33.75 | 638 |
| `050_medium_clamp` | **是**（`part_cap_hit`） | `complex_rigid` | 42 / PASS | 24 / FAIL | 4.69 | 159 |
| `008_pudding_box` | 否 | — | 2 / PASS | — | 2.56 | 23 |

逐档记录（`ladder.json` 的 `attempts`）:
- `065-b_cups`：`t=0.05 PASS parts=42 [standard]`；`t=0.05 FAIL parts=72 [thin_wall]`；`t=0.01 REPAIR_REFUSED parts=0 [thin_wall]`
- `050_medium_clamp`：`t=0.05 PASS parts=42 [standard]`；`t=0.02 FAIL parts=2`、`t=0.01 FAIL parts=6`、`t=0.005 FAIL parts=24 [complex_rigid]`
- `008_pudding_box`：`t=0.05 PASS parts=2 [standard]`（与 H1b-2 的 `part_count=2` 一致）

- C-H1 判定: **成立**
- C-H2 判定: **成立**
- C-H3 判定: **成立**（H1b-2 与 H1a-4 的 `collision.part_count` 都是 2）
- C-H4 判定: **成立**（3/3 `failures: 0`）
- 团队日志: `2026-09-18_横向_占用-CPU-H1a4.md`、`2026-09-18_横向_释放-CPU-H1a4.md`（**P=1 串行**，符合硬性规则 8）

## D release-001

- gate8 字段来源文件: `horizontal_runs/h1a4-20260918T080454Z/gate8_fill.json`（本轮）
- 件数变化逐件说明（进/出/依据）:
  - **进**：`044_flat_screwdriver` 从 `holds` 移回 `assets` —— 依据是本轮门禁 8 PASS
    （`cpu_std` 11.22 ≥ 1.0，MAE-object 7.77 ≤ floor 40.179，物体像素 4.291%）
  - **出**：无（本轮 0 件 FAIL）
  - `assets` 从 38 恢复为 **39**；`holds` 从 6 减为 **5**（`030_fork`、`037_scissors`、`037-a_scissors`、`037-b_scissors`、`038_padlock`）
- `release.json` 顶层 `gate8` 改为 **`VERIFIED (H1a-4)`**，`gate8_run` 记录本轮 floor 40.179、基线名单、`camera_fill=0.5`
  与 `refit_assets=["ycb_044_flat_screwdriver"]`；`signed_off` 追加 `regated_at: 2026-09-18, card: H1a-4`
- `release_checks_v3.csv` 通过数: **273 / 273**（39 件 × 7 个门禁，`stamp_ok` 与 `passed` 全为 True）

## E 复核页与同步

- 复核页路径与打开命令: `<relay>/horizontal_review/h1a4-20260918T080454Z/index.html`（三节，3 个裁决项）
- 10 项标准逐项自查:

| 项 | 位置 |
|---|---|
| 1 方法说明 | 第 4 节（真实 AABB、视角定距、body 兜底、兜底重渲、分流规则） |
| 2 表头说明 | 第 5 节 |
| 3 分组 / 分带 | 第 5 节（三节分组） |
| 4 样本清单 | 第 6 节 |
| 5 预测与判定规则 | 第 7 节 |
| 6 数值合理性自检 | 第 8 节（指向正文的三轮对照与自检） |
| 7 图与表 | 第 1 节三轮对照表 + 三个关键件三轮渲染；第 2 节门禁 8 表；第 3 节分流表 |
| 8 选项 | `接受新装置｜回到固定相机｜改 fill 值重测`；`接受 FAIL 并移出 release｜重跑｜单独分析`；`接受分流规则｜调整触发条件｜维持人工分流` |
| 9 已知局限 | 第 9 节 |
| 10 复现命令 | 第 10 节 |

- git log / bundle list-heads / bundle sha256 / 两端 HEAD / leftover_rc / secret_rc: 见交付包 `MANIFEST.md` 与交付版同名小节

## 发现的问题 / 反常

1. **上一轮回传的三轮摘要表把新列填成了旧值**（`camera_fit_table.csv` 正确、正文表错误）。本轮改为
   每一列都由脚本从对应轮次的 JSON 现读，并加算术自检断言「本轮列 == 本轮 JSON」，结果为 0 处不符。
2. **物体像素占比在两轮之间不是同一个量**：H1a-2/H1a-3 用的是模态背景法，本轮改用分割图
   （`object_fraction_segment`）。两者数值接近但不相等（例如 `008` 本轮 4.663% vs 分割 4.663% 同值、
   `044` 4.291%），跨轮比较时必须在正文里标明这一点——已在上表标题注明。
3. **细长盒的 rbound 膨胀是 √3，不是 2.44×**：2.44× 是 `044_flat_screwdriver` 那个**网格**的外接球
   相对其真实 AABB 的比值；对盒子，rbound 法恒为真实值的 √3。测试里已按盒子情形断言 ≥1.70 并打印实测 1.7321。
4. **两条"撞顶"的件在标准档是 PASS 而不是 FAIL**：`065-b_cups` 与 `050_medium_clamp` 的标准档
   `part_count=42`、`status=PASS`（42 是上限，也是"撞上限"）。分流触发条件按卡内写的是「片数 = 42」，
   因此它们**照样触发**；这也说明「撞顶」并不等于「门禁不过」。
5. **分流后的结果都没有通过门禁**：`065-b_cups` 在 `thin_wall` 下 0.05 档 72 片 FAIL、0.01 档
   REPAIR_REFUSED；`050_medium_clamp` 在 `complex_rigid` 下三档 2/6/24 片全 FAIL。按卡内要求
   **本卡不因此放行或拒收任何件**，只是记录。
6. **`008_pudding_box` 的标准档产物与 H1b-2 一致**（两轮 `collision.part_count` 都是 2），
   说明分流关闭时的标准路径行为没有漂移。
7. `065-b_cups` 在 P=1 下的峰值内存 33.75 GiB，明显低于 H1a-3 在 P=2 下测到的 58 GiB
   （可能是本轮的 `thin_wall` 走的是 0.05 档 72 片、随后 0.01 档立刻 REPAIR_REFUSED，没有跑到 150 片）。

## 待裁决

1. **分流后的产物仍未过门禁**：`065-b_cups`（thin_wall 72 片 FAIL）与 `050_medium_clamp`
   （complex_rigid 24 片 FAIL）应当作为 `COACD_FAIL` 进问题资产池、还是允许带标记入库。
2. **「撞顶=PASS」是否应触发分流**：本轮按卡内字面（片数=42）触发，结果是两件都被分流且都没改善；
   若把触发条件收紧为「片数=42 且门禁 FAIL」，本卡三件里就一件也不会路由。
3. **基线兜底查找的适用范围**：本轮 `object_body` 的兜底规则是「世界直接子 body 中带几何体最多者」，
   对 LIBERO 有效；是否要在文档里把这条写成装置的固定约定。
4. **物体像素占比的两种量是否统一**：建议下一轮把两轮都改成分割法，避免跨轮比较时口径不同。
5. **`--camera-fit` 的废弃**：本轮保留了它并禁止与 `--camera-fill` 同用；是否直接删除。
