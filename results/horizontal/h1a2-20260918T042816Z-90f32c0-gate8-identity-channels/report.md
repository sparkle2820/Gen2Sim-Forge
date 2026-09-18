# 回传 H1a-2 2026-09-18T04:28:16Z

总体状态: PASS
执行模型（卡头）: deepseek-4.1-flash via Codex
实际计费 / API 返回的模型名: 不可见
所执行任务卡 sha256: `054c95b624a36947564deb9f7621e0b7a61be91a578586077af689b4e5aa24ed`

> 一句话：**B-H1–H3、C-H1–C-H3、E-H2/E-H4、G-H1/G-H3 成立；E-H1、E-H3、G-H2 不成立**，三个不成立项都给了敏感性表或证据。门禁 8 跑通（39 件 38 PASS / 1 FAIL，floor 40.954 来自 `akita_black_bowl`）；身份账本合并后**去重闸门真的拦住了** `037_scissors`（fail-closed 要求显式别名）；分诊 v2 把 85 件分进四条通道；两条通道的产参数据出齐，但复杂刚体通道因**单位口径问题全部退化成 1 个凸包**（见「发现的问题」3）。

---

## 准备

- LXC HEAD / status: `90f32c0` / **0 行**
- release-001 存在: 是（`release.json` + `release_checks.csv`）
- 环境 B 三个版本号: **mujoco 3.13.0 / mujoco_warp 3.13.0 / warp 1.17.0**
- nvidia-smi（开工前）: **GPU0 363 MiB / 0%**，GPU1 1439 MiB / 0% —— 远低于「显存 > 8 GiB 或利用率持续 > 50%」的停止线
- 磁盘可用: `<lxc>/embodied-data` **143 GiB**（> 60 GiB）
- 同事副本 status: **40**

## B 门禁 8

LIBERO 基线（按 id 排序取前 6，含 `akita_black_bowl`）:

| id | 路径 | sha256 |
|---|---|---|
| akita_black_bowl | `<lxc>/openvla-oft/LIBERO/libero/libero/assets/stable_scanned_objects/akita_black_bowl/akita_black_bowl.xml` | `18c1074cfa09baea…` |
| basin_faucet_base | 同上目录 | `222415a2bf02d69c…` |
| basin_faucet_movable | 同上目录 | `69b216384753495b…` |
| basket | 同上目录 | `9c1a8263944d17f5…` |
| chefmate_8_frypan | 同上目录 | `8ba227a630dfb2f2…` |
| glazed_rim_porcelain_ramekin | 同上目录 | `61cf1b665e52faf6…` |

预测 B-H1–H3 原文（`logs/B-predictions`… 实为抄录在回传之前）:

```text
B-H1: 39 件的步进全部 finite=True
B-H2: 基线 6 件在 --gate-baseline 下全部 PASS（它们定义下限，理应通过）
B-H3: 39 件中门禁 8 FAIL 的不超过 4 件
```

结果（`gate8.json`）:

| | 值 |
|---|---|
| 基线行数 / 资产行数 / 错误数 | 4 / 39 / 2 |
| floor（MAE-object 最大值） | **40.954394693200655** |
| floor 来自 | `akita_black_bowl`（其余：basket 30.259、ramekin 17.083、frypan 8.396） |
| 资产 PASS / FAIL | **38 / 1** |
| FAIL 件 | `ycb_071-c_nine_hole_peg_test` |

（39 件的逐件 `finite / cpu_std / mjwarp_std / MAE-object / MAE-vflip / 判定` 见复核页第 1 节与 `gate8.json`。）

- B-H1 判定: **成立**（39/39 `finite=True`）
- B-H2 判定: **成立（口径需说明）**——4 件可加载的基线全部 PASS；另 2 件（`basin_faucet_base`、`basin_faucet_movable`）
  引用了同事机器上的绝对纹理路径 `<home>/workspace/robosuite-master/.../ceramic.png`，**无法加载**，
  因此 floor 由 4 件而不是 6 件定义。找到 6 件 > 3 件，故未触发「少于 3 件停止」的停止条件。
- B-H3 判定: **成立**（FAIL 1 件 ≤ 4 件）
- **3.13 渲染/步进回归是否影响判据（说明）**：不影响。CHANGELOG W4b 记录的回归是「同进程内创建过渲染上下文后物理不再逐位可复现」，
  而门禁 8 的判据是**数值有限**与**渲染 MAE**，两者都不依赖逐位复现；本轮的 floor 与每件 MAE 都是同一次运行内测量、同一次运行内比较。
- GPU 日志两条文件名 + nvidia-smi:
  - 占用：`2026-09-18_横向_占用-GPU0-H1a2.md`
  - 释放：`2026-09-18_横向_释放-GPU0-H1a2.md`
  - 开工前 GPU0 363 MiB / 0%；运行中 GPU0 1554 MiB / 2%；结束后回到 **363 MiB / 0%**
  - 全程 `CUDA_VISIBLE_DEVICES=0`，未使用 GPU1

## C 身份账本

预测 C-H1–C-H3 原文（`logs/C-predictions.txt`）:

```text
C-H1: 037_scissors 与 037-a_scissors 落在同一个 geometry_hash 组，第二件的 object 记录裁决不是 DISTINCT
C-H2: 重复组总数 >= 1
C-H3: 85 件里其余各件的 geometry_hash 互不相同
```

- 合并后账本路径: `<lxc>/embodied-data/registry/ycb-merged-20260918T042816Z/{registry.json, registry.identity.json}`
- 覆盖件数 / INCOMPLETE: **79 / 6**（6 件正是 H1b-2 里导入失败、没有 registry/manifest 的件：
  `065-a_cups`、`065-d_cups`、`065-i_cups`、`072-e_toy_airplane`、`073-f_lego_duplo`、`076_timer`）
- 重复组（**共 1 组**）:

| 组内 id | geometry_hash | visual sha 相同 | collision_hash 相同 | mjcf 相同 |
|---|---|---|---|---|
| `037-a_scissors`, `037_scissors` | `83dc0861b73141e6` | **是** | **是** | **否** |

  裁决细节：`037-a_scissors` 先入账得到 `object: DISTINCT / collision: DISTINCT / coacd: DERIVED`；
  随后 `037_scissors` 被账本**拒绝** ——
  `REFUSED: geometry_hash already belongs to canonical object ids ['YCB:037-a_scissors']; new id 'YCB:037_scissors' needs an explicit object_id_alias_of confirmation`。
- C-H1 判定: **成立**（第二件的 object 裁决是 `REFUSED`，不是 `DISTINCT`）
- C-H2 判定: **成立**（1 组 ≥ 1）
- C-H3 判定: **成立**（85 件里只有这一组重复）
- 原账本未被修改的证据: `registry/ycb-h1b2-20260916T160041Z/` 的 mtime 仍是 **Sep 16 17:28**，
  `find <该目录> -newermt "2026-09-18 00:00"` **无任何输出**；合并结果全部写在 `ycb-merged-<TS>/`。

## D 团队日志

- 文件名与 sha256: `2026-09-18_横向_门禁变更-哈希v3.md`，**`ac312cbf6ab5a8dc36f0ebf60979923355660169f0ea62452eaf8e3995fadfee`**（1516 字节）
- 与任务卡内文段**逐字一致**（用 `difflib` 对卡片代码块与本文件做全等比较，结果 `identical: True`）
- `ls -la <lxc>/team_log/`（节选）:

```text
2026-09-17_横向_占用-CPU-H0y.md
2026-09-17_横向_释放-CPU-H0y.md
2026-09-18_横向_占用-GPU0-H1a2.md
2026-09-18_横向_释放-GPU0-H1a2.md
2026-09-18_横向_占用-CPU-H1a2.md
2026-09-18_横向_释放-CPU-H1a2.md
2026-09-18_横向_门禁变更-哈希v3.md
```

## E 分诊规则与预筛门

预测 E-H1–E-H4 原文（`logs/E-predictions.txt`）:

```text
E-H1: H1b-2 里 SANITY:part_cap_hit 与 COACD_FAIL:ladder_exhausted 的 19 件，壁厚比全部 <= 0.05
E-H2: 10 只杯子（065-*）全部落进 THIN_WALL
E-H3: 22 件标准入库中，落进 SIMPLE_RIGID 的 >= 15 件
E-H4: 003_cracker_box 落进 SIMPLE_RIGID
```

- 各通道件数: **COMPLEX_RIGID 39 / SIMPLE_RIGID 20 / THIN_WALL 19 / INTERACTIVE 7**
- 原因列件数: `COMPLEX_RIGID` 37、`THIN_WALL` 16、`SIMPLE_RIGID` 19、`COACD_REPAIR_REFUSED` 4、
  `INTERACTIVE` 7、`SOURCE_DEFECT` 1、`MJCF_DEGENERATE_PART` 1（三个拒收码按 H1b-2 manifest 的失败原文映射，
  `ERROR` 已不再作为一类）
- 通道 × 原症状交叉表:

| 通道 | 原症状（件数） |
|---|---|
| COMPLEX_RIGID | SANITY:c2v_interior 13、PASS_CLEAN 10、COACD_FAIL:ladder_exhausted 6、SANITY:part_cap_hit 4、COACD_NA:other 2、ERROR:gate_failures 2、SANITY:bbox_inflation_abs 1、GATE_FAIL:watertight 1 |
| INTERACTIVE | PASS_CLEAN 3、SANITY:part_cap_hit 2、COACD_FAIL:ladder_exhausted 1、COACD_NA:other 1 |
| SIMPLE_RIGID | SANITY:c2v_interior 9、PASS_CLEAN 9、GATE_FAIL:scale 1、ERROR:gate_failures 1 |
| THIN_WALL | COACD_NA:thin_wall 7、SANITY:part_cap_hit 4、ERROR:gate_failures 3、COACD_FAIL:ladder_exhausted 2、GATE_FAIL:mass 1、COACD_NA:other 1、GATE_FAIL:watertight 1 |

- E-H1 判定: **不成立**。19 件的壁厚比中位数 0.02885，但**最大 0.47185**；`≤0.05` 只有 12/19。
- E-H2 判定: **成立**（10 只杯子全部 THIN_WALL）
- E-H3 判定: **不成立**。22 件标准入库里只有 **9 件** SIMPLE_RIGID。
- E-H4 判定: **成立**（`003_cracker_box` = SIMPLE_RIGID）

**阈值敏感性表（不成立的项要求；只列扫描，不下结论）**

E-H1（19 件的壁厚比分布）:

| 阈值 | 满足件数 |
|---|---|
| ≤0.02 | 7/19 |
| ≤0.03 | 10/19 |
| ≤0.05 | 12/19 |
| ≤0.08 | 15/19 |
| ≤0.10 | 15/19 |
| ≤0.20 | 16/19 |
| 全部满足需 | ≥0.48（失去筛选意义） |

E-H3（22 件标准入库中 SIMPLE_RIGID 的件数；改变壁厚比阈值对结果无影响）:

| `solidity` 阈值 | ≤0.90 | ≤0.70 | ≤0.50 | ≤0.30 |
|---|---|---|---|---|
| SIMPLE_RIGID 件数 | 9/22 | 9/22 | 9/22 | 9/22 |

| `components` 阈值 | ≥3 | ≥4 | ≥5 | ≥10 | ≥20 | ≥50 |
|---|---|---|---|---|---|---|
| SIMPLE_RIGID 件数 | 9/22 | 9/22 | 12/22 | **15/22** | 17/22 | 18/22 |

  也就是说 E-H3 要成立，需要把「连通分量 ≥ 3」放宽到 **≥10**；而这 13 件里的 10 件是
  `008_pudding_box`(4 分量)、`009_gelatin_box`(4)、`016_pear`(17)、`026_sponge`(11)、`040_large_marker`(20)、
  `044_flat_screwdriver`(5)、`053_mini_soccer_ball`(7)、`071-c_nine_hole_peg_test`(4)、`072-d_toy_airplane`(8)、
  `030_fork`(198)，另 3 件是 037 系列（INTERACTIVE）。

## G 两条通道

`standard` 档参数逐字未变的证据:

- 测试名 `pipeline/assets/test_coacd_profiles.py::test_standard_is_byte_identical_to_the_frozen_list`，
  断言 `IY.coacd_args_for(0.05) == [--threshold 0.05, --max-convex-hull 42, --mcts-max-depth 5, --mcts-nodes 40,
  --mcts-iterations 250, --pca, --seed 0, --repair-numerical-convexity]`（该列表是改动前的字面量），
  并断言 `coacd_args_for(t) == coacd_args_for(t, "standard")`；`test_standard_ladder_is_unchanged` 断言
  `COACD_PROFILES["standard"]["ladder"] == COACD_THRESHOLD_LADDER`。三个档位的参数列表另有逐字断言。
- `git diff` 说明：`ingest_ycb.py` 的改动只新增 `COACD_PROFILES`、给 `coacd_args_for` 加一个**默认参数**、
  在 `_run_one_coacd`/`ingest_one`/`main` 之间传递档位名，以及 `ladder.json` 每条多一个 `profile` 字段；
  **没有任何一行改动 `standard` 档的数值**（上一条测试即为证明）。

**薄壁通道（`--coacd-profile thin_wall`，17 件）**

| id | 各档 threshold/status/parts | 选中档片数 | 选中档状态 | coacd 对称 Hausdorff | 耗时 s |
|---|---|---|---:|---|---:|
| 024_bowl | 0.05:NOT_ADJUDICABLE/53 | 53 | NOT_ADJUDICABLE | 0.02058 | 105 |
| 025_mug | 0.05:NOT_ADJUDICABLE/150 | 150 | NOT_ADJUDICABLE | 0.06094 | 1074 |
| 027-a_skillet | 0.05:NOT_ADJUDICABLE/39 | 39 | NOT_ADJUDICABLE | 0.04879 | 70 |
| 027_skillet | 0.05:NOT_ADJUDICABLE/39 | 39 | NOT_ADJUDICABLE | 0.02608 | 64 |
| 029_plate | 0.05:NOT_ADJUDICABLE/25 | 25 | NOT_ADJUDICABLE | 0.02149 | 54 |
| 033_spatula | 0.05:NOT_ADJUDICABLE/4 | 4 | NOT_ADJUDICABLE | 0.02921 | 26 |
| 065-a_cups | **rc=137 被 KILL，无 ladder** | — | — | — | 508 |
| 065-b_cups | **rc=137 被 KILL，无 ladder** | — | — | — | 441 |
| 065-c_cups | 0.05:FAIL/68 → 0.01:FAIL/150 | 150 | FAIL | 0.03214 | 1416 |
| 065-d_cups | **rc=137 被 KILL，无 ladder** | — | — | — | 1746 |
| 065-e_cups | 0.05:FAIL/150 → 0.01:FAIL/150 | 150 | FAIL | 0.03933 | 1526 |
| 065-f_cups | 0.05:FAIL/150 → 0.01:FAIL/150 | 150 | FAIL | 0.04142 | 1529 |
| 065-g_cups | 0.05:FAIL/150 → 0.01:FAIL/150 | 150 | FAIL | 0.02098 | 1297 |
| 065-h_cups | 0.05:FAIL/150 → 0.01:FAIL/150 | 150 | FAIL | 0.01922 | 975 |
| 065-i_cups | 0.05:FAIL/150 → 0.01:FAIL/150 | 150 | FAIL | 0.01601 | 719 |
| 065-j_cups | 0.05:FAIL/150 → 0.01:FAIL/150 | 150 | FAIL | 0.01871 | 589 |
| 073-g_lego_duplo | 0.05:NOT_ADJUDICABLE/61 | 61 | NOT_ADJUDICABLE | 0.03085 | 61 |

**复杂刚体通道（`--coacd-profile complex_rigid`，12 件）**：**每件在每一档都只出 1 个凸包**

| id | 各档 | 选中档片数 | 状态 | 对称 Hausdorff | 耗时 s |
|---|---|---|---:|---|---:|
| 005_tomato_soup_can | 20:FAIL/1 → 10:FAIL/1 → 5:FAIL/1 | 1 | FAIL | 0.05041 | 125 |
| 024_bowl | 20:NOT_ADJUDICABLE/1 | 1 | NOT_ADJUDICABLE | 0.22544 | 17 |
| 025_mug | 20:NOT_ADJUDICABLE/1 | 1 | NOT_ADJUDICABLE | 0.22765 | 22 |
| 050_medium_clamp | 20/10/5 全 FAIL，各 1 | 1 | FAIL | 0.22375 | 68 |
| 051_large_clamp | 同上 | 1 | FAIL | 0.21589 | 61 |
| 059_chain | 同上 | 1 | FAIL | 0.10119 | 36 |
| 065-b_cups | 同上 | 1 | FAIL | 0.22749 | 127 |
| 070-a_colored_wood_blocks | 同上 | 1 | FAIL | 0.22391 | 102 |
| 072-a_toy_airplane | 同上 | 1 | FAIL | 0.19652 | 106 |
| 072-c_toy_airplane | 同上 | 1 | FAIL | 0.18272 | 120 |
| 073-a_lego_duplo | 同上 | 1 | FAIL | 0.16108 | 51 |
| 077_rubiks_cube | 20:PASS/1 | 1 | PASS | 0.06354 | 23 |

预测 G-H1–G-H3 原文与判定:

```text
G-H1: 薄壁通道里，0.01 档的片数中位数 > 42（所以现行上限确实卡住了这一类）
G-H2: 至少 8 件在 0.01 档的 coacd 保真度测量不再是「不可裁决」（即拿到了数值，无论 PASS 还是 FAIL）
G-H3: complex_rigid 的 10 件里，至少 5 件在某一档的片数 < 80 且拿到测量值
```

- G-H1 **成立**：8 件走到了 0.01 档，片数 = `[150, 0, 150, 150, 150, 150, 150, 150]`，**中位数 150 > 42**
  （那个 0 是 `065-c_cups` 在 0.01 档被拒绝修复的记录，`part_count=0`）
- G-H2 **不成立**：0.01 档拿到数值的只有 **7 件**（`065-c` 那一档是 REPAIR_REFUSED，没有保真度数值）
- G-H3 **成立但数据退化**：12 件都满足「片数 < 80 且有测量值」，可是**每件都是 1 个凸包**——
  见「发现的问题」3，这组数据不能用来支撑上限讨论

## H 复核页与同步

- 复核页路径与打开命令: `<relay>/horizontal_review/h1a2-20260918T042816Z/index.html`
  （`xdg-open` 同路径；页内自带 `_review_kit/`，可导出裁决 JSON）
- 10 项标准逐项自查: 见交付版第 H 节表格（1 方法说明 / 2 表头说明 / 3 分组 / 4 样本清单 /
  5 预测与判定 / 6 数值自检 / 7 图与表 / 8 选项 / 9 已知局限 / 10 复现命令）
- `git log --oneline 90f32c0..horizontal/h1`、bundle `list-heads`、bundle sha256、两端 HEAD、
  leftover_rc / secret_rc: 见交付包 `MANIFEST.md` 与交付版同名小节

## 发现的问题 / 反常

1. **2 件 LIBERO 基线在本机无法加载**：`basin_faucet_base` 与 `basin_faucet_movable` 的 MJCF 引用了
   同事原机器上的绝对路径（`<home>/workspace/robosuite-master/.../ceramic.png`）。
   因此 floor 只由 4 件基线定义，比 6 件时的下限更松。
2. **LIBERO 资产 XML 没有关节，必须注入 free joint 才能步进**。它们是场景片段：`<body name="object">`
   里没有任何 joint，`nq=0`，直接跑会在 `np.abs(qpos).max()` 上抛
   `zero-size array to reduction operation maximum which has no identity`。
   更外层的 `<body>` 才是顶层 body，所以 free joint 只能挂在那里（挂在 `object` 上会被 MuJoCo 拒绝：
   `free joint can only be used on top level`）。**这是卡内没写到的实现决策，见「待裁决」。**
3. **`complex_rigid` 档的单位口径错了，整条数据退化**。`--real-metric` 的阈值用的是**网格自身单位**，
   而 YCB 网格是**米**（extents ≈ 0.06 m）。卡内写的是「真实单位 mm」，于是 20/10/5 实际是 20/10/5 **米**，
   远大于任何凹度 → **12 件全部只出 1 个凸包**（`part_count=1`）。
   G-H3 因此「字面成立、实质无意义」。正确的量级应当是 0.02/0.01/0.005（即 20/10/5 mm 换算成米）。
4. **薄壁通道有 3 件被 SIGKILL（rc=137）**：`065-a/065-b/065-d_cups` 在 0.05 档就被杀，
   疑似内存压力（P=6 × 150 凸片上限）；容器内 `dmesg` 不可读，无法直接确认 OOM。
   卡内只规定了「超时记 INCOMPLETE」，没有规定被 KILL 的处理，本卡按 `ERROR` 记。
5. **`solidity` 对 84/85 件都不可靠**：视觉网格全部非 watertight，`solidity_reliable` 只有 1 件为空（那件没有网格）、
   其余 84 件全为 `False`。E 节的 `COMPLEX_RIGID` 实际上**完全由连通分量驱动**——
   这与敏感性表一致（改动 solidity 阈值对结果毫无影响）。
6. **卡内 E 节的预期件数（21 件）与它自己给的名单（7 + 10 = 17 件）不一致**，本卡按**名单**执行，薄壁通道实跑 17 件。
7. **E 节第一版实现把 `merge_identity` 的 fail-closed 拒绝当成异常中断**了整次合并；
   已改为「记录拒绝并继续」，因为那次拒绝正是 C 节要找的裁决。

## 待裁决

1. **基线资产的 free joint 注入**是否被接受（问题 2）。若不接受，门禁 8 的 LIBERO 下限就没有来源，
   B 节应记 `BLOCKED`，本卡的 39 件结果需要等待新的基线方案。
2. **`complex_rigid` 档的单位**按问题 3 改成 0.02/0.01/0.005 后是否重跑该通道（本轮数据不可用）。
3. **被 KILL 的 3 件**（问题 4）是否改用更小的并发（P=3）或更低的上限重跑；
   卡内没有规定 rc=137 的处置。
4. **E-H1 的阈值**：19 件的壁厚比最大 0.47，`≤0.05` 只覆盖 12/19，说明「撞顶 = 薄壁」这个前提不成立；
   是否把该预筛门改成「薄壁 OR 撞顶」两条并列判据。
5. **E-H3 的分量阈值**：要 ≥15/22 需把连通分量门从 ≥3 放宽到 ≥10；是否接受。
6. **`037_scissors` 与 `037-a_scissors` 的去重**：账本已 fail-closed 拒绝第二件，但没有别名确认机制的使用先例；
   请裁决保留哪一件（或两件都留并标 VARIANT）。
