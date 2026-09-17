# 回传 H1b-2 2026-09-16T16:00:41Z

总体状态: PASS
执行模型（卡头）: deepseek-4.1-flash via Codex
实际计费 / API 返回的模型名: 不可见
所执行任务卡 sha256: `b56fda59d36ea1054ceda5a578962625423b7ab293a367f02641b1f50c2ac60a` ; 清单 tsv sha256: `49af9ccf2fc380dc147df96f086455babadcfe821ad966a2f9b13eac09737511`

> 一句话：**85 件全部跑完，批次没有因单件停下，也未触发熔断**。标准入库 `ADMITTED_STANDARD` **22 件**、问题资产 `QUARANTINE` **63 件**。K1/K3/K4 成立，**K2 不成立**（10 只杯子里 0 件是 `COACD_NA:thin_wall`，它们主要落进 `part_cap_hit` / `COACD_FAIL` / `GATE_FAIL`）。另外查出一条**可复现性反常**：同一次 CoACD 在两次运行里产出**字节完全相同但顺序不同**的部件，并集度量随之漂移约 3%（详见「发现的问题」1）。

---

## 准备

- LXC HEAD: `033ec27`（与 13 号卡回传 HEAD 一致）；`git status` 0 行
- nproc 16 / 1 分钟负载 0.44 / 可用内存 125 GiB / `<lxc>/embodied-data` 可用 176 GiB
- **P = 7**（`min(8, floor((16 − 0.44)/2)) = 7`；且 7×4 GiB = 28 GiB ≤ 125 − 16 GiB）
- 同事副本 status: `40`（只读，未改动）
- 团队日志占用通知: `2026-09-17_横向_占用-CPU-H1b2.md`（sha256 `cb3b5392803fcda10bcd08f68ca6cbd675971140b4aba2cc1a646ce83fe3b214`）
- T 节对齐说明: 原先 **ABSENT**（未覆盖任何已有文件）；`rsync` 后两端 sha256 一致 =
  `43be3a1fa2712d92862ab383a8e36abc3633b4253c8c30f87d88b24f10391981`

## A 归档

- 85 件: `GOT=76　SKIP=9　FAIL=0　SIZE_MISMATCH=0`
- 总大小: **602.6 MB**（`du` 显示 576 MiB），逐件字节数与 `ycb_google16k_list.tsv` 完全一致
- `SHA256SUMS` 85 行，落在 `<lxc>/embodied-data/archives/ycb/google_16k/SHA256SUMS`
- **实现说明（不改清单、只改取数方式）**：卡里的串行 `curl` 实测仅 **30–45 KB/s**（单连接被限速），80 件按此推算要 3 小时以上；改成 **8 路并行**后聚合 **约 400–480 KB/s**，全程约 25 分钟。每件最多重试 2 次、写 `.part` 再改名，最后逐件比对字节数。
- 备注：`076_timer_google_16k.tgz` 本身只有 45 字节（S3 上就是这个大小，`file` 识别为合法 gzip，原始大小 10240），字节数校验通过，但它没有 `textured.obj`，导入时失败（见 B/C）。

## B 批跑

- 总耗时: **64 min 16 s**（起 2026-09-16 16:39:00 UTC = 2026-09-17 00:39 UTC+8；止 17:43:16 UTC = 01:43 UTC+8）
- rc 分布（0 / 124 / 其他）: **85 / 0 / 0**
- 单件耗时 p50 / p90 / max: **111 s / 803 s / 1485 s**
- 熔断是否触发: **未触发**——完成 85 件，`failures != 0` 共 6 件（6/85 = **7.1%** < 10%）
- `B-status.tsv` 85 行，每行含 rc、耗时与 `ingested` 原文

ERROR / INCOMPLETE 件清单（`ingested` 原文逐字）:

| id | rc | ingested 原文 | 失败原因（manifest `notes.failures` 摘要） |
|---|---:|---|---|
| 065-a_cups | 0 | `ingested 0 / 1;  failures: 1` | CoACD 数值凸性修复超限（`surface_gap_over_scale`） |
| 065-d_cups | 0 | `ingested 0 / 1;  failures: 1` | 同上（threshold 0.05） |
| 065-i_cups | 0 | `ingested 0 / 1;  failures: 1` | 同上 |
| 072-e_toy_airplane | 0 | `ingested 0 / 1;  failures: 1` | 同上 |
| 073-f_lego_duplo | 0 | `ingested 0 / 1;  failures: 1` | 同上（threshold 0.03） |
| 076_timer | 0 | `ingested 0 / 1;  failures: 1` | 源包内没有 `textured.obj`（`expected one textured.obj, found 0`） |

`INCOMPLETE:timeout` = 0 件；无 rc≠0 的进程级崩溃。

## C 分诊

- 各通道件数: **ADMITTED_STANDARD = 22**，**QUARANTINE = 63**（问题资产池总件数 63）
- 主签名分布（合计 85）:

| 主签名 | 件数 |
|---|---:|
| SANITY:c2v_interior | 22 |
| PASS_CLEAN | 22 |
| SANITY:part_cap_hit | 10 |
| COACD_FAIL:ladder_exhausted | 9 |
| COACD_NA:thin_wall | 7 |
| ERROR:gate_failures | 6 |
| COACD_NA:other | 4 |
| GATE_FAIL:watertight | 2 |
| GATE_FAIL:mass | 1 |
| GATE_FAIL:scale | 1 |
| SANITY:bbox_inflation_abs | 1 |

  成员名单见 `classes.json`；各类成员与代表图见复核页 `problems.html`。带多个签名的件共 **23** 件（例：`024_bowl` = `COACD_NA:thin_wall` + `SANITY:part_cap_hit`；`073-d_lego_duplo` = `GATE_FAIL:watertight` + `COACD_FAIL:ladder_exhausted` + `SANITY:part_cap_hit` + `SANITY:c2v_interior`）。

- 抽样: `|S| = 22` > 19 → 分层随机 n = 15；对角线三分位边界 **q1 = 124.227 mm、q2 = 192.659 mm**；三层大小 **8 / 7 / 7**，分配 **5 / 5 / 5**；随机种子 `20260916`。再加 4 件风险样本，共 **19** 件。
- 样本清单（id | 入选原因）:

| id | 入选原因 | id | 入选原因 |
|---|---|---|---|
| 030_fork | random:large | 037-b_scissors | risk:max_bbox_absdiff |
| 036_wood_block | random:large | 040_large_marker | risk:max_bilateral_p95 |
| 037-a_scissors | random:large | 026_sponge | risk:min_thickness_over_diag |
| 037_scissors | random:large | 016_pear | risk:slowest_low_threshold |
| 053_mini_soccer_ball | random:large | 014_lemon | random:small |
| 008_pudding_box | random:medium | 056_tennis_ball | random:small |
| 009_gelatin_box | random:medium | 058_golf_ball | random:small |
| 017_orange | random:medium | 071-c_nine_hole_peg_test | random:small |
| 054_softball | random:medium | 072-d_toy_airplane | random:small |
| 055_baseball | random:medium | | |

- K1–K4（预测 | 实测 | 判定）:

| 编号 | 预测 | 实测 | 判定 |
|---|---|---|---|
| K1 | 024_bowl、025_mug 主签名 = `COACD_NA:thin_wall` | 两者都是 `COACD_NA:thin_wall` | **成立** |
| K2 | 065-a…j 十件杯中 ≥5 件 = `COACD_NA:thin_wall` | **0/10**；杯子落在 `SANITY:part_cap_hit`(4)、`COACD_FAIL:ladder_exhausted`(3)、`ERROR:gate_failures`(3) | **不成立** |
| K3 | 003_cracker_box 带 `SANITY:c2v_interior` | signatures = `["SANITY:c2v_interior"]` | **成立** |
| K4 | 037_scissors 通道 = `ADMITTED_STANDARD` | `ADMITTED_STANDARD`（`PASS_CLEAN`） | **成立** |
| — | 团队日志释放通知 | `2026-09-17_横向_释放-CPU-H1b2.md` | 已写 |

## D 复核页

- 路径（index / problems / audit）: `<relay>/horizontal_review/h1b2-20260916T160041Z/{index.html, problems.html, audit.html}`
- 打开命令: `xdg-open <relay>/horizontal_review/h1b2-20260916T160041Z/index.html`
- 大小: 三页 + `overlays/` 39 张绿色叠加 grid
- **问题资产分类页**（`problems.html`）: 摘要（件数 / 两通道 / 各主签名 / 问题资产池总数 / 总耗时 / P）、分类总表（主签名 | 规则原文 | 成员数 | 占比 | 已知信息）、每类一节（规则原文、成员表含 `ingested` 原文、3 张代表图、四个选项与后果、裁决栏）、K1–K4 对照。
- **标准入库抽样审核页**（`audit.html`）: 抽样规则原文、种子、`|S|`、分层边界与各层件数、19 件名单与入选原因；逐件一节（三视角绿色叠加 grid、包围盒/部件数/阶梯档位/双向距离/壁厚、审核要点清单、通过-不通过-备注栏）、抽样强度说明、判定规则原文。
- 两页 10 项标准逐项自查:

| 项 | problems.html | audit.html |
|---|---|---|
| 1 方法说明 | 第 2 节 `<pre>` | 第 1 节（抽样规则）+ 复现命令 |
| 2 表头说明 | 第 3 节 | 第 2–3 节 |
| 3 分组 / 分带 | 第 3 节（分组＝主签名） | 第 1 节（分层） |
| 4 样本清单 | 第 4–5 节（成员+路径） | 第 2 节（19 件+原因） |
| 5 预测与判定规则 | 第 5 节（规则原文） | 第 5 节（判定规则原文） |
| 6 数值合理性自检 | 第 7 节 | 第 6 节 |
| 7 图 / 表 | 每类 3 张代表图 | 逐件 3 视角 grid |
| 8 选项 | 第 5 节每类 + 第 8 节汇总 | 第 5 节（升级/不通过规则） |
| 9 已知局限 | 第 9 节 | 第 7 节 |
| 10 复现命令 | 第 10 节 | 第 8 节 |

## E 提交与同步

- git log `--oneline <base>..horizontal/h1`: 见交付包 `MANIFEST.md`（两次提交：LXC 结果目录、中继机追加复核页）
- 中继机 HEAD / LXC HEAD / LXC status、bundle sha256 与字节数：见交付包 `MANIFEST.md` 与 `H1b2-回传.md`
- 脱敏（LXC / 中继机各查一次）: leftover_rc= `1` / `1`；secret_rc= `1` / `1`

## 发现的问题 / 反常

1. **CoACD 输出顺序不稳定，导致并集度量漂移约 3%**。同一件 `003_cracker_box` 两次独立导入，
   `coacd/003_cracker_box/t0.05/assets/textured-387d3c0e36/part_00{0,1,2}.obj` 的 sha256 集合**完全相同**
   （`822967a4…`/`b214c9c1…`/`500a34e2…`），但**文件到 part 序号的映射不同**（一次是 8229,b214,500a，另一次是 8229,500a,b214）。
   用 H1c-2 的原始 MJCF 重算可精确复现 18.902709 mm，而用本卡新导入的 MJCF 算得 18.340310 mm ——
   差异全部来自并集布尔运算对**输入顺序**的敏感性，不是件坏了。**任何依赖并集 c2v 的阈值，都需要先固定部件顺序或固定随机性**。
2. **K2 不成立，且暴露分类器的一个错误前提**：预测假设「10 只杯子都是薄壁 → 都会落 `COACD_NA:thin_wall`」，
   实测 0/10。杯子类实际是「部件数撞顶 + 阶梯耗尽 + 门禁不过」三种，与薄壁无关。
3. **`SANITY:c2v_interior` 命中 22 件（25.9%）**，是问题资产池里最大的一类，机制与 H1c-3 查明的「接缝墙」
   一致（CoACD 部件只接触不重叠时并集把缝面留在内部）。这意味着该判定在当前产物上**区分度不足**：
   它同时命中了「真有问题」和「只是部件没重叠」两种情况。
4. **`COACD_FAIL` 与 `ERROR` 的边界按卡内定义落在同一件事上**：`failures` 非空即记 ERROR，
   而 6 件 ERROR 全部是门禁/CoACD 未放行（rc 仍为 0），并非进程崩溃。真正意义的管线 bug 本卡为 0 件。
5. **A 节串行下载被单连接限速**（30–45 KB/s），已用 8 路并行解决；这属于取数方式调整，未改动清单与校验规则。

## 待裁决

1. **标准入库 22 件是否整批升级 `release`**（抽样页的 19 件审核通过即可整批升级；有不通过则该件转入问题资产、
   所在层改为逐件审核）。本卡只交证据，不代替负责人判定。
2. **`SANITY:c2v_interior` 是否保留为签名**：它命中 22/85 且与「部件未重叠」纠缠，
   若继续沿用，建议下一卡先把并集度量改成顺序无关（见反常 1），再重新标定其阈值。
3. **6 件 ERROR 是否需要在管线侧处理**：其中 5 件是 CoACD 数值凸性修复超限（可调 `surface_gap_over_scale`），
   1 件是源包缺 `textured.obj`。卡内禁止修导入器，故留待裁决。
4. **`065-*` 杯子整族为何与预测相反**，是否单开一卡做族级诊断（本卡不研究单件成因）。
