# 回传 H1b-3 2026-09-18T11:55:24Z

总体状态: PASS
执行模型（卡头）: deepseek-4.1-flash via Codex
实际计费 / API 返回的模型名: 不可见
所执行任务卡 sha256: `e26d2112d5935f98df248f576308d2d06b43d89fbdd248a18cb0f8413b662efc`

> 一句话：**B-H1–B-H4、C-H1–C-H4 全部成立；D-H1 成立、D-H2 不成立。** 按 v3 规则重算后**在册 55 件 / 隔离 24 件 / 拒收 6 件**，回收 33 件且无反向变化；11 件候选的门禁 8 **11 PASS / 0 FAIL**，floor 与 H1a-4 **逐位相同**（40.1789）。`048_hammer` 的外扩**不是单片主导**（最大片只占 36.7%），与 D-H2 的预测相反。release-002 草案已生成（**在册 48 / holds 7**，`signed_off` 为空，**未签发**）。
> **本卡没有改动 `pipeline/` 下的任何文件**（`git diff` 为空），也没有跑 CoACD。

---

## 准备

- LXC HEAD / status: `33f11b2` / **0 行**
- H1b-2 派生件数: `derived/ycb/h1b2-20260916T160041Z/mjcf` 共 **80** 个目录（卡里写期望 79）。差异原因已查明：
  `072-e_toy_airplane` 虽然编译失败（`MJCF_DEGENERATE_PART`），但 `build_mjcf` 已经写出了它的 MJCF 目录，
  所以 85 − 5（真正缺目录的 5 件）= 80。不是异常。
- nvidia-smi（开工前）: GPU0 **363 MiB / 0%**
- 磁盘可用: **143 GiB**
- 同事副本 status: **40**

## B 分诊 v3

预测 B-H1–B-H4 原文（`logs/B-predictions.txt`，跑之前抄录）:

```text
B-H1: 新规则下 ADMITTED_STANDARD = 55 件
B-H2: 带 CAP_HIT 标记的正好 10 件，且它们的 coacd 门禁全部 PASS
B-H3: QUARANTINE = 24 件，REJECTED = 6 件
B-H4: triage_diff.csv 里从 QUARANTINE 变为 ADMITTED_STANDARD 的正好 33 件，没有反向变化
```

数据来源：`b/triage_v3.csv`（85 行）、`b/channel_summary_v3.json`、`b/triage_diff.csv`。

- 各通道件数与标记件数:
  - 通道：**ADMITTED_STANDARD 55 / QUARANTINE 24 / REJECTED 6**
  - 标记：**C2V_INTERIOR 27、CAP_HIT 10、ARTICULATED_CANDIDATE 5、BBOX_INFLATION 2**
- 差异表汇总（旧→新，件数与清单）:
  - `QUARANTINE -> ADMITTED_STANDARD`：**33 件**（H1b-2 的 22 件 `c2v_interior` + 10 件 `CAP_HIT` + 1 件 `BBOX_INFLATION`）
  - `QUARANTINE -> REJECTED`：**6 件**（`065-a_cups`、`065-d_cups`、`065-i_cups`、`072-e_toy_airplane`、`073-f_lego_duplo`、`076_timer`）
  - 反向变化：**0 件**
  - 变化件合计 39 件，逐件清单见复核页第 2 节与 `triage_diff.csv`
- B-H1 判定: **成立（55 件）**
- B-H2 判定: **成立**（`CAP_HIT` 正好 10 件，全部 `coacd_passed=True`）
- B-H3 判定: **成立**（QUARANTINE 24、REJECTED 6）
- B-H4 判定: **成立**（回收 33、反向 0）
- `pipeline/` diff 为空的证据:

```text
$ git -C <lxc>/cwmj-horizontal diff --stat pipeline/
（无输出）
```

  本卡的全部脚本（`triage_v3.py`、`diag_hammer_bbox.py`、`release_draft.py`、`make_review_page_h1b3.py`）
  都放在结果目录里，没有进 `pipeline/`。

## C 门禁 8（11 件）

预测 C-H1–C-H4 原文（`logs/C-predictions.txt`，跑之前抄录）:

```text
C-H1: 11 件的步进全部 finite=True
C-H2: 11 件的物体像素占比全部 >= 1%，cpu_std 全部 >= 1.0
C-H3: 本次的 floor 与 H1a-4 的 40.179 相差不超过 0.5
C-H4: 11 件中门禁 8 FAIL <= 2 件
```

逐件表（数据来源：`gate8_recover.json`；标记来自 `b/triage_v3.csv`）:

| id | finite | 物体像素 % | cpu_std | MAE obj | 门禁 8 | v3 标记 |
|---|---|---:|---:|---:|---|---|
| 005_tomato_soup_can | True | 3.518 | 15.69 | 12.90 | PASS | CAP_HIT |
| 048_hammer | True | 2.634 | 7.65 | 14.64 | PASS | BBOX_INFLATION |
| 050_medium_clamp | True | 1.100 | 3.05 | 5.94 | PASS | CAP_HIT;ARTICULATED_CANDIDATE |
| 059_chain | True | 3.304 | 10.58 | 31.43 | PASS | CAP_HIT;ARTICULATED_CANDIDATE |
| 065-b_cups | True | 2.077 | 16.71 | 4.71 | PASS | CAP_HIT |
| 065-g_cups | True | 2.206 | 15.64 | 4.78 | PASS | CAP_HIT |
| 065-h_cups | True | 2.404 | 15.68 | 5.23 | PASS | CAP_HIT |
| 065-j_cups | True | 3.184 | 18.22 | 5.27 | PASS | CAP_HIT |
| 070-a_colored_wood_blocks | True | 3.520 | 15.09 | 11.52 | PASS | CAP_HIT |
| 072-a_toy_airplane | True | 2.573 | 14.08 | 13.40 | PASS | CAP_HIT |
| 077_rubiks_cube | True | 4.094 | 10.82 | 10.70 | PASS | CAP_HIT |

本轮 floor 与 H1a-4 floor 的对照（含基线逐件数值；本列对照来源 `gate8_recover.json` 与
`h1a4-20260918T080454Z/gate8_fill.json`）:

| 基线 | 本轮 mae_object | H1a-4 mae_object | 相同 |
|---|---:|---:|---|
| akita_black_bowl | 40.1788908765653 | 40.1788908765653 | 是 |
| basket | 30.0607… | 30.0607… | 是 |
| chefmate_8_frypan | 10.7454… | 10.7454… | 是 |
| glazed_rim_porcelain_ramekin | 11.9290… | 11.9290… | 是 |
| （floor = 四者最大值） | **40.1788908765653** | **40.1788908765653** | 差 **0.0000** |

- C-H1 判定: **成立**（11/11 `finite=True`）
- C-H2 判定: **成立**（最小物体像素 **1.100%** ≥ 1%，最小 `cpu_std` **3.05** ≥ 1.0）
- C-H3 判定: **成立**（floor 差 0.0000 ≤ 0.5；四件基线逐件逐位相同）
- C-H4 判定: **成立**（FAIL **0** 件 ≤ 2）
- GPU 日志两条文件名 + 前后 nvidia-smi:
  - `2026-09-18_横向_占用-GPU0-H1b3.md`、`2026-09-18_横向_释放-GPU0-H1b3.md`
  - 开工前 363 MiB / 0% → 结束后 **363 MiB / 0%**

## D 048_hammer

预测 D-H1–D-H2 原文（`logs/D-predictions.txt`，跑之前抄录）:

```text
D-H1: 外扩集中在单个轴（不是三轴均匀）
D-H2: 超出量最大的那一片，其超出量 >= 总外扩量的一半
```

三轴差值表（数据来源 `d/hammer_bbox.json`）:

| 项 | x | y | z |
|---|---:|---:|---:|
| 视觉包围盒 mm | 182.200 | 332.722 | 32.862 |
| 碰撞包围盒 mm | 132.178 | 261.175 | 33.113 |
| 整体 AABB 绝对差 mm | 0.845 | 0.879 | 3.136 |
| 逐片外扩合计 mm | 2.676 | 2.559 | **5.350** |

主导片（数据来源 `d/hammer_parts.csv`）:

| 项 | 值 |
|---|---|
| 片号 | **part 0** |
| 体积 | 250107.74 mm³ |
| 超出量 | **3.889 mm** |
| 方向 | **z−** |
| 占总外扩比例 | **0.3674** |

- 结论（均匀 / 单片主导）: 外扩**不是单片主导**。6 片都往 z− 方向超出（每片约 1.28–1.33 mm），
  合计 10.585 mm，最大片只占 36.7%；z 轴合计 5.350 mm，刚过半（50.5%），所以 D-H1 只是**勉强**成立。
- D-H1 判定: **成立（勉强）**（z 轴 5.350 / 合计 10.585 = 50.5% > 50%）
- D-H2 判定: **不成立**（最大片占 36.7% < 50%）
- 叠加图: `render/048_hammer/candidate_collision_visual_overlay_grid.png`（已进复核页第 3 节）
- **未改门禁、未改阈值**

## E 身份与 release-002 草案

- 合并账本路径与覆盖件数: `<lxc>/embodied-data/release/ycb/release-002-draft/ycb-merged-h1b3/`
  覆盖 **55 件**（v3 的全部 ADMITTED_STANDARD），`037_scissors` 以
  `object_id_alias_of="YCB:037-a_scissors"` 记入
- 重复组: **1 组** —— `83dc0861b73141e6` = [`037-a_scissors`, `037_scissors`]（与 H1a-3 一致）
- 草案在册件数 / holds 件数与原因: **在册 48 件 / holds 7 件**
  - 在册 = release-001 的 39 件 + 本卡新增 **9 件**（`005_tomato_soup_can`、`048_hammer`、`065-b_cups`、
    `065-g_cups`、`065-h_cups`、`065-j_cups`、`070-a_colored_wood_blocks`、`072-a_toy_airplane`、`077_rubiks_cube`）
  - holds = 原 5 件 + `050_medium_clamp`、`059_chain`（`ARTICULATED_CANDIDATE`，不作为刚体放行）；
    **没有**门禁 8 未过的件（本轮 0 件 FAIL）
  - 已在 release-001 裁决过的 id（含 holds 里的 5 件）**不再被 v3 覆盖**——第一版脚本会把
    `030_fork`、`037*`、`038_padlock` 重复写进 holds 并误加 `GATE8_FAIL`，已修正
- `release_checks_draft.csv` 通过数: **336 / 336**（48 件 × 7 个门禁，`stamp_ok` 与 `passed` 全为 True）
- status 字段: **`DRAFT (H1b-3)`**，`signed_off` = `{}`（**未签发**）

## F 复核页与同步

- 复核页路径与打开命令: `<relay>/horizontal_review/h1b3-20260918T115524Z/index.html`（四节，14 个裁决项）
- 10 项标准逐项自查:

| 项 | 位置 |
|---|---|
| 1 方法说明 | 第 5 节（v3 通道与标记规则、门禁 8 参数、hammer 诊断、草案生成） |
| 2 表头说明 | 第 6 节 |
| 3 分组 / 分带 | 第 6 节（四节分组） |
| 4 样本清单 | 第 7 节 |
| 5 预测与判定规则 | 第 8 节 |
| 6 数值合理性自检 | 第 9 节 |
| 7 图与表 | 第 1 节 11 件三视角叠加图、第 3 节 hammer 表 + 叠加图、第 2/4 节表 |
| 8 选项 | `放行｜继续保留｜需要更多信息`（11 件逐件）；`接受新规则｜调整标记定义`；`放行｜保留｜再诊断`；`同意签发｜修改名单后签发｜暂不签发` |
| 9 已知局限 | 第 9 节 |
| 10 复现命令 | 第 10 节 |

- `git log --oneline 33f11b2..horizontal/h1`、bundle `list-heads`、bundle sha256、两端 HEAD、
  leftover_rc / secret_rc: 见交付包 `MANIFEST.md` 与交付版同名小节

## 发现的问题 / 反常

1. **D-H2 不成立**：`048_hammer` 的 3.136 mm 外扩不是某一单片突出，而是 **6 片都朝 z− 方向超出
   约 1.3 mm**，最大片只占总外扩的 36.7%（10.585 mm 中的 3.889 mm）。这更像「凸包化的均匀代价」
   而不是「CoACD 数值伪影」——但 z− 单方向集中在 6 片上仍值得看一眼。
2. **D-H1 只是勉强成立**：z 轴占 50.5%，刚过一半；若按「两倍于其他轴」这种更严的"集中"定义，
   它不成立。
3. **`mjcf` 目录数 80 而不是 79**：`072-e_toy_airplane` 编译失败但 MJCF 已落盘，卡里的期望值少算了这一件。
4. **第一版草案脚本会把已裁决件重复写进 holds**：`030_fork`、`037*`、`038_padlock` 七门其实都过，
   所以在 v3 里是 `ADMITTED_STANDARD`，脚本一度把它们重新加进 holds 并误标 `GATE8_FAIL`。
   已改为「release-001 裁决过的 id 不再被 v3 覆盖」，最终 holds = 7。
5. **`BBOX_INFLATION` 标记有 2 件**（`048_hammer` 与另一件），但卡里的回收候选只列了 1 件（`048_hammer`）。
   多出的那件不在 33 件回收清单里（它本来就是 release-001 在册件或已被其它标记处理），因此未进 C 节。
6. **C 节的 11 件全部 PASS**，包括带 `ARTICULATED_CANDIDATE` 的 `050_medium_clamp` 与 `059_chain`——
   门禁 8 只测数值有限与渲染 MAE，与"是不是可动件"无关，这正是它们仍需 hold 的原因。

## 待裁决

1. **11 件候选逐件放行/保留**（复核页第 1 节）：这是本卡要你逐件看的主要内容；
   其中 `050_medium_clamp` 与 `059_chain` 已按裁决不作为刚体放行，但其余 9 件需要你确认。
2. **release-002 是否签发**（复核页第 4 节）：在册 48 / holds 7，`signed_off` 为空，本卡不签发。
3. **`048_hammer` 是否放行**：外扩是 6 片均匀朝 z− 约 1.3 mm，不是单片伪影；
   是接受（凸包化正常代价）还是保留/再诊断。
4. **标记定义是否要收紧**：`CAP_HIT` 当前是「片数 = 42」，与门禁是否 PASS 无关；
   而 `BBOX_INFLATION` 的 3 mm 阈值也让 2 件命中。
5. **`REJECTED` 的 6 件**（结构化拒收）是否需要在下一卡做产参侧的补救。
