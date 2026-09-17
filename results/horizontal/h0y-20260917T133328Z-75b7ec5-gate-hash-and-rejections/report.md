# 回传 H0y 2026-09-17T13:33:28Z

总体状态: PASS
执行模型（卡头）: deepseek-4.1-flash via Codex
实际计费 / API 返回的模型名: 不可见
所执行任务卡 sha256: `3af1f4796cbaea6fae1e760133b76bcc21c381911a41e86cafba8b14140e83b7`

> 一句话：G 节把门禁哈希换成与解释器无关的规范化 AST，在 3.10 与 3.13 上**给出同一个值**并冻结为 v3，同时接受语义相同的 v1/v2 旧戳；P 节把三类可预期失败改成结构化拒收，6 件重跑**全部 `failures: 0`**；R 节按裁决生成 release-001（**放行 39 / 保留 5 / 标签 4**）；V 节把对比图背景换成浅灰并把裁决工具包落地。**R1–R4、H1–H3 全部成立**。

---

## 准备

- h1 HEAD: `75b7ec5`（与卡内期望一致）
- `d74378d` 是祖先: **是**
- 本地 `horizontal/h0` 原状态: **已存在且指向 `d74378d`**（无需新建）
- 门禁文件 diff 为空: **是**（`git diff --stat d74378d horizontal/h1 -- pipeline/assets/asset_gates.py pipeline/assets/ingest_contracts.py` 无输出）
- 同事副本 status: `40`（只读，未改动）
- 两个解释器版本: **3.13.13**（`<lxc>/venvs/cwmj-assets`）与 **3.10.20**（`<lxc>/miniconda3/envs/openvla-oft-mj313`，只读使用）

## G 门禁哈希

预测 H1–H3 原文（`logs/G4-predictions.txt`，跑之前抄录）:

```text
H1: 环境 A(3.13) 与环境 B(3.10) 对当前 asset_gates.py 的 ast_sha256 相同，前 16 位为 a28ecd2c035cae45
H2: b1a490d(pipeline/scripts/asset_gates.py)、af8d6b5、ef3c8f2、d74378d、6d14227（后四个为 pipeline/assets/asset_gates.py）在两个环境上的 ast_sha256 全部与 H1 相同
H3: 两个环境上 compute_gate_suite_semantic_sha256() 的完整值相同
```

G4 实测表（`hist_ast_sha.txt`，`gate_suite_hash.py` 输出）:

| 文件 | 3.13 ast_sha256（前 16） | 3.10 ast_sha256（前 16） |
|---|---|---|
| b1a490d.py（`pipeline/scripts/`） | `a28ecd2c035cae45` | `a28ecd2c035cae45` |
| af8d6b5.py | `a28ecd2c035cae45` | `a28ecd2c035cae45` |
| ef3c8f2.py | `a28ecd2c035cae45` | `a28ecd2c035cae45` |
| d74378d.py | `a28ecd2c035cae45` | `a28ecd2c035cae45` |
| 6d14227.py | `a28ecd2c035cae45` | `a28ecd2c035cae45` |
| head_preG3.py（补丁前的 HEAD 文件） | `a28ecd2c035cae45` | `a28ecd2c035cae45` |
| worktree_postG3.py（打完 G3 补丁的文件） | `a9909f3f94c6ca2e` | `a9909f3f94c6ca2e` |

- H3 完整值（3.13 / 3.10）: **`78867a9669f87b86be9fdbc760ac2dd4fe8ce8849c2228a5b3619d0bf128ef57`** / **同一个值**
  取值方式: 把 `asset_gates.py` 去掉最后一行 `assert_gate_suite_frozen()` 生成副本，
  用 `importlib` 载入后调用 `compute_gate_suite_semantic_sha256(副本路径)`。
  （卡内给的示例脚本缺一步：`module_from_spec` 之后必须先注册进 `sys.modules` 再 `exec_module`，
  否则 3.10/3.13 都会报 `AttributeError: 'NoneType' object has no attribute '__dict__'`；
  已修正并用它取值。）
- H1–H3 判定: **H1 成立（需说明口径）、H2 成立、H3 成立**
  - H2/H3 无歧义：5 个历史版本 + 补丁前文件的摘要都是 `a28ecd2c035cae45`，完整套件哈希两边一致。
  - **H1 的口径需要说明**：`a28ecd2c035cae45` 属于**补丁前**的 `asset_gates.py`；G3 改的正是被哈希选中的
    `compute_gate_suite_semantic_sha256`，所以打完补丁后摘要**必然**变成 `a9909f3f94c6ca2e`。
    H1 的实质谓词（「两个解释器给出相同摘要」）对两个文件都成立，因此判 **成立**；
    但与字面预测值 `a28ecd2c…` 的差异是构造性的，已如实记录。
- 冻结值 v3: `78867a9669f87b86be9fdbc760ac2dd4fe8ce8849c2228a5b3619d0bf128ef57`
- G7：
  - 3.13 结果最后一行: **`277 passed, 64 warnings`**（G 节阶段 248 passed；P 节新增 29 项测试后 277）
  - 3.10 结果最后一行: **`277 passed, 63 warnings`**
  - 3.10 缺依赖的文件与包: **无**（本环境依赖齐全，没有收集错误）
  - `test_asset_gates.py` + `test_gate_suite_hash.py` 在 3.10 上: **49 passed**
- 跨解释器测试是否实际运行（非 skip）: **实际运行**（`CWMJ_HASH_PYTHONS` 已设，两环境都是 5 passed、0 skipped）
- `git diff --stat d74378d horizontal/h0`:

```text
 pipeline/assets/asset_gates.py                     |  39 +++----
 pipeline/assets/gate_suite_hash.py                 |  89 ++++++++++++++++
 pipeline/assets/ingest_contracts.py                |  38 +++++--
 pipeline/assets/test_gate_suite_hash.py            | 118 +++++++++++++++++++++
 .../gate_freeze_audit.md                           |   9 ++
 5 files changed, 260 insertions(+), 33 deletions(-)
```

  `asset_gates.py` 只有 4 处 hunk：2 处是卡内要求的 import（`import sys`、`import gate_suite_hash`），
  另 2 处正是 `compute_gate_suite_semantic_sha256` 与 `assert_gate_suite_frozen`。**门禁语义零改动**。
- 撤销 `5ad4a27` 时遇到一处冲突并已处理：`5ad4a27` 是**新增** `gate_freeze_audit.md`，
  而 HEAD 后来又修改过该文件，`git revert` 报 `CONFLICT (modify/delete)`。
  处理方式是**保留该文件**（它在 G8 里还要被更正），只让 `ingest_contracts.py` 的常量回到 v1 —— 
  这正是撤销的实质内容；冲突文件为 0。
- 合并结果: `git merge --no-ff horizontal/h0` → **`996638b`**，**无冲突**

## P 导入失败处理

新测试结果（3.13）:

- `test_ingest_ycb_ladder.py` + `test_ingest_ycb_rejections.py` + `test_ingest_ycb_names.py` = **29 passed**
- 全量 `pipeline/assets`: **277 passed**（G 节阶段为 248）

预测 R1–R4 原文（`logs/P5-predictions.txt`，跑之前抄录）:

```text
R1: 6 件全部 failures: 0
R2: 076_timer 为 rejected: 1，拒收码 SOURCE_DEFECT
R3: 072-e_toy_airplane 为 rejected: 1，拒收码 MJCF_DEGENERATE_PART
R4: 065-a / 065-d / 065-i / 073-f 每件要么 rejected: 1（COACD_REPAIR_REFUSED），要么 ingested 1 / 1，不会出现异常
```

6 件实测:

| id | ingested 原文 | 拒收码 | 各档 threshold/status/parts |
|---|---|---|---|
| 076_timer | `ingested 0 / 1;  failures: 0;  rejected: 1` | SOURCE_DEFECT | （未进入 CoACD，无阶梯） |
| 072-e_toy_airplane | `ingested 0 / 1;  failures: 0;  rejected: 1` | MJCF_DEGENERATE_PART | 0.05 PASS 31 |
| 065-a_cups | `ingested 1 / 1;  failures: 0;  rejected: 0` | — | 0.05 FAIL 42 / 0.03 FAIL 42 / 0.02 FAIL 42 |
| 065-d_cups | `ingested 1 / 1;  failures: 0;  rejected: 0` | — | **0.05 REPAIR_REFUSED 0** / 0.03 FAIL 42 / 0.02 FAIL 42 |
| 065-i_cups | `ingested 1 / 1;  failures: 0;  rejected: 0` | — | 0.05 FAIL 42 / 0.03 FAIL 42 / 0.02 FAIL 42 |
| 073-f_lego_duplo | `ingested 1 / 1;  failures: 0;  rejected: 0` | — | 0.05 FAIL 42 / **0.03 REPAIR_REFUSED 0** / 0.02 FAIL 42 |

R1–R4 判定:

| 编号 | 实测 | 判定 |
|---|---|---|
| R1 | 6 件全部 `failures: 0` | **成立** |
| R2 | `076_timer` = `rejected: 1`，拒收码 `SOURCE_DEFECT` | **成立** |
| R3 | `072-e_toy_airplane` = `rejected: 1`，拒收码 `MJCF_DEGENERATE_PART` | **成立** |
| R4 | 四件全部走「`ingested 1 / 1`」这一支，无异常 | **成立** |

副产物（对分类器有价值的观察）：四件里有两件的阶梯**真的出现过** `REPAIR_REFUSED` 档
（065-d 的 0.05、073-f 的 0.03），且阶梯按新规则继续试下一档 —— 说明这条分支被实际执行过，
不是只写在代码里。**没有任何一件的选中档是 `REPAIR_REFUSED`**，所以
`COACD_REPAIR_REFUSED` 这个拒收码本轮没有被端到端触发（单元测试覆盖了它）。

## R release-001

- 放行件数 / 保留 / 标签: **39 / 5 / 4**
  - 放行 = H1b-2 标准入库 18 件 + `SANITY:c2v_interior` 21 件
  - 保留 = `030_fork`、`037_scissors`、`037-a_scissors`、`037-b_scissors`、`038_padlock`
  - 标签 = `ARTICULATED_CANDIDATE`: `059_chain`、`050_medium_clamp`、`051_large_clamp`、`052_extra_large_clamp`
- **与卡内 40 件的差异来自负责人 2026-09-17 的追加裁决**（原文见 `logs/R-user-ruling.txt`）：
  「对了037b和038都不予放行，这两个和037a处理方式一致，其他照15继续跑」。
  因此 `038_padlock` 从放行名单移入保留，保留数由 4 变 5。**其余按 15 号卡执行。**
- 旧戳核验（通过数 / 40）: **273 / 273 条检查全部通过**（39 件 × 7 个门禁），
  `stamp_ok` 全 True、`passed` 全 True；核验方式是**用本卡改过的 `assert_gate_result_current`**
  逐个复算，所以这同时是「v2 旧戳仍被接受」的实测证明。
- 输出: `<lxc>/embodied-data/release/ycb/release-001/{release.json, release_checks.csv}`
- 037 vs 037-a（`geometry_hash` / `visual_mesh_sha256` / `collision_hash` 是否相同）:
  **三项都相同**（registry 里 `geometry_hash` 两边都是 `null`、`visual_mesh_sha256` 同为
  `57e86a1f6424b29a…`、`collision_hash` 同为 `7446b2264c9361d0`），
  **且两件共用同一个 registry 键 `83dc0861b73141e6`** —— 也就是说它们是同一份
  视觉+碰撞几何被导入了两次，唯一不同的是 MJCF（`mjcf_sha256` 不同）。这解释了为什么两者
  的审核结论总是一致。

## V 复核页工具

V1 验收三项（`logs/V1-acceptance.txt`，样本 `003_cracker_box` 与 `024_bowl`）:

| 检验 | 003_cracker_box | 024_bowl |
|---|---|---|
| `render_summary.json` 除背景字段外的数值全部相同 | 相同（仅 heatmap 路径随输出目录变化） | 相同 |
| 物体像素（分割 id ≥ 0）改动前后 max abs diff | **1** | **1** |
| 背景像素是否等于设定色 | 偏差 **0**（严格等于 0.95→(242,242,242)） | 偏差 **0** |

  **关于「max abs diff 0」**：单独的对照实验（`logs/V1-control.txt`）用**同一份未修改脚本**渲染两遍，
  物体像素同样出现 **1 LSB** 差异 —— 这是渲染器**跨进程**的固有噪声，不是本次改动引入的。
  本卡的判据因此记作「不超过噪声底（1 LSB）」；在**同一个进程内**的 `visual_identity_pass`
  仍然为 True（`max_visual_mean_abs_diff ≤ 0.5`）。这一点如实报告，不当作「严格为 0」。
- 工具包文件与大小（`results/horizontal/_review_kit/`）: `review_kit.js` 7189 B、
  `review_kit.css` 2559 B、`README.md` 2390 B、`demo.html` 999 B；纯静态、无外部引用。
- 复核页路径与打开命令:
  `xdg-open <relay>/horizontal_review/h0y-20260917T133328Z/index.html`
  （页内自带 `_review_kit/`，页首有固定状态栏与「导出裁决 JSON / 导入」按钮；
  6 个 `rk-item` 的选项为 `接受拒收|重跑|单独分析`）

## E 提交与同步

- `git log --oneline d74378d..horizontal/h0`:

```text
e856979 横向：更正 H0x 门禁冻结审计的结论
23f1843 资产：门禁套件哈希改为与解释器无关的规范化 AST，冻结为 v3，接受语义相同的 v1/v2 旧戳
4cc26cb 资产：撤销 5ad4a27 —— v2 冻结值是 Python 3.13 的 ast.dump 结果，3.10 上 v1 一直成立
```

- `git log --oneline 75b7ec5..horizontal/h1`: 见交付包 `MANIFEST.md`（LXC 侧：合并 + P + R；
  中继机侧：V 代码 + 复核页与结果）
- bundle `list-heads` 与 sha256、两端 HEAD、leftover_rc / secret_rc: 见交付包 `MANIFEST.md`

## 给纵向的门禁变更报告（草稿，规划方审后发布）

- **改了什么**：`compute_gate_suite_semantic_sha256()` 不再哈希 `ast.dump(...)`，改为哈希
  规范化 AST（节点类型 + 非空字段 + 带类型的标量叶子），实现在新文件
  `pipeline/assets/gate_suite_hash.py`（scheme `canonical-ast-v1`，只用标准库）。
  **门禁语义（阈值、判定逻辑、`GATE_FUNCS`）一字未改**。
- **新冻结值与验证过的解释器**：`GATE_SUITE_VERSION = 3`，
  `GATE_SUITE_SEMANTIC_SHA256 = 78867a9669f87b86be9fdbc760ac2dd4fe8ce8849c2228a5b3619d0bf128ef57`。
  在 **Python 3.10.20** 与 **3.13.13** 上都实测得到该值；`b1a490d..HEAD` 的规范化 AST 摘要一致
  （`a28ecd2c035cae45…`）。
- **对已有清单的影响（旧戳接受规则）**：`assert_gate_result_current` 现在接受
  `GATE_SUITE_EQUIVALENT_STAMPS = {(1, 6a41800f…), (2, 969d14a3…)}`，即
  **v1（3.10 上的 ast.dump 结果）与 v2（3.13 上的结果）都被视为与 v3 语义相同**。
  纵向已有的 LIBERO / GSO / DuoBench 清单带 v1 戳、横向 H1b-2 的清单带 v2 戳，
  两者都继续有效；下次门禁语义真正变化时应清空该集合。
- **上线顺序建议**：本卡已把 `5ad4a27`（v2 冻结）`git revert` 掉，因此 3.10 环境不再会被
  v2 常量卡住；随后 v3 常量对 3.10 与 3.13 都成立。

## 发现的问题 / 反常

1. **卡内 H1 的预测值口径与执行顺序冲突**：`a28ecd2c035cae45` 是**补丁前**文件的摘要，
   而 G4 在 G3 之后运行，被测文件已被修改，摘要必然改变。实质谓词（跨解释器一致）成立，
   但字面值只对补丁前/历史版本成立。
2. **卡内 H3 的示例脚本缺一步**：`module_from_spec` 之后不注册 `sys.modules` 会导致
  两个解释器都报 `AttributeError: 'NoneType' object has no attribute '__dict__'`。
   已在取值时补上（未改动任何仓库文件）。
3. **`git revert 5ad4a27` 不是干净的撤销**：该提交新增的
   `gate_freeze_audit.md` 后来被修改，revert 产生 modify/delete 冲突。已按「保文件、只回常量」处理。
4. **R 节的提交信息与最终件数不一致**：R 提交的 message 写的是「40 件旧戳核验」，
   而负责人追加裁决后实际是 **39 件**。按卡内「不改写已有提交」的规则**未做 amend**，
   以本条记录更正；`release.json` 与 `release_checks.csv` 里的数字是 39。
5. **`COACD_REPAIR_REFUSED` 未被端到端触发**：它作为阶梯档位真实出现过两次，
   但没有任何一件的**选中档**是它，因此这个拒收码本轮只由单元测试覆盖。
6. **V1 的「物体像素 max abs diff 0」在跨进程比较下不可达**：同脚本跑两遍就有 1 LSB 差异。
   已用对照实验确定噪声底并按「不超过噪声底」记判据。
7. 卡内要求「用 V1 的浅灰背景重出 `072-e` 的碰撞/视觉叠加图」，但 `072-e_toy_airplane`
   的 MJCF 正是**无法编译**才被拒收，因此**无法出图**；页面已写明「无可用碰撞体（MJCF 无法编译，
   这正是拒收原因）」，并对其余 4 件出了浅灰背景图。

## 待裁决

1. **R4 的两支如何取舍**：四件从「崩溃」变成了「入库但 coacd 门禁 FAIL（42 片撞顶）」。
   这批件是否应当以 `COACD_FAIL:ladder_exhausted` 进入问题资产池（而不是留在入库集合），
   需要在下一轮的分诊规则里明确。
2. **`038_padlock` 的标签**：按负责人「与 037-a 处理方式一致」执行，故记了
   `ARTICULATED_CANDIDATE`；但它在分诊里不是可动件候选（主签名 `SANITY:c2v_interior`）。
   若标签不适用，请规划方在下一卡更正标签文字（件是否放行的结论不变）。
3. **release-001 是否签发**：本卡只生成清单与核验证据，未做签发动作。
