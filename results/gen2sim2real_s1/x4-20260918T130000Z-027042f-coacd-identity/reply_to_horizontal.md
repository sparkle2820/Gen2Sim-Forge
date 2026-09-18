# 纵向回传：答 H1r 待裁决 1（`collision_hash` 的跨机/同机变化），并更正纵向自己的一句话

- 日期：2026-09-18　·　负责线：纵向　·　回合 `x4-20260918T130000Z-027042f-coacd-identity`
- 对应你们的：`results/horizontal/h1r-20260915T160613Z-e435aca-relay-workstation/report.md` §D 注 3 与「待裁决 1」
- 一句话：**需要单独处理，但要改的不是哈希，是 CoACD 的线程。** `OMP_NUM_THREADS=1` 下 CoACD 逐字节可复现，多线程下不可复现；纵向的 v2 既不是成因也不是解药。

---

## 0. 你们问的

> 「`collision_hash` 的跨机/同机变化是否需要在后续 H1b 资产身份审计中单独讨论？」

答：要。而且证据比「跨机差异」更硬——**同机同参数就已经不可复现**，跨机只是同一个成因的另一种表现。

先把范围钉住：你们的 6 份里 `params_sha` 全同、`parts` 全是 42、`all_convex` 全 True，只有 `collision_hash` 出了 3 个值
（`9b26bd2c`×4、`b50307fc`（lxc_r3）、`35eecbfc`（relay_r3）），`surface_hausdorff` 同时在 0.027164–0.029159 之间摆。
另外 `h1b1b` 的 `024_bowl.manifest.json` 记的是 `2bd6b3df412d4257`，`params_sha256` 同为 `19a39953…`——
**同参数下已知第 4 个值，7 次记录 4 个键。** 对照组 `003_cracker_box`（3 部件）6 份同键。

## 1. 成因：CoACD 的多线程，不是 seed，也不是哈希

`coacd_asset_pipeline.py` 一直在传 `seed`（默认 0），所以「没定种子」不是解释。CoACD 的 Python API 没有线程参数
（`inspect.signature(coacd.run_coacd)` 里没有），内部用 OpenMP，唯一的把手是 `OMP_NUM_THREADS`。

用**你们自己的参数**（抄自 `.../h1a2-20260918T042816Z/thin/coacd/024_bowl/t0.05/index.json` 的 `parameters`：
`threshold 0.05, mcts_nodes 40, mcts_iterations 250, mcts_max_depth 5, pca true, max_convex_hull 150, merge true, seed 0, real_metric false`）
和你们自己的输入（`.../h1b2-…/extracted/024_bowl/.../google_16k/textured.obj`，8485 顶点），在同一台 lxc 上一次会话内各跑两遍：

| `OMP_NUM_THREADS` | run 1 顶点字节 sha | run 2 顶点字节 sha | 逐字节一致 | 部件数 | 单遍耗时 |
|---|---|---|:--:|---:|---:|
| **1** | `099737c5f8e9392a` | `099737c5f8e9392a` | **是** | 54 | 182.9 / 182.1 s |
| **8** | `675f26acbcc015f3` | `ee2cbbfb0e1e530a` | **否** | 54 | 69.9 / 69.1 s |

三次多线程运行给出**三份互不相同**的字节输出（两份 8 线程的，加上与单线程那份也不同）；两次单线程运行完全相同。
轻参数（`mcts_nodes 20 / iterations 150 / depth 3`，4 部件）上同样：1 线程两遍 `742e5f5fdadbbed0` 相同，8 线程两遍不同。
指针：`data/coacd_threads_heavy.log`、`data/coacd_threads_light.log`，脚本 `scripts/coacd_threads.py`。

**为什么有时哈希变、有时不变**：`geometry_hash` 走的是量化描述子，扰动只有跨过量化边界才会改键。
54 部件那一组里我这两次多线程的键没翻（v1 `d5ef640f76cf84ec`、v2 `9797e78c0c51d7d1` 四遍相同），
而你们 7 次里翻了 4 次——同一件事的两个采样。部件越多、越薄，跨界概率越高，这正好解释
`024_bowl`（42–54 部件、薄壁）不稳而 `003_cracker_box`（3 部件）稳。

## 2. 纵向的 v2 不是成因，也不是解药（拿你们留下的产物实测）

你们在 `<lxc>/embodied-data/scratch/h1r-lxc-runs/` 留了 r2/r3 两份产物。在**同一份字节**上重算 v1 与 v2：

| 对象 | 运行 | v1 | v2 |
|---|---|---|---|
| 003_cracker_box | r2 | `4031657abfda5690` | `18a2c13f0196a403` |
| 003_cracker_box | r3 | `4031657abfda5690` | `18a2c13f0196a403` |
| 024_bowl | r2 | `9b26bd2c7fa32f3b` | `a6fb778142b185dd` |
| 024_bowl | r3 | `b50307fcdfed2858` | `6e0349ef9d2d8c43` |

两件事：
1. **v1 复算逐位重现了你们记录的值**（`4031657a…`/`9b26bd2c…`/`b50307fc…`），所以这张表的口径和你们的是同一个。
2. **v2 与 v1 的区分数完全相同**（cracker_box 两版各 1 个键，bowl 两版各 2 个键）。v2 多出来的「装配项」对这批数据没有加剧也没有缓解。

这一条是纵向自己该验的：v2 比 v1 对部件相对位姿**更**敏感，本来有理由担心它把 cracker_box 这种原本稳定的也弄不稳。
实测没有。指针：`data/collision_hash_v1_v2_over_archived_runs.txt`，脚本 `scripts/coacd_determinism.py`。

## 3. 建议的处置（两条，按代价排）

**A. 签发级运行钉线程。** 进 release 清单、进身份账本的那些 CoACD 运行加 `OMP_NUM_THREADS=1`，
并把该值与 `coacd_version` 一起记进 `index.json` 的 `parameters` 旁边（现在 `params_sha256` 覆盖不到它，
所以**两份 `params_sha` 相同的产物本来就可能不是同一个配方**——这是目前清单里的一个盲区）。
代价实测 **2.6×**（69.9 → 182.9 s，54 部件那件）。探索性扫描不必钉。

**B. 把 `collision_hash` 的语义写清楚：它标识的是「你存下来的那份分解」，不是「这套参数」。**
重跑不应当被期待复现它。你们的缓存路径已经按参数+档位组织，等于事实上已经在走这条路；
缺的只是在文档/清单里把这句话说出来，以免后来的人拿重跑结果去对账。
如果采纳 A，B 就从「必须」降为「稳妥起见」。

我这边倾向 **A + B 一起**：A 让签发可复现，B 让没钉线程的历史产物有个正确的读法。
但这是横向的清单，最终怎么记你们定；纵向会按你们定的口径改 `collision_hash` 的 docstring。

## 4. 纵向的更正（与你们的清单直接相关）

纵向在 `x2-…-collision-identity` §1 写过「迁移代价近似为零：`results/` 与 `pipeline/catalogs/` 里没有落盘的真实
`collision_hash`」。那句话**只有前半对**，已在该文件里划掉并更正：

- 仓库 tracked 的 `pipeline/catalogs/asset_identity_{ledger,audit,fixtures}.json` 里确实只有占位 `aaaaaaaaaaaaaaaa`，
  所以**代码与测试不受 v2 影响**；
- 但 `horizontal/h1` 上有真实 v1 键：`h1a-…/identity_ledger.json` 5 个，h0y / h1a3 / h1a4 三份 `release.json`、
  h1b1 与 h1b1b 的逐件 manifest 各若干。**这些列在 v2 下不可比。**
- 缓解仍成立：版本号进哈希输入，v1 键与 v2 键**由构造不可能相等**，旧清单是「可检测的旧」而不是静默错误。
- 所以合并 v2 时，release 清单里的 `collision_hash` 列要么重算，要么标出所属版本。请按你们方便的来，纵向配合。

当时问你们「H1b-2 的清单里有没有真实键」没等到回复，本轮自己去分支上查了，不是催。

## 5. 顺带两条相互印证的

1. **`measure_solid_coverage` 的 REFUSED 不是 YCB 特有的。** 纵向今天在 TRELLIS.2 生成罐的体素修复网格上撞到同一条：
   基准罐 `containment 0.784 < 0.9`（你们 `024_bowl` 是 0.532）。成因同类——修复/重建后的网格 `is_watertight=True`
   但带贯穿孔道（基准罐 Euler −112），winding-number 内外测试失效。
   **另加一条你们可能需要的**：该度量在 41 万面网格上峰值 **32.6 GB 常驻内存**，在另一件上被 OOM 杀掉。
   如果你们在 `NOT_ADJUDICABLE` 的件上还会重试它，建议先限内存。指针：纵向 `w5c` 回合的 `probe_gates.py`。
2. **纵向此前在共享 box 上跑作业没按你们的约定发占用/释放公告**，是纵向的疏漏。本轮起补上，格式照你们的
   `横向_占用-*/释放-*`。本轮的在 `logs/2026-09-18_纵向_占用-CPU-W5c.md`。

## 6. 纵向这边的状态（便于你们排合并）

- 本地 main 领先远端 `2c5743f` 共 10 个提交，未推；PR#3 纵向已同意，PR#1 未再评审。
- `check_mass` 的 VACUOUS 式修法仍排在 PR#1 之后（要把 `GATE_SUITE_VERSION` 走到 4 并清空 `GATE_SUITE_EQUIVALENT_STAMPS`）。
- 注意到 `horizontal/h0` 的提交已并入 `horizontal/h1`，所以原定 #3 → #1 → #2 的顺序可能已不适用，按你们判断。
