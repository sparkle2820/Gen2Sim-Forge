# x4 — 横向协作补课：CoACD 的不可复现性定根因、`collision_hash` v2 是否加剧、纵向自己两处欠账

- 回合：`x4-20260918T130000Z-027042f-coacd-identity`
- 触发：用户要求「检查横向同事的进度」，随后「把缺口和两件落在我们头上的事解决」
- 基线：main `027042f`（本地，未推，领先远端 `2c5743f` 十个提交）；横向最新 `horizontal/h1 = cef01ba`（2026-09-18 12:32Z）
- 状态：**三件全做完**——资源公告补发、`x2` 的迁移代价说法已更正入库、H1r 待裁决 1 已答且带实测

## 0. 结论

1. **CoACD 的运行间不可复现，根因是多线程，不是 seed。** 用横向自己的参数与输入，同机一次会话内：
   `OMP_NUM_THREADS=1` 两遍产出**逐字节相同**（`099737c5f8e9392a`），`=8` 两遍**互不相同**
   （`675f26ac…`、`ee2cbbfb…`），且都与单线程那份不同——三次多线程给三份字节。代价 **2.6×**（69.9 → 182.9 s）。
2. **纵向的 `collision_hash` v2 既不是成因也不是解药。** 在横向留下的 r2/r3 产物的同一份字节上重算：
   v1 与 v2 的区分数完全相同（cracker_box 各 1 键、bowl 各 2 键）。v2 多出的「装配项」没有加剧，也没有缓解。
   这一条是纵向必须自验的——v2 对部件相对位姿更敏感，本有理由担心它把原本稳定的 cracker_box 也弄不稳，实测没有。
3. **哈希翻不翻是间歇的**：`geometry_hash` 是量化描述子，扰动跨过量化边界才改键。横向 7 次记录出 4 个键
   （含 `h1b1b` manifest 的 `2bd6b3df…`，同 `params_sha256`），纵向这两次多线程没翻。部件越多越薄越容易翻，
   正好解释 `024_bowl`（42–54 部件薄壁）不稳、`003_cracker_box`（3 部件）稳。
4. **`params_sha256` 覆盖不到线程数**，所以横向清单里两份 `params_sha` 相同的产物**本来就可能不是同一个配方**。这是清单当前的盲区。
5. **纵向的两处欠账已还**：`x2` 里「迁移代价近似为零」只有前半对（§3）；共享 box 上跑作业没发占用公告（§4）。

## 1. 起因：横向进度核查

远端 `main` 仍是 `2c5743f`——PR#3（纵向已同意）与 PR#1 都没合。同期 `horizontal/h1` 今天推了 12 个提交
（H1a-2 / H1a-3 / H1a-4 / H1b-3），方向是 YCB 85 件规模化入库、门禁 8、分诊 v3、release-001 签发与 release-002 草案。
`horizontal/h0` 的提交**已并入 h1**，所以原定 #3 → #1 → #2 的合并顺序可能已不适用。

核查时发现两件落在纵向头上的事，加上一个纵向自己的协作缺口，构成本轮。

## 2. 待裁决 1：`collision_hash` 的跨机/同机变化

### 2.1 横向报的与实际范围

横向 `h1r` §D：6 份运行 `params_sha` 全同、`parts` 全 42、`all_convex` 全 True，`collision_hash` 出 3 个值
（`9b26bd2c`×4、`b50307fc`、`35eecbfc`），`surface_hausdorff` 在 0.027164–0.029159 间摆。
本轮补一条：`h1b1b/manifests/024_bowl.manifest.json` 记的是 `2bd6b3df412d4257`，`params_sha256` 同为 `19a39953…`
——**同参数第 4 个值**。

### 2.2 根因实验（`scripts/coacd_threads.py`）

参数抄自横向 `.../h1a2-20260918T042816Z/thin/coacd/024_bowl/t0.05/index.json` 的 `parameters`；
输入用横向自己的 `extracted/024_bowl/.../google_16k/textured.obj`（8485 顶点 16384 面）；同一台 lxc、一次会话。

| `OMP_NUM_THREADS` | run 1 顶点字节 sha | run 2 顶点字节 sha | 逐字节一致 | 部件 | 单遍 |
|---|---|---|:--:|---:|---:|
| 1 | `099737c5f8e9392a` | `099737c5f8e9392a` | **是** | 54 | 182.9 / 182.1 s |
| 8 | `675f26acbcc015f3` | `ee2cbbfb0e1e530a` | **否** | 54 | 69.9 / 69.1 s |

轻参数（`mcts_nodes 20 / iterations 150 / depth 3`，4 部件）同向：1 线程两遍 `742e5f5fdadbbed0` 相同，8 线程两遍不同。

`coacd.run_coacd` 的签名里没有线程参数（内部 OpenMP），`seed` 一直是传了的（`coacd_asset_pipeline.py:195,395`），
所以「没定种子」不是解释。指针：`data/coacd_threads_{heavy,light}.log`。

### 2.3 v2 是否加剧（`scripts/coacd_determinism.py`）

在横向留下的 `<lxc>/embodied-data/scratch/h1r-lxc-runs/{003_cracker_box,024_bowl}/{r2,r3}` 的同一份字节上重算：

| 对象 | 运行 | v1 | v2 |
|---|---|---|---|
| 003_cracker_box | r2 / r3 | `4031657abfda5690` / 同 | `18a2c13f0196a403` / 同 |
| 024_bowl | r2 | `9b26bd2c7fa32f3b` | `a6fb778142b185dd` |
| 024_bowl | r3 | `b50307fcdfed2858` | `6e0349ef9d2d8c43` |

v1 复算**逐位重现了横向记录的值**，说明口径一致；v1 与 v2 的区分数相同。指针：
`data/collision_hash_v1_v2_over_archived_runs.txt`。

⚠️ 限度：只有 r2/r3 两份留在盘上（r1 与 relay 的三份没留），所以这是 n=2 的比较，不能排除 v2 在更多样本上表现不同。

### 2.4 给出的建议

A. 签发级运行加 `OMP_NUM_THREADS=1`，并把它与 `coacd_version` 一起记进 `parameters` 旁（代价 2.6×）；
B. 把 `collision_hash` 的语义写明为「标识存下来的那份分解，而非这套参数」，重跑不应被期待复现。
推荐 A + B。最终口径由横向定（清单是他们的），纵向按定下的口径改 docstring。全文见 `reply_to_horizontal.md`。

## 3. 更正：`x2` 的「迁移代价近似为零」

原文只有前半对，已在 `x2-…-collision-identity/decision.md` §1 划掉并附更正：

- 仓库 tracked 的 `pipeline/catalogs/asset_identity_{ledger,audit,fixtures}.json` 里只有占位
  `aaaaaaaaaaaaaaaa` —— **代码与测试不受 v2 影响**，这半句成立；
- 但 `horizontal/h1` 上有真实 v1 键：`h1a-…/identity_ledger.json` 5 个
  （`4031657abfda5690`、`4919cfdaa078bfa5`、`9b26bd2c7fa32f3b`、`a8141a812f29b2c8`、`c35f23dba9555752`），
  h0y / h1a3 / h1a4 三份 `release.json`、h1b1 与 h1b1b 的逐件 manifest 各若干；
- 缓解成立：版本号进哈希输入，v1 键与 v2 键由构造不可能相等，旧清单是**可检测的旧**；
- 正确说法：**迁移不破坏代码，但会让横向已签发的 release-001 与 YCB 身份账本的 `collision_hash` 列失去可比性。**

当时在 PR#2 问横向「H1b-2 的清单里有没有真实键」，没等到回复；本轮自己去分支上查了。

## 4. 缺口：共享 box 的占用公告

横向对共享 lxc 有 `横向_占用-<资源>-<包>.md` / `横向_释放-…` 的约定（见他们 h1a3 / h1a4 / h1b3 的 `logs/`）。
纵向从 09-17 起在同一台机器上跑 W5c 与本轮实验，**一直没发过**。本轮补发，格式照抄，并在里面写明是补发：
`logs/2026-09-18_纵向_占用-CPU-W5c.md`、`logs/2026-09-18_纵向_释放-CPU-W5c.md`。

公告里带了一条对横向有用的告警：`coacd_solid_metrics.measure_solid_coverage` 在 41 万面网格上峰值
**32.6 GB** 常驻内存并在另一件上被 OOM 杀掉（纵向 `w5c` 回合实测），横向若对 `NOT_ADJUDICABLE` 的件重试该度量需先限内存。

时间上没有冲突：横向 H1b-3 占用 GPU0 是 2026-09-18 12:00–12:03 UTC 且已释放，纵向的作业全是纯 CPU。

## 5. 相互印证

`measure_solid_coverage` 的 `REFUSED` 不是 YCB 特有：纵向今天在 TRELLIS.2 生成罐的体素修复网格上撞到同一条
（基准罐 containment 0.784 < 0.9；横向 `024_bowl` 是 0.532）。成因同类——修复/重建后的网格 `is_watertight=True`
却带贯穿孔道（基准罐 Euler −112），winding-number 内外测试失效。

## 6. 没做的

- **没能发 PR 评论**：本机没有 `gh`，`api.github.com` 匿名访问私有仓返回 404。回复只能作为回传文档入库，
  等推送后横向才看得到。若要今天就送达，需要另外的渠道。
- **没有替横向改他们的清单**：`OMP_NUM_THREADS` 记不记进 `parameters`、旧列重算还是标版本，都是横向的决定。
- **v2 的 n=2 限度**（§2.3）；未在 42 部件档位上复现出哈希翻转本身（只复现了它的成因——字节级不可复现）。
- PR#1 的重新评审、`check_mass` 的 v4 修法：仍排在 PR#1 合并之后。

## 7. 坑

- `wsl.exe -- bash -c "... \$VAR ..."` 里的变量会被外层吃掉，路径要写死进脚本；Git Bash 还会把
  `/home/...` 改写成 `C:/Program Files/Git/home/...`，调 WSL 内路径得走 PowerShell 或 `MSYS_NO_PATHCONV=1`。
- `OMP_NUM_THREADS` 必须在 `import coacd` **之前**设置，否则不生效。
- 横向的 `embodied-data/derived/ycb/h1b2-*` 目录对纵向不可读（Permission denied），同名内容在 `h1a2-*` 下可读。
