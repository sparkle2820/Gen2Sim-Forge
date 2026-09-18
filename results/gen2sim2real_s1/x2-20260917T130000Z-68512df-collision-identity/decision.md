# 横向协作：PR#3 评审、PR#2 回复，以及按横向发现修掉 `collision_hash` 的位置盲区

- 回合：`x2-20260917T130000Z-68512df-collision-identity`
- 触发：横向（Chenxibenxi）在 PR#2 的评论里给纵向三条发现；PR#3 从 PR#1 拆出、请纵向在 3.10 上复核
- 基线：main `68512df`（本地，未推）；PR#3 的 base 是远端 main `2c5743f`
- 状态：**PR#3 已同意；PR#2 已回复；三条发现里两条核实成立、一条已在仓库有记载；能立刻做的那条已做完并入库**

## 0. 结论

1. **PR#3 同意合并**，并在纵向的 Python 3.10 上跑了它请我们跑的全量：新增测试 2 passed，`pipeline/assets` 243、`pipeline/meta` 135(+1 skipped)、`pipeline/appearance` 284(+2 skipped)，全绿。它的引导写法虽是固定一层，但 `meta/test_modpath_bootstrap.py` 会静态求值并比对真实 `pipeline/`，所以文件哪天挪深一层是**守护先红**而不是 import 悄悄坏掉。
2. **横向给纵向的三条，核实结果**：`check_mass(mass, mass, …)` 恒真——**成立**；`collision_hash` 与部件位置无关——**成立，而且比报告的更彻底**（原地旋转一个部件同样瞒得过去）；MuJoCo XML writer 不写 `inertiagrouprange`——**仓库里已有记载**，横向补上的是源码层归因，不需要改代码。
3. **`collision_hash` 已修并入库**（`COLLISION_HASH_VERSION = 2`，9 个新测试，`pipeline/assets` 260 passed）。
4. **`check_mass` 不能现在改**，原因是一条本轮才看清的顺序约束（§3），已在 PR#2 更正我先前「这一轮就改」的说法。

## 1. `collision_hash` 的位置盲区

**缺陷**：`collision_hash` = 各部件 `geometry_hash` 排序后拼接（`asset_registry.py:250-260`），而 `geometry_hash` 先 `v - mean` 再按 rms 归一（`:128-151`）——**对每个部件各自的平移、旋转、均匀缩放都不敏感**。把一个部件挪开 5 cm 重写 OBJ，键逐字不变：同一个身份，不同的物体。

**修法**：键 = sha256(版本 ‖ 排序后的逐部件 `geometry_hash` ‖ 所有部件顶点**拼接后**的 `geometry_hash`)。

拼接项为什么比「加部件质心」好：它是一个点集，对**整个装配**的刚体运动与均匀缩放不变（`geometry_descriptor` 用协方差特征值与径向直方图，两者都与点的顺序无关，所以部件顺序也不影响），但任一部件相对其它部件**平移或旋转**都会改变它。横向报的是平移那一半；旋转那一半同样瞒过 v1，一并封上。

两项都要保留：拼接项分不开「一个部件」与「填满同一空间的两个部件」，逐部件项管这条。

版本号进哈希输入，所以 v1 键与 v2 键**由构造不可能相等**——同一份 parts 在两套口径下碰巧同键是最难查的错。

**已知限度**（写在 docstring 里）：`geometry_descriptor` 按顶点数加权，某个部件网格特别密时会主导拼接项。这是描述子固有的，不是本次引入。

~~**迁移代价近似为零**：`results/` 与 `pipeline/catalogs/` 里没有落盘的真实 `collision_hash`，只有 `asset_identity_fixtures.json` 的占位 `aaaaaaaaaaaaaaaa`。已在 PR#2 问横向 H1b-2 的清单里有没有，若有就把版本切换做成可选参数。~~

> ⚠️ **上一段已更正（2026-09-18，`x4-…-coacd-identity`）**。当时问横向的那个问题没等到回复，本轮自己去 `horizontal/h1` 上查了：
>
> - **仓库 tracked 的部分成立**：`pipeline/catalogs/asset_identity_{ledger,audit,fixtures}.json`（main 上已有）里只有占位 `aaaaaaaaaaaaaaaa`，没有真实键，所以**代码与既有测试不受影响**。
> - **但横向的回合产物里有真实 v1 键**：`results/horizontal/h1a-20260915T151052Z-d74378d-ycb-pilot/identity_ledger.json` 有 5 个
>   （`4031657abfda5690`、`4919cfdaa078bfa5`、`9b26bd2c7fa32f3b`、`a8141a812f29b2c8`、`c35f23dba9555752`），
>   h0y / h1a3 / h1a4 三份 `release.json` 与 h1b1/h1b1b 的逐件 manifest 各带若干。这些清单在 v2 下不可比。
> - **缓解仍然成立**：版本号进哈希输入，v1 键与 v2 键由构造不可能相等，所以旧清单是**可检测的旧**，不会被误当作同一身份。
> - 所以正确的说法是：**迁移不破坏代码，但会让横向已签发的 release-001 / YCB 身份账本里的 `collision_hash` 列失去可比性**，合并时要么重算，要么在清单里标出该列所属版本。
> - 更要紧的是：这些键里有一部分**本来就不可复现**，原因不在哈希版本，见 §6。

**测试** `pipeline/assets/test_collision_hash_arrangement.py`（9 项）：移开一个部件 → 变（并断言两件的 `geometry_hash` 相等，把「v1 为什么分不开」钉进测试）；同距离换方向 → 变；原地旋转 → 变；部件顺序 → 不变；整装配旋转+平移+放大 3× → 不变；同一块空间切成 1 件 vs 2 件 → 不同；v1/v2 不可能同键；单部件（`ingest_duobench` 的用法）可用；空列表仍拒。

## 2. `check_mass` 恒真：成立，但修法不是「补一个申报质量」

`rel = |compiled − declared| / max(|declared|, 1e-30)`，两参数同值时恒为 0（`asset_gates.py:634-652`）；`ingest_ycb.py:400` 与 `ingest_gso.py:214` 都是这个形状。

**原因比「笔误」更根本**：这两条链里没有独立的申报质量。`mass = float(model.body_mass[bid])`（`ingest_ycb.py:344`），而质量本身就是按 `LIBERO_DENSITY = 100` 由几何算出来的（`mass_source="density_assumed"`，`:420`）。对照组是 `ingest_duobench.py:643` 的 `declared_mass = hull_volume * 1020`，那才是真的第二个数。

**所以不打算凭空造一个**：`ρ × facts["volume_m3"]` 与已有的有效密度带宽测的是同一个量——`rel = |density/ρ − 1|`，而 `density = compiled_mass / volume_m3` 已经在带宽里判了。补上去等于把同一条判据写两遍，还会因为容差更紧而把几乎所有资产判掉。

**修法**按仓库既有先例（几何门的 `VACUOUS`：「参照物没有这种结构，什么都没检，报告就这么说，而不是声称通过」）：让 `check_mass` 能表达「没有独立申报值，这一条未检」，在 `measured` 里留痕，而不是静悄悄给一个通过。

## 3. 为什么这一条必须排在 PR#1 之后

横向 H0y 在 PR#1 里把门禁哈希改成解释器无关（规范化 AST，`GATE_SUITE_VERSION = 3`），并新增：

```python
GATE_SUITE_EQUIVALENT_STAMPS = frozenset({(1, "6a41800f…"), (2, "969d14a3…")})
```

这个集合断言「这两个旧戳与 v3 是同一份门禁 AST」。而 `check_mass` 就在 `asset_gates.py` 里，改它就是改那份 AST——**纵向若先落地，横向这条等价断言对之后产生的清单就不再成立**，而按横向自己写的约定，「下次门禁语义真正改动时清空这个集合」正是指这一次。

所以顺序是 **#3 → #1 → 纵向的 `check_mass`**（届时 `GATE_SUITE_VERSION` 走到 4，并清空等价戳集合）。已在 PR#2 更正先前「这一轮就改」的说法。

顺带给 PR#1 提了一条：`GATE_SUITE_EQUIVALENT_STAMPS` 现在只是人写的常量，没有东西在证明它；既然规范化 AST 摘要已经有了，可以把每个旧戳对应的**摘要**也记进去、加载时比对，让「语义未变」从声明变成检查。

## 4. 同时告诉横向的：纵向自己的质量缺陷

W6 量出来的、与横向「密度 100 轻 10 倍」不同的另一个问题：LIBERO 给视觉 mesh 也写了 `density="100"`，robosuite 建场景时剥掉，于是单独编译资产 XML 得到的质量比场景真正模拟的重，**比值不是常数**（盒 2.00×、杯 7.33×、薄壁碗 8.21×）。纵向已交付的三件包记的正是单独编译值，而 `grasp_harness.inertial_from_mjcf` 直接读包里的质量。重跑显示**判决一个都没翻**，但**位姿数不可引用**（A07 7/18 → 11/18，越过 10/18 下限）。另附：抓取扫描的 n/18 依赖 MuJoCo 版本（3.9 与 3.13 在 18 格里差 5 格）。横向若引用纵向的包或 n/18，需要知道这两条。

## 5. 没做的

- `check_mass`：见 §3，等 #1。
- PR#1 的重新评审：横向说「现在可以重新评审」，本轮没做（用户要的是 #2 回复 + #3 评审）。
- `INDEX.md`：合并 #3 之后由纵向重新生成一次（纵向本地有 7 个未推提交、新增 9 个模块，两边都会让它过期）。
