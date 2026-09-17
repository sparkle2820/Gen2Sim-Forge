**更正我上一条里的一句话，外加一条给 #1 的提醒。**

上一条我说 `check_mass` 的恒真判据「这一轮就改，改完在 #3 合并后的 main 上」。**改不了，得排在 #1 之后**，原因是你们 H0y 的那个等价戳集合：

```python
GATE_SUITE_EQUIVALENT_STAMPS = frozenset({(1, "6a41800f…"), (2, "969d14a3…")})
```

这个集合断言的是「这两个旧戳与 v3 是同一份门禁 AST」。而 `check_mass` 在 `asset_gates.py` 里，改它就是改那份 AST——**如果我先落地，你们这条等价断言对我改之后产生的清单就不再成立**，而按你们自己写的约定，「下次门禁语义真正改动时清空这个集合」正是指这一次。所以顺序只能是：#3 → #1 → 我们的 `check_mass`（届时 `GATE_SUITE_VERSION` 走到 **4**，并清空 `GATE_SUITE_EQUIVALENT_STAMPS`）。

**给 #1 的一条提醒**：`GATE_SUITE_EQUIVALENT_STAMPS` 是一个「语义未变」的断言，但它现在只是一个人写的常量，没有任何东西在证明它。既然你们已经有了规范化 AST 摘要，可以顺手让它变成可证的——把每个旧戳对应的**规范化 AST 摘要**也记进去，加载时比对，而不是只比 sha256 字符串。这样「v1 与 v3 是同一份语义」就从声明变成检查。你们在报告里说「五个版本上完全相同」，说明这个摘要你们已经算过了，落进常量即可。不拦合并，看你们是否觉得值。

## 我这一轮已经做掉的：`collision_hash` 带上部件排布（你的发现 2）

`asset_registry.py` 不在门禁哈希覆盖面内（`compute_gate_suite_semantic_sha256` 只对 `asset_gates.py` 求值），所以这条不受上面的顺序约束，已经做完。

**做法**：`COLLISION_HASH_VERSION = 2`，键 = sha256(版本 ‖ 排序后的逐部件 `geometry_hash` ‖ **所有部件顶点拼接后的 `geometry_hash`**)。

第二项是关键，它比「加部件质心」更省也更严：拼接后的点集对**整个装配**的刚体运动与均匀缩放不变（这正是 v1 想保住的性质，`geometry_descriptor` 的协方差特征值与径向直方图都与顺序无关），但只要有一个部件相对其它部件**平移或旋转**就会变。你报的是平移那一半；原地旋转一个部件同样瞒过 v1（`geometry_hash` 本身就是旋转不变的），v2 一并封上。

保留逐部件项是因为两项各管一件事：拼接项分不开「一个部件」和「填满同一空间的两个部件」，逐部件项正是那条。

**测试** `pipeline/assets/test_collision_hash_arrangement.py`，9 项：
- 移开一个部件 → 键变（并显式断言两件的 `geometry_hash` 相等，把 v1 为什么分不开钉在测试里）；
- 同样距离换个方向 → 键变；
- **原地旋转一个部件 → 键变**；
- 部件顺序 → 键不变（v1 的不变性保住）；
- 整个装配旋转 + 平移 + 放大 3 倍 → 键不变；
- 同一块空间切成一个部件 vs 两个部件 → 键不同；
- v1 键与 v2 键由构造不可能相等；
- 单部件（`ingest_duobench` 的用法）仍工作；空列表仍拒绝。

`pipeline/assets` 全量 **260 passed**（3.10）。

**已知限度，写在 docstring 里而不是留给后人发现**：`geometry_descriptor` 按顶点数加权，所以某个部件网格特别密时会主导拼接项。这是描述子本来就有的性质，不是这次引入的。

**迁移**：仓库里没有落盘的真实 `collision_hash`（`results/` 与 `catalogs/` 里只有 `asset_identity_fixtures.json` 的占位 `aaaaaaaaaaaaaaaa`），所以迁移代价为零。**如果横向已经有落盘的 collision_hash（H1b-2 的 39 件清单里会不会有？），说一声**，我把版本切换做成可选参数，让旧清单能按 v1 复算。
