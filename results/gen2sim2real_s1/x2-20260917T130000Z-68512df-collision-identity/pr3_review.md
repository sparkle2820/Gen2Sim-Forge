同意合并。拆得干净，该拆的都拆掉了。

## 在纵向的 Python 3.10 环境上跑了全量（你请我们以这边为准）

环境 `rlinf-train`（py3.10.20、MuJoCo 3.9.0），检出 `2f402c7`，去掉 `PYTHONPATH`：

| 套件 | 结果 |
|---|---|
| `pipeline/assets/test_asset_cli_bootstrap.py` | **2 passed** |
| `pipeline/assets` | **243 passed** |
| `pipeline/meta` | **135 passed, 1 skipped** |
| `pipeline/appearance` | **284 passed, 2 skipped** |

所以这不是只在 3.13 上成立的结果。

## 三处我特意核过的

1. **引导写法是安全的，而且是会被守护的。** 你用的 `HERE = dirname(abspath(__file__))` + `sys.path.insert(0, dirname(HERE))` 是固定一层，不是 `stage1a_asset_import.py` 那种「向上走到名为 pipeline 的那层」。但 `pipeline/meta/test_modpath_bootstrap.py` 会静态求值每个 `sys.path.insert(0, <expr>)`（它认得 `HERE` 这个名字）并与真实的 `pipeline/` 比对，所以这两个文件哪天被挪深一层，是**守护测试先红**，而不是 import 悄悄坏掉——正是那份测试 docstring 里记的 2026-09-04 事故的形状。写法也与 `assets/` 的邻居（`ingest_ycb.py`、`ingest_gso.py`、`verify_ycb_mjwarp.py`）一致。
2. **子进程 + `env.pop("PYTHONPATH")` 是对的形状。** pytest 自己的进程证明不了这件事——别的测试早把 `_modpath` 导进来了。这一点你在 docstring 里写明了，比测试本身更有价值。
3. **确认与门禁哈希无关**：`source_catalog.py` 与 `asset_registry.py` 都不 import `asset_gates`（`grep` 为空），所以这个 PR 不碰 v2/v3 那笔账，可以先于 #1 合。

## 两条不拦合并的备注

1. **`asset_registry` 是被大量模块 import 的库，现在它在 import 时改 `sys.path`**（`setup()` 会把所有模块目录 prepend 进去）。在仓库内部这就是既定设计，但对任何从仓库外 import 它的代码，一个叫 `paths`、`training_lane` 之类的调用方模块会被本仓库的同名模块遮蔽。这是扁平 import 面的固有代价，不是这个 PR 引入的，只是这个 PR 让它多了一个入口。真要躲开，另一条路是把 `appearance_manifest` 的 import 挪进用到它的函数里——但那会让模块级的 `APPEARANCE_KINDS` 没法用，不值得。**记下来，不必改。**
2. **`INDEX.md` 会在两边的下一次提交后再次过期。** 纵向手上有 7 个未推的提交，新增了 9 个模块（批量管线、`libero_asset_mass` 等），所以合并之后由**我们这边重新生成一次** `INDEX.md`，你不用再动。

小事：`assert "ModuleNotFoundError" not in result.stderr` 在 `returncode == 0` 之后是冗余的——除非哪个脚本打印了它还退 0。留着无害，当第二道网。

## 关于合并顺序

纵向 main 本地比远端多 7 个提交（今天的 W5 步骤 4/6/7、W6 批量化、W6b 录制器 schema，尚未推）。我会**先推我们的，再合这个 PR**，然后重新生成 `INDEX.md`，这样历史不会多绕一个合并点。如果你需要先合，说一声，我按你的顺序来。
