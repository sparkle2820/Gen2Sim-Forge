# 回传 H0x 2026-09-15T14:31:09Z

总体状态: PASS
执行模型: codex-gpt-5

## X1 _modpath 引导

- 红灯（X1a）: `2 failed`；两条 README 第 3 步命令均报 `ModuleNotFoundError: No module named 'appearance_manifest'`
- 修改位置: `source_catalog.py:20`、`asset_registry.py:99`；使用 `HERE`，未改名 `_HERE`
- 绿灯（X1c）: `122 passed, 1 warning`；README 第 3 步直接运行 `rc=0`
- 提交: `3d5eff1` `资产：source_catalog 与 asset_registry 补 _modpath 引导，README 第 3 步可直接运行`

## X2 门禁重新冻结

| 提交 | frozen | actual |
|---|---|---|
| `b1a490d` | `6a41800f1d4c6c379ee5ebcbc576622f9c89d216b665a483d982199c7a2e1f46` | `969d14a357f2cbac744a39c57fea6a715751203b2d8f6def54cfb1315b58ff79` |
| `af8d6b5` | `6a41800f1d4c6c379ee5ebcbc576622f9c89d216b665a483d982199c7a2e1f46` | `969d14a357f2cbac744a39c57fea6a715751203b2d8f6def54cfb1315b58ff79` |
| `ef3c8f2` | `6a41800f1d4c6c379ee5ebcbc576622f9c89d216b665a483d982199c7a2e1f46` | `969d14a357f2cbac744a39c57fea6a715751203b2d8f6def54cfb1315b58ff79` |

- `b1a490d` diff 审阅结论: 8 个 hunk；影响门禁判定（阈值、逻辑、门禁名单）的 hunk 数为 0
- 持久化判定检索命中: 无
- 红灯（X2b）: `test_asset_gates.py` 收集错误；`test_ingest_duobench.py` `2 failed, 14 passed`
- 绿灯（X2d）: `test_asset_gates.py 44 passed`；`test_ingest_duobench.py 16 passed`；skip 原因: 无
- 提交: `5ad4a27` `资产：门禁套件重新冻结为 v2 —— v1 冻结值自 b1a490d 写入起即与代码不符`

## X3 INDEX

- 红灯: `test_scripts_index.py` `1 failed, 5 passed`
- diff 摘要: `INDEX.md` 3 insertions, 2 deletions；补上 `mjwarp_ccd_kernel_cache_guard.py`；library 89→90，env/ 26→27
- 与本卡无关的条目: 无
- 绿灯: `6 passed, 3 warnings`
- 提交: `d540fa4` `元信息：重新生成 INDEX.md —— 补上 3843502 新增的 mjwarp_ccd_kernel_cache_guard 与本轮新测试`

## X4 CHANGELOG 与全量回归

X4b 按文件统计：

| 文件 | passed | failed | skipped | error |
|---|---:|---:|---:|---:|
| `test_asset_cli_bootstrap.py` | 2 | 0 | 0 | 0 |
| `test_asset_gates.py` | 44 | 0 | 0 | 0 |
| `test_asset_identity.py` | 25 | 0 | 0 | 0 |
| `test_ingest_identity_bridge.py` | 5 | 0 | 0 | 0 |
| `test_mjcf_collision_identity.py` | 3 | 0 | 0 | 0 |
| `test_source_catalog.py` | 21 | 0 | 0 | 0 |
| `test_asset_registry.py` | 31 | 0 | 0 | 0 |
| `test_asset_dedup.py` | 25 | 0 | 0 | 0 |
| `test_ingest_summary.py` | 10 | 0 | 0 | 0 |
| `test_asset_package.py` | 15 | 0 | 0 | 0 |
| `test_ingest_duobench.py` | 16 | 0 | 0 | 0 |
| `test_verify_ycb_mjwarp.py` | 5 | 0 | 0 | 0 |
| `test_scripts_index.py` | 6 | 0 | 0 | 0 |
| `test_modpath_bootstrap.py` | 120 | 0 | 0 | 0 |

- 合计: `328 passed, 38 warnings`，0 failed、0 error
- 脱敏: `leftover_rc=1`；`secret_rc=1`；误报列表: 无
- `git diff main horizontal/h0 -- pipeline/assets/asset_gates.py`: 空
- 同事副本 status（结束时）: 40

## bundle

- 生成于 X4c 提交之后；最终值见 feedback 交付目录里的同文件更新和 `horizontal-h0x.bundle.sha256`

## 发现的问题 / 反常

1. 隔离环境 `cwmj-assets` 缺 Pillow，导致 `trimesh.load` 报 `ModuleNotFoundError: No module named 'PIL'`；X2 的 DuoBench 红灯因此不是门禁本身。已在该隔离环境补装 Pillow 12.3.0，未改主环境。
2. 任务卡中的 `Executed-By` 模板写的是 `deepseek-v4-pro`，当前执行模型是 `codex-gpt-5`，提交里按实际模型记录。
3. 初始 X2 检查一度看到 `gate:watertight INCOMPLETE`，根因是 Pillow 缺失触发的 `object:mesh_load ERROR`，不是 watertight 判定变化。

## 待裁决

1. Pillow 是否应写入 `pipeline/requirements-assets.txt`，避免隔离环境再次缺依赖？
