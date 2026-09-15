# 回传 H0 2026-09-15T12:05:00Z

总体状态: PARTIAL
证据目录: <lxc>/horizontal_runs/h0-20260915T120500Z

## 1 代码身份

- 仓库路径: `<lxc>/ConvexWarp-MJ`
- 是否 git 仓库: 是
- HEAD: `ef89037bf93e41519549e3e0e76a986e1449dde4` 2026-09-08 `外观：Stage1 B TRELLIS.2 重纹理 pilot 脚本 —— generate/evaluate 分环境`
- 包含 e267c9f: 否；`git merge-base --is-ancestor e267c9f HEAD` 返回 `fatal: Not a valid object name e267c9f`，rc=128
- 未提交改动: 开始 40 行 / 结束 40 行
- 未提交改动摘要: 18 个已修改文件、多个未跟踪文件；主要集中在 `pipeline/appearance/`、`pipeline/env/`、`pipeline/meta/INDEX.md`，以及 `results/gen2sim2real_s1/*` 结果目录
- 多副本情况: `<lxc>/ConvexWarp-MJ` 是当前选中的 git 副本；`<lxc>/pipeline` 存在但未发现 `.git`，按非 git 副本记录，未选作主仓库

## 2 硬件与存储

- GPU: NVIDIA GeForce RTX 3090 × 2；每卡 24576 MiB
  - GPU0 当前占用 724 MiB
  - GPU1 当前占用 1796 MiB
  - 占用进程：7 个 `python`，每个 352 MiB
- CPU / RAM: 16 核 / 总 125 GiB，used 4 GiB，free 94 GiB，available 121 GiB
- 分区表:

| 挂载点 | 类型 | 总量 | 已用 | 可用 | inode 可用 |
|---|---|---|---|---|---|
| `/` | zfs | 1.0T | 847G | 178G | 371,615,547 |
| `/usr/bin/nvidia-smi` | ext4 | 295G | 27G | 253G | 19,486,791 |
| `/dev/shm` | tmpfs | 63G | 0 | 63G | 16,476,630 |

- 建议数据盘: `/`（唯一大分区）可用 178 GiB，inode 可用 371,615,547
- `/mnt/embodied-data`: 不存在

## 3 Python 环境

- 主环境: `openvla-oft`，Python 3.10.20
- 版本对照表:

| 包 | 要求 | 实际 | 一致 |
|---|---|---|---|
| coacd | 1.0.11 | 1.0.11 | 是 |
| trimesh | 4.12.2 | 4.12.2 | 是 |
| rtree | 1.4.1 | 1.4.1 | 是 |
| manifold3d | 3.4.1 | 3.5.2 | 否 |
| mujoco | 3.9.0 | 3.9.0 | 是 |
| scipy | 未固定 | 1.15.3 | N/A |

- `$APY` 选择: `cwmj-assets`，因为主环境 `manifold3d` 与要求不一致
- cwmj-assets 安装: PASS
- libero 路径: `<lxc>/openvla-oft/LIBERO/libero/libero/assets`
- robosuite 版本与路径: 1.4.1，`<lxc>/miniconda3/envs/openvla-oft/lib/python3.10/site-packages/robosuite`

## 4 网络

| 端点 | 直连 | 代理 | 解读 |
|---|---|---|---|
| https://github.com | 000 15.001637s | N/A | 超时不可达 |
| https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/main/README.md | 200 0.955338s | N/A | 可达 |
| https://codeload.github.com | 301 0.505700s | N/A | 可达 |
| https://pypi.org/simple/coacd/ | 200 0.825614s | N/A | 可达 |
| https://huggingface.co/api/models/gpt2 | 000 15.002571s | N/A | 超时不可达 |
| https://hf-mirror.com/api/models/gpt2 | 307 0.306107s | N/A | 可达 |
| https://ycb-benchmarks.s3.amazonaws.com/data/google/003_cracker_box_google_16k.tgz | 200 5.242095s | N/A | 可达 |
| https://fuel.gazebosim.org/1.0/GoogleResearch/models | 200 1.342825s | N/A | 可达 |
| https://sapien.ucsd.edu | 000 15.002547s | N/A | 超时不可达 |
| https://hf-mirror.com/api/datasets/sapien-sim/PartNetMobility | 200 1.017034s | N/A | 可达 |
| https://drive.google.com | 000 15.002158s | N/A | 超时不可达 |
| https://utexas.box.com | 302 0.436458s | N/A | 可达 |

- YCB HEAD: `content-length=11434893`，`last-modified=Wed, 27 Apr 2016 07:21:51 GMT`

## 5 已有数据

关键命中项：

- YCB 原始 tgz：`<lxc>/assets_upstream/ycb/*_google_16k.tgz`，12 个文件
- YCB 解包目录：`<lxc>/assets_upstream/ycb_work`、`ycb_work2`、`ycb_work3`，各有多个 `google_16k` 子目录
- 身份账本：
  - `<lxc>/ConvexWarp-MJ/pipeline/catalogs/asset_identity_ledger.json`
  - `<lxc>/pipeline/catalogs/asset_identity_ledger.json`
  - `/tmp/wt_ef89037/pipeline/catalogs/asset_identity_ledger.json`
- 大量 `robotwin` / `robocasa` 命中的是 RLinf 代码配置，不是资产数据本身

LIBERO 资产:

- `obj` 141
- `_col.obj` 56
- `xml` 106
- 顶层目录: `articulated_objects`、`scenes`、`stable_hope_objects`、`stable_scanned_objects`、`textures`、`turbosquid_objects`

robosuite robots:

- baxter、iiwa、jaco、kinova3、panda、sawyer、ur5e

robosuite grippers:

- jaco_three_finger、null、panda、rethink、robotiq_140、robotiq_85、robotiq_s、wiping

## 6 无下载回归

### 6a source_catalog.py

- 直接运行 rc=1
- 报错首行: `ModuleNotFoundError: No module named 'appearance_manifest'`
- PYTHONPATH 绕行 rc=0

### 6a asset_registry.py

- 直接运行 rc=1
- 报错首行: `ModuleNotFoundError: No module named 'appearance_manifest'`
- PYTHONPATH 绕行 rc=0

### 6a 对照表

| 字段 | 期望 | 实测 | 一致 |
|---|---|---|---|
| cross_source.ledger_summary.records | 34 | 34 | 是 |
| cross_source.status_counts | DERIVED 1, DISTINCT 10, ERROR 1, INCOMPLETE 2, OVERLAY 4, REFUSED 3, SAME_FAMILY 12, VARIANT 1 | 同左 | 是 |
| cross_source.expectation_mismatches | 空 | 空 | 是 |
| source_catalogs.ledger_summary.records | 65 | 65 | 是 |
| source_catalogs.status_counts | DERIVED 1, DISTINCT 10, ERROR 1, INCOMPLETE 8, OVERLAY 28, REFUSED 3, SAME_FAMILY 12, VARIANT 2 | 同左 | 是 |
| OVERLAY 目录判定 | PASS 11 | PASS 11 | 是 |
| DATA 目录判定 | BLOCKED，PASS 10 + BLOCKED 1 | BLOCKED，PASS 10 + BLOCKED 1 | 是 |

### 6b LIBERO 网格审计对照表

| 字段 | 期望 | 实测 | 一致 |
|---|---|---|---|
| input_mesh_files | 141 | 141 | 是 |
| visual_mesh_files | 85 | 85 | 是 |
| collision_part_files | 56 | 56 | 是 |
| distinct_hashes | 72 | 72 | 是 |
| merged_correctly | 5 | 5 | 是 |
| needs_inspection | 4 | 4 | 是 |
| unreadable | 0 | 0 | 是 |

### 6c 测试结果

- 状态: ERROR（collection error，pytest 在收集阶段中断）
- 文件级结果：未产生，因为 `pipeline/assets/test_asset_gates.py` 收集失败
- 首个失败 traceback:

```text
ERROR collecting pipeline/assets/test_asset_gates.py
pipeline/assets/test_asset_gates.py:41: in <module>
    import asset_gates as AG
pipeline/assets/asset_gates.py:970: in <module>
    assert_gate_suite_frozen()
pipeline/assets/asset_gates.py:316: in assert_gate_suite_frozen
    raise RuntimeError(
RuntimeError: asset gate semantics changed without a suite-version freeze update:
expected 6a41800f1d4c6c379ee5ebcbc576622f9c89d216b665a483d982199c7a2e1f46,
actual 969d14a357f2cbac744a39c57fea6a715751203b2d8f6def54cfb1315b58ff79.
Audit the change, bump GATE_SUITE_VERSION, and record the new hash.
```

## 7 GPU 冒烟

- 状态: PASS
- 输出:

```text
mujoco 3.9.0 warp 1.14.0
qpos finite: True
```

## 8 发现的问题 / 反常

1. 本地仓库 HEAD `ef89037`，不包含任务卡指定的 `e267c9f`；GitHub `main` 与本地 checkout 不同步。
2. 仓库有 40 行未提交改动，疑似同事仍在进行中，未做任何修改。
3. `asset_gates` 语义已改变，但 `GATE_SUITE_VERSION`/hash 未更新，导致资产测试无法收集。
4. 主环境 `openvla-oft` 的 `manifold3d` 是 3.5.2，与要求 3.4.1 不一致；已用隔离环境绕行。
5. GitHub、HuggingFace 官方、SAPIEN 官网、Google Drive 直连超时。
6. `/mnt/embodied-data` 不存在。
7. YCB 存在多份工作目录 `ycb_work`、`ycb_work2`、`ycb_work3`，尚未确认哪个是权威结果。

## 9 待裁决

1. H1 是否继续在本地 `ef89037` + 40 行未提交改动上进行，还是先同步到 `e267c9f`？
2. 是否要由同事完成 `GATE_SUITE_VERSION` 冻结更新，再重跑 H0.6c？
3. 后续资产审计继续使用隔离环境 `cwmj-assets`，还是修正主环境 `manifold3d`？
4. 三份 YCB 工作目录以哪一份为准？

## 10 偏离任务卡之处

- H0.5 的逐项 `du/find` 统计在输出 80 行后人为中止，但原始 find 结果已完整保存于 `H0.5-find.txt`，关键 YCB 与 LIBERO/robosuite 项已单独统计。
- 未修改仓库文件；仅按任务卡创建了仓库外隔离环境 `$HOME/venvs/cwmj-assets`。
