# 上游改动 patch

对 [`moojink/openvla-oft`](https://github.com/moojink/openvla-oft) 的改动，以 diff 形式交付，
避免复制上游源码。

**基线 commit**：`e4287e9`（"Update pyproject.toml: Pin diffusers version"）
**已验证**：2026-07-27 在该 commit 的干净 clone 上 `git apply --check` **5/5 全部通过**。

## 应用方式

```bash
git clone https://github.com/moojink/openvla-oft.git && cd openvla-oft
git checkout e4287e9
for p in <this-repo>/pipeline/upstream_patches/*.patch; do git apply "$p"; done
cp <this-repo>/pipeline/prismatic_patches/torch_libero.py prismatic/vla/datasets/
cp <this-repo>/pipeline/scripts/* scripts/
```

## 各 patch 作用

| patch | 作用 |
|---|---|
| `prismatic_vla_datasets_rlds_dataset.py.patch` | 删除 `make_dataset_from_rlds` 内重复嵌套的 `_strip_steps_prefix`（它遮蔽模块级定义，导致 from_tfrecords 回退分支 `UnboundLocalError`）；`except (ValueError, Exception)` → `except Exception as e` + 显式 warning，让无人值守时的静默回退在日志里可见 |
| `prismatic_vla_datasets_datasets.py.patch` | RLDS 的 TensorFlow import 全部改懒加载 → `RLDSBatchTransform` 在无 tf 环境可导入 |
| `prismatic_vla_datasets___init__.py.patch` | 导出纯 Torch 数据集 |
| `vla-scripts_finetune.py.patch` | 新增 `--use_torch_dataset` / `--data_num_workers`；stats 保存按分支选实现；修复注释中裸 `%` 被 argparse 当格式符导致 `--help` 崩溃 |
| `experiments_robot_libero_libero_utils.py.patch` | LIBERO 评估侧适配 |
