# 上游改动 patch

## openvla-oft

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
cp <this-repo>/pipeline/env/* <this-repo>/pipeline/eval/* scripts/
```

## 各 patch 作用

| patch | 作用 |
|---|---|
| `prismatic_vla_datasets_rlds_dataset.py.patch` | 删除 `make_dataset_from_rlds` 内重复嵌套的 `_strip_steps_prefix`（它遮蔽模块级定义，导致 from_tfrecords 回退分支 `UnboundLocalError`）；`except (ValueError, Exception)` → `except Exception as e` + 显式 warning，让无人值守时的静默回退在日志里可见 |
| `prismatic_vla_datasets_datasets.py.patch` | RLDS 的 TensorFlow import 全部改懒加载 → `RLDSBatchTransform` 在无 tf 环境可导入 |
| `prismatic_vla_datasets___init__.py.patch` | 导出纯 Torch 数据集 |
| `vla-scripts_finetune.py.patch` | 新增 `--use_torch_dataset` / `--data_num_workers`；stats 保存按分支选实现；修复注释中裸 `%` 被 argparse 当格式符导致 `--help` 崩溃 |
| `experiments_robot_libero_libero_utils.py.patch` | LIBERO 评估侧适配 |

---

## RLinf（`rlinf/` 子目录）

⚠️ **顶层的 `*.patch` glob 不会匹配到子目录** —— RLinf 的补丁必须单独应用，
喂给 openvla-oft 只会失败。

**基线 commit**：`8587bac`（运行机，`git apply --check` 通过）

| patch | 作用 |
|---|---|
| `rlinf/rlinf_algorithms_losses.py.patch` | `approx_kl` / `clip_fraction` 的分母改用**广播后**的 mask 计数 |

📌 **这份补丁现在是上游 [PR #1475](https://github.com/RLinf/RLinf/pull/1475) 的原文**
（作者 `kakiuwang-ui`，`Fixes #1471`），已替换掉我们自己写的那一版。理由：
它覆盖更全（`compute_decoupled_ppo_actor_loss` 里 7 个指标，我们只改了 3 个），
自带 4 个单测，而且**数值上与我们那版逐位一致**（见下表）。
PR 合并后本目录这份即可删除。

⚠️ 基线 commit 修正：本机 checkout 在 `9dc2e07`，运行机在 `8587bac`，**两边不同步**。
验证是在运行机的 `8587bac` 上做的。

### 为什么需要它

`compute_ppo_actor_loss` 把**广播后**张量的求和，除以**未广播**的
`loss_mask.count_nonzero()`。`reward_type: chunk_level` 把 mask 末维压成 1，而
`logprob_type: token_level` 让 `ratio` 保持 `action_dim` 宽 —— 两个形状按构造就不一致。
同一函数在 20 行之后**已经**为 `ratio_abs` 等写了 `loss_mask.expand_as(ratio)`，
唯独这两个指标在它之前算。上游三个示例配置正中该组合。

### 实测（同一输入，打补丁前后）

| | 前 | 后 |
|---|---|---|
| `loss` | 7.286322 | **7.286322**（逐位不变） |
| `actor/approx_kl` | −6.450757 | **−0.076795** |
| `actor/clip_fraction` | **31.000000** | **0.369048** |
| 逐元素真值 `mean(-log_ratio)` | −0.076795 | −0.076795 |

`31 / 84 = 0.369048`。**一个叫 fraction 的量报 31，这是除数错了的直接证据** ——
不管"逐序列联合 KL"这个解释成不成立，比例都不该超过 1。

已提 [RLinf/RLinf#1471](https://github.com/RLinf/RLinf/issues/1471)。

### 不打补丁也能用

`pipeline/legacy/rlinf/rlinf_metric_fix.py` 在运行时做同样的修正，**不碰 RLinf 的
checkout**，从 `sitecustomize` 加载（Ray worker 是独立进程，driver 里装没用）。
它**保留**上游原值、另发 `_norm` 版本，因为覆盖原值会让我们的日志与上游、
与自己的历史都不可比。**判据一律卡 `actor/approx_kl_norm`。**
