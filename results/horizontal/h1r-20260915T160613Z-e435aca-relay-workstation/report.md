# 回传 H1r 2026-09-15T16:06:13Z

总体状态: PASS
执行模型: deepseek-v4-pro via Codex
所执行任务卡 sha256: `4b00f37505df3b5a39831ce2029576086cd991bdd96598033acce7a33ef9fb34`

## A 硬件

- CPU: Intel(R) Core(TM) i5-14400F；16 vCPU，10 核/20 线程
- 内存: 15 GiB total，可用 12 GiB
- GPU: NVIDIA GeForce RTX 5060，8151 MiB，驱动 595.71.05
- 硬盘 1: SSD 512GB `/dev/sda`；`/dev/sda1` vfat 1G `/boot/efi`；`/dev/sda2` ext4 475.9G `/`，可用 30G
- 硬盘 2: WD Blue SN5000 1TB `/dev/nvme0n1`；含 200G NTFS `OS`、351.6G NTFS、379.6G NTFS，均未挂载

## B 环境

- Python: 3.13.13
- 建环境方式: `python3 -m venv $HOME/venvs/cwmj-assets`，成功
- 与 LXC 的 freeze diff: 关键包全部一致；`coacd==1.0.11`、`trimesh==4.12.2`、`manifold3d==3.4.1`、`mujoco==3.9.0`、`numpy==2.5.3`、`scipy==1.18.1`、`pillow==12.3.0`；diff 中多出的内容主要是中继机已有 ROS2 包，与资产线无关
- 冒烟: `52 passed, 7 warnings`

## C 输入

- 归档 sha 一致: 是，`SHA_MATCH`
- LXC 已有 CoACD 产物复制完成：`003_cracker_box`、`024_bowl`，共 996K

## D 跨机一致性

| 对象 | 运行 | 部件数 | surface_hausdorff | solid_sym / 状态 | collision_hash 前 8 位 |
|---|---|---:|---:|---|---|
| 003_cracker_box | lxc_r1 | 3 | 0.112533 | 0.019432 / MEASURED | 4031657a |
| 003_cracker_box | lxc_r2 | 3 | 0.113110 | 0.019621 / MEASURED | 4031657a |
| 003_cracker_box | lxc_r3 | 3 | 0.113110 | 0.019621 / MEASURED | 4031657a |
| 003_cracker_box | relay_r1 | 3 | 0.113110 | 0.019621 / MEASURED | 4031657a |
| 003_cracker_box | relay_r2 | 3 | 0.113110 | 0.019621 / MEASURED | 4031657a |
| 003_cracker_box | relay_r3 | 3 | 0.113110 | 0.019621 / MEASURED | 4031657a |
| 024_bowl | lxc_r1 | 42 | 0.027450 | REFUSED | 9b26bd2c |
| 024_bowl | lxc_r2 | 42 | 0.027164 | REFUSED | 9b26bd2c |
| 024_bowl | lxc_r3 | 42 | 0.027392 | REFUSED | b50307fc |
| 024_bowl | relay_r1 | 42 | 0.027456 | REFUSED | 9b26bd2c |
| 024_bowl | relay_r2 | 42 | 0.027332 | REFUSED | 9b26bd2c |
| 024_bowl | relay_r3 | 42 | 0.029159 | REFUSED | 35eecbfc |

D4 判据：

| 对象 | 指标 | LXC 离散 | 中继机离散 | 噪声底 | 跨机差 | 满足 |
|---|---|---:|---:|---:|---:|---|
| 003_cracker_box | parts | 0 | 0 | 1 | 0 | 是 |
| 003_cracker_box | surface_hausdorff | 0.000577 | 0 | 0.001243 | 0.000192 | 是 |
| 003_cracker_box | solid_sym | 0.000189 | 0 | 0.000215 | 0.000063 | 是 |
| 024_bowl | parts | 0 | 0 | 1 | 0 | 是 |
| 024_bowl | surface_hausdorff | 0.000286 | 0.001827 | 0.000304 | 0.000647 | 是 |
| 024_bowl | solid_sym | REFUSED | REFUSED | N/A | N/A | N/A |

- `params_sha` 6 份全部一致：`19a39953cd3b9b2d`
- `all_convex` 6 份全部为 True
- 结论: **可替代**。中继机跑出的 CoACD 在部件数、表面 Hausdorff、可测 solid 指标上的跨机差异都在同机噪声底范围内。

耗时与峰值内存：

| 对象 | relay 耗时 | relay 峰值 RSS | LXC r2/r3 耗时 |
|---|---:|---:|---:|
| 003_cracker_box | 21.70–21.75 s | 1,357,484–1,370,156 KB | 20 / 21 s |
| 024_bowl | 66.84–67.01 s | 3,602,448–3,996,600 KB | 62 / 66 s |

## E 门禁 1–7（中继机 vs H1a LXC）

| 对象 | 门 | 中继机 | LXC | 一致 |
|---|---|---|---|---|
| 003_cracker_box | watertight/scale/frame/coacd/collision/mass/friction | PASS | PASS | 是 |
| 024_bowl | watertight/scale/frame/collision/mass/friction | PASS | PASS | 是 |
| 024_bowl | coacd | FAIL，detail 含 `not adjudicable` | FAIL，detail 含 `not adjudicable` | 是 |

## F 叠加图

- 后端: EGL
- 文件: `overlays/egl/003_cracker_box/*.png` 与 `overlays/egl/024_bowl/*.png`；每件含 oblique/side/top 的 collision、visual、overlay，以及 grid 图。

## G 提交与同步

- 提交: 见最终 feedback 更新；中继机 HEAD 与 LXC HEAD 将同步到同一提交。
- results 大小: 见最终 feedback 更新；leftover_rc=1；secret_rc=1。

## 发现的问题 / 反常

1. 中继机 Python 3.13 venv 自带大量 ROS2 包，freeze diff 很大，但资产关键包版本一致。
2. 024_bowl 的 `solid_sym` 在 6 份中均 REFUSED，和 H1a 一样；这不影响跨机一致性结论。
3. 024_bowl 的 collision_hash 在 6 份中不完全相同（`9b26bd2c`、`b50307fc`、`35eecbfc`），但 D4 判据不包含该指标，且门禁判定一致。

## 待裁决

1. collision_hash 的跨机/同机变化是否需要在后续 H1b 资产身份审计中单独讨论？
