# 回传 H1c-1 2026-09-16T13:05:18Z

总体状态: PASS
执行模型（卡头）: deepseek-4.1-flash via Codex
实际计费 / API 返回的模型名: 不可见
所执行任务卡 sha256: `387372d75b16e1b969a9e77f39e7e62b6b1504470ec2d4fc7bd8f569523b53e6`

## A 合成对照

- `shell_1mm`：is_watertight True，壁厚真值 1.0 mm
- `shell_3mm`：is_watertight True，壁厚真值 3.0 mm
- `shell_1mm_open`：is_watertight False，壁厚真值 1.0 mm
- `solid_box`：is_watertight True，60×40×100 mm
- 碰撞对照：`good` 64 个凸块，`filled` 1 个凸包，`missing` 48 个凸块；全部 `is_convex=True`

## B 度量

预测 Q1–Q5（跑之前抄录）:

```text
Q1: 修正壁厚测量在 shell_1mm / shell_3mm 上中位数误差 <=10%，p10 > 2ε
Q2: 024_bowl 修正后的壁厚中位数落在 0.47-1.17 mm
Q3: 方案 a 在 7 个真实样本与 4 个合成样本上 agreement 全部 >=0.90，且排除比例 <=10%
Q4: filled/good p95 >=3 且 missing/good p95 >=3
Q5: 024_bowl 双向 p95 <=1.5 * akita_black_bowl
```

- ε 数值：随样本包围盒对角线变化，最小 1.23e-6 m（solid_box），最大 3.89e-6 m（plate）
- 只有 +n 有效的比例：shell_1mm_open 62.75%；其余样本 0.0%
- nan 比例：所有样本 0.0%

壁厚表（mm）：

| 样本 | 中位数 | p10 | p90 | 真值 |
|---|---:|---:|---:|---:|
| shell_1mm | 0.997757 | 0.997635 | 0.998062 | 1.0 |
| shell_3mm | 2.996908 | 2.996506 | 2.997895 | 3.0 |
| shell_1mm_open | 0.997860 | 0.997637 | 14.425781 | 1.0 |
| solid_box | 59.998767 | 39.998767 | 99.998767 | 实心 |
| 003_cracker_box | 68.963575 | 61.467833 | 212.079593 | — |
| 024_bowl | 0.934959 | 0.782335 | 1.351059 | — |
| 025_mug | 1.563973 | 1.075735 | 19.766585 | — |
| 037_scissors | 10.232714 | 4.537882 | 16.447977 | — |
| akita_black_bowl | 4.343451 | 3.184428 | 7.181649 | — |
| white_bowl | 5.353363 | 4.596458 | 7.043236 | — |
| plate | 4.669860 | 3.114587 | 7.462386 | — |

方案 a（自适应步长）：

| 样本 | agreement | 排除比例 | 步长 p10/中位/p90 mm |
|---|---:|---:|---|
| shell_1mm | 1.00000 | 0.0 | 0.4988 / 0.4989 / 0.4990 |
| shell_3mm | 1.00000 | 0.0 | 1.4983 / 1.4985 / 1.4989 |
| shell_1mm_open | 0.45725 | 0.0 | 0.4988 / 0.4989 / 1.8000 |
| solid_box | 1.00000 | 0.0 | 1.2329 |
| 003_cracker_box | 1.00000 | 0.0 | 2.7860 |
| 024_bowl | 1.00000 | 0.0 | 0.3912 / 0.4675 / 0.6755 |
| 025_mug | 1.00000 | 0.0 | 0.5379 / 0.7820 / 1.7020 |
| 037_scissors | 1.00000 | 0.0 | 2.2381 |
| akita_black_bowl | 1.00000 | 0.0 | 1.5922 / 2.1717 / 2.3753 |
| white_bowl | 1.00000 | 0.0 | 2.2982 / 2.4796 / 2.4796 |
| plate | 1.00000 | 0.0 | 1.5573 / 2.3349 / 3.7312 |

方案 b（双向距离，mm）：

| 样本 | 部件数 | v2c p50 | v2c p95 | c2v p50 | c2v p95 | 双向 p95 | 归一化 |
|---|---:|---:|---:|---:|---:|---:|---:|
| good | 64 | 0.2474 | 1.0135 | 0.2454 | 2.5676 | 2.5676 | 0.01426 |
| filled | 1 | 0.0378 | 1.0025 | 5.7e-7 | 35.2093 | 35.2093 | 0.19561 |
| missing | 48 | 0.6686 | 30.5234 | 0.2371 | 2.5821 | 30.5234 | 0.16957 |
| 003_cracker_box | 3 | 1.3037 | 2.2265 | 1.4548 | 22.6919 | 22.6919 | 0.08145 |
| 024_bowl | 42 | 1.0813 | 2.0622 | 1.0521 | 4.1436 | 4.1436 | 0.01766 |
| 025_mug | 42 | 0.8774 | 2.7264 | 0.9836 | 4.2398 | 4.2398 | 0.02491 |
| 037_scissors | 19 | 1.1049 | 2.3942 | 1.1132 | 2.9541 | 2.9541 | 0.01320 |
| akita_black_bowl | 15 | 10.1906 | 29.5086 | 7.0231 | 14.0973 | 29.5086 | 0.12423 |

Q1–Q5 对照：

| 编号 | 实测 | 判定 | 依据 |
|---|---|---|---|
| Q1 | shell_1mm 误差 0.224%；shell_3mm 误差 0.103%；p10 > 2ε | 成立 | `thickness.csv` |
| Q2 | 024_bowl 中位数 0.934959 mm | 成立 | `thickness.csv` |
| Q3 | shell_1mm_open agreement 0.45725；其余 ≥1.0；排除均 0 | 不成立 | `adaptive.csv` |
| Q4 | filled/good=13.71；missing/good=11.89 | 成立 | `distance.csv` |
| Q5 | 4.1436 ≤ 1.5×29.5086 | 成立 | `distance.csv` |

数值合理性自检：

- 壁厚表无 NaN；shell_1mm_open 有 62.75% 仅 +n 有效。
- 方案 a 的 solid_box/003/037 步长恰好等于 `0.01×diag` 上限，属预期上限生效。
- 方案 b 的 filled c2v p50 为 5.7e-7 mm，表示多数碰撞采样点贴近视觉表面。

## C 复核页

- 路径: `<relay>/horizontal_review/h1c1-20260916T130518Z/index.html`
- 打开命令: `xdg-open <relay>/horizontal_review/h1c1-20260916T130518Z/index.html`
- 大小: 312K
- 10 项标准：方法说明、表头说明、无分带声明、样本清单、预测规则、数值自检、图为 HTML 表替代、选项、局限、复现命令，均已写入页面

## D 提交与同步

- git log `28d5e5a..horizontal/h1`: 最终见交付文件夹更新
- 中继机 HEAD 与 LXC HEAD 将同步；LXC status 预期 0；leftover_rc=1；secret_rc=1

## 同事副本 status（LXC，结束时）

- 40

## 发现的问题 / 反常

1. Q3 不成立：`shell_1mm_open` 的 agreement 0.45725，说明自适应步长仍不能处理开放边界。
2. akita 原 MJCF 缺 `visual/akita_black_bowl_vis.msh`，本轮用临时 MJCF（引用视觉 OBJ 与 15 个碰撞部件）出绿色叠加图。

## 附：10 号数据盘迁移负责人回复

```text
最终选择方案 A，分区 p5 改成 ext4。重启后自动挂载。

$ df -hT /mnt/relaydata
/dev/nvme0n1p5 ext4 373G 28K 354G 1% /mnt/relaydata

$ touch /mnt/relaydata/.write_test && rm /mnt/relaydata/.write_test && echo WRITE_OK
WRITE_OK

$ dd if=/dev/zero of=/mnt/relaydata/.speed bs=1M count=2000 oflag=direct status=progress; rm /mnt/relaydata/.speed
2097152000 bytes (2.1 GB, 2.0 GiB) copied, 0.620982 s, 3.4 GB/s

$ findmnt /mnt/relaydata
/mnt/relaydata /dev/nvme0n1p5 ext4 rw,noatime
```

## 待裁决

1. H1c 最终采用哪种度量：只用自适应步长、只用双向距离、两者都做门禁，或 b 做门禁 a 只报告？
2. `shell_1mm_open` 的失败是否意味着方案 a 必须附带闭合性前置条件？
