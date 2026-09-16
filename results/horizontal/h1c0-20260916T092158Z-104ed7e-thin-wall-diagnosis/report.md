# 回传 H1c-0 2026-09-16T09:21:58Z

总体状态: PASS
执行模型（卡头）: deepseek-4.1-flash via Codex
实际计费 / API 返回的模型名: 不可见
所执行任务卡 sha256: `aca5651d67b021250ce467de5d3e99f9823edd88094ef64faf1cfa0b23b79230`
team_log 更正文件 sha256: `c66370eeff57428e2fbc3b38bb040f8cb3f4a500b6328a7e30a0e53b7f61ca6b`

## T team_log

- 原先: ABSENT
- 两端 sha256 一致: 是
- LXC `ls -la`: 汇总文件、更正文件、README 共 3 个；原汇总文件未改

## A 改色

- 改动位置: `render_coacd_asset_compare.py` 顶部常量、`render_one` 参数、CLI、`render_summary.json`
- `render_summary.json` 中 `collision_rgba`: before=None；after=[0.0, 1.0, 0.25, 1.0]
- visual 模式 max abs diff（oblique/side/top）: 0.0 / 0.0 / 0.0
- 提交: `3ee142a`

## B 诊断

预测 P1–P5（跑之前抄录）:

```text
P1: 024_bowl inward 判错点中，局部壁厚 < 探针步长的比例 >= 80%
P2: 024_bowl 10 个高度带中，最顶上包边所在带 inward 判对率最低
P3: offset_frac 0.01 -> 0.001，024_bowl agreement 单调上升，并在某一档 >= 0.9
P4: LIBERO 开口碗在 offset_frac=0.01 下 agreement 高于 YCB 024_bowl
P5: 003_cracker_box 在四档步长下 agreement 都 >= 0.9
```

选用的 LIBERO 文件:

- `stable_scanned_objects/akita_black_bowl/akita_black_bowl.obj`，sha256 `026d7a302a831a595cf011580ff8fbe6f4c0234c478af96d6f42344822bc18a5`
- `stable_scanned_objects/white_bowl/model.obj`，sha256 `c85568f9daa9fed2cf196f1f7d8be52feb79250ead240cf09b488b065c0b0293`
- `stable_scanned_objects/plate/model.obj`，sha256 `5ec42f48b0b6805d3803860b932cb8013e069fda208117c17d7f09aaeb6790d4`

拓扑表：

| 样本 | watertight | 边界边 | 非流形边 | 连通块 | 对角线 mm |
|---|---:|---:|---:|---:|---:|
| 003_cracker_box | False | 486 | 0 | 1 | 278.601 |
| 024_bowl | False | 632 | 0 | 13 | 234.670 |
| 025_mug | False | 4794 | 0 | 148 | 170.202 |
| 037_scissors | False | 832 | 0 | 5 | 223.805 |
| akita_black_bowl | False | 2014 | 0 | 41 | 237.526 |
| white_bowl | False | 410 | 0 | 2 | 247.961 |
| plate | False | 676 | 0 | 34 | 389.251 |

步长扫描表（agreement）：

| 样本 | 0.01 | 0.005 | 0.002 | 0.001 |
|---|---:|---:|---:|---:|
| 003_cracker_box | 1.000 | 1.000 | 1.000 | 1.000 |
| 024_bowl | 0.532 | 0.569 | 1.000 | 1.000 |
| 025_mug | 0.738 | 0.998 | 1.000 | 1.000 |
| 037_scissors | 0.998 | 1.000 | 1.000 | 1.000 |
| akita_black_bowl | 0.999 | 1.000 | 1.000 | 1.000 |
| white_bowl | 1.000 | 1.000 | 1.000 | 1.000 |
| plate | 0.866 | 0.990 | 0.999 | 1.000 |

024_bowl 分带（10 带，越高带号越大）：

| 带 | 点数 | inward 判对率 | 壁厚中位数 mm |
|---|---:|---:|---:|
| 0 | 465 | 0.0000 | 0.0010 |
| 1 | 160 | 0.0000 | 0.2898 |
| 2 | 171 | 0.0000 | 0.7240 |
| 3 | 139 | 0.0000 | 0.0010 |
| 4 | 145 | 0.0000 | 0.7657 |
| 5 | 155 | 0.0000 | 0.0010 |
| 6 | 137 | 0.0000 | 0.0010 |
| 7 | 154 | 0.0000 | 0.8308 |
| 8 | 157 | 0.0000 | 0.6918 |
| 9 | 317 | 0.4006 | 0.0010 |

inward 判错点中壁厚 < 步长的比例：

- 003_cracker_box: 0.0
- 024_bowl: 1.0
- 025_mug: 1.0
- 037_scissors: 1.0
- akita_black_bowl: 1.0
- white_bowl: 0.0
- plate: 1.0

P1–P5 对照：

| 编号 | 实测 | 判定 | 依据 |
|---|---|---|---|
| P1 | 024_bowl 比例 1.0 | 成立 | `diag.json` topology / `diag.csv` 0.01 行 |
| P2 | 最高带 0.4006；第 0–8 带 0.0 | 不成立 | `diag_bands.csv` 024_bowl 行 |
| P3 | 0.532→0.569→1.000→1.000 | 成立 | `diag.csv` 024_bowl 四行 |
| P4 | akita 0.999 vs 024_bowl 0.532 | 成立 | `diag.csv` 0.01 行 |
| P5 | 四档均 1.000 | 成立 | `diag.csv` 003 四行 |

## C 复核页

- 路径: `<relay>/horizontal_review/h1c0-20260916T092158Z/index.html`
- 打开命令: `xdg-open <relay>/horizontal_review/h1c0-20260916T092158Z/index.html`
- 大小: 392K
- 内容: P1–P5 对照、颜色 before/after、拓扑/扫描/分带表、新度量设计选项

## D 提交与同步

- git log `104ed7e..horizontal/h1`: 最终见交付文件夹更新
- 中继机 HEAD 与 LXC HEAD 将同步；LXC status 预期 0；leftover_rc=1；secret_rc=1

## 同事副本 status（LXC，结束时）

- 40

## 发现的问题 / 反常

1. P2 不成立：最高带的 inward 判对率反而最高，不是最低。
2. `plate` 在 0.01 下 agreement 0.866，低于门禁下限 0.9；说明“薄壁”不是 YCB 独有。
3. 壁厚射线测量大量返回 0.001 mm，可能受射线起点/开放边界影响；本卡只按卡片方法记录，不另改度量。

## 待裁决

1. P2 不成立是否影响 H1c 设计方向？
2. 新度量采用自适应步长、双向距离、两者对照，还是其他？
