# 回传 H1c-2 2026-09-16T13:34:38Z

总体状态: PASS
执行模型（卡头）: deepseek-4.1-flash via Codex
实际计费 / API 返回的模型名: 不可见
所执行任务卡 sha256: `418ca292041bd765cbad0273f879686dfb0fff60338e472532383f5f2590b0a6`

> 一句话：R1 缝面修正成立——已知答案的 `box_split2/8` 旧 c2v p95 10.62/19.96 mm，新方法降到 7.45e-7 mm（机器精度）；但 R2 不成立——`003_cracker_box` 的 c2v p95 只降到 18.90 mm，仍远超 5 mm 目标。R3/R4/R5 成立。全部 11 个样本走 `union` 路径，无回退、无失败部件。

---

## M 数据迁移

- 迁移前 `du`: `195M  <relay>/embodied-data`
- 文件数（src/dst）: `886 / 886`
- SHA_IDENTICAL: `SHA_IDENTICAL`（`M-compare.txt` 原文；`cmp M-src.sha M-dst.sha` 无差异）
- LINKS_IDENTICAL: `LINKS_IDENTICAL`（8 条符号链接清单一致）
- readlink: `<relay>/embodied-data -> /mnt/relaydata/embodied-data`（`readlink -f` 输出 `/mnt/relaydata/embodied-data`）
- 冒烟: `<relay>/embodied-data/.../ingested 1 / 1;  failures: 0`，`ycb_003_cracker_box  gates 1-7: ALL PASS`（`M-smoke.log` 末两行原文；7 门全过）
- 旧目录: 已删除（冒烟通过后 `rm -rf <relay>/embodied-data.old`）
- df 前后（/ 与 /mnt/relaydata）:

```text
# 前（0-df-before.txt）
/dev/nvme0n1p5 ext4  373G   28K  354G   1% /mnt/relaydata
/dev/sda2      ext4  468G  414G   30G  94% /
# 后（M-df-after.txt）
/dev/nvme0n1p5 ext4  373G  211M  354G   1% /mnt/relaydata
/dev/sda2      ext4  468G  414G   30G  94% /
```

8 条旧归档符号链接全部是**绝对路径**，指向 `<relay>/embodied-data/archives/...`，经新链接解析到新盘，仍然有效（`M-link-targets.txt`）。没有指向 `.old` 以外其他位置的链接。

## A 样本

MJCF 清单（`A-compile.txt` 原文逐字；编译=逐样本 `mujoco.MjModel.from_xml_path`）:

| 样本 | 路径 | sha256 | 编译 | group0 mesh/非mesh | group1 mesh |
|---|---|---|---|---:|---:|
| 003_cracker_box | `<relay>/embodied-data/derived/ycb/h1b1b-20260916T081919Z/mjcf/003_cracker_box/ycb_003_cracker_box.xml` | `3529067f6514ff20…` | PASS | 3 / 0 | 1 |
| 024_bowl | `<relay>/embodied-data/derived/ycb/h1b1b-20260916T081919Z/mjcf/024_bowl/ycb_024_bowl.xml` | `b0287d736cc3b3a4…` | PASS | 42 / 0 | 1 |
| 037_scissors | `<relay>/embodied-data/derived/ycb/h1b1b-20260916T081919Z/mjcf/037_scissors/ycb_037_scissors.xml` | `569cabfb31e117c0…` | PASS | 19 / 0 | 1 |
| 025_mug | `<relay>/embodied-data/scratch/h1c2-20260916T133438Z/h1a/mjcf/025_mug/ycb_025_mug.xml` | `2ed4a5e21a58895c…` | PASS | 42 / 0 | 1 |
| akita_promoted | `<relay>/embodied-data/scratch/h1c2-20260916T133438Z/akita_promoted/akita_black_bowl.xml` | `beb7ad3515c5a81e…` | PASS | 15 / 0 | 1 |
| akita_libero_original | `<relay>/embodied-data/scratch/h1c2-20260916T133438Z/akita_libero_original/akita_black_bowl.xml` | `18c1074cfa09baea…` | PASS | 0 / 40 | 1 |

- akita 视觉 msh: 路径=`akita_promoted/visual/akita_black_bowl_vis.msh` sha256=`6474d536a740e995c3a2eaeb74c61e14da94131b0b222c250b61b30b13d11229`（从 LXC `stable_scanned_objects/akita_black_bowl/visual/` 取回，MJCF 期望的相对路径一致）；随附纹理 `texture.png` sha256=`8a646d98b084b7400dd91beed9c83e10b4a4dca572896b3974356b7937a4bd85`。
- `akita_libero_original` 的 group 0 全是**非 mesh** 碰撞体（40 个），按 `geom_size` 与世界位姿构造网格后并入，`distance_v2.csv` 的 `nonmesh_collision=40` 记录了这一点。
- 合成样本自检（`A-box-split.txt` / `synth/box_split_manifest.json`）：`box_split2`=2 块、`box_split8`=8 块，均为 60×40×100 mm 实心盒切分，真值「并集外表面=盒表面」。复用 H1c-1 的 `good`(64 凸块) / `filled`(1 凸包) / `missing`(48 凸块)。

## B 度量

预测 R1–R5（`B0-predictions.txt`，跑之前抄录）:

```text
R1: box_split2/box_split8 旧方法 c2v p95 >=10 mm，新方法 <=0.05 mm
R2: 003_cracker_box 新方法 c2v p95 <=5.0 mm（旧 22.7 mm）
R3: akita_promoted v2c p50 <=2.0 mm
R4: 024_bowl 双向 p95 <=1.5 * akita_promoted 双向 p95
R5: 新方法下 filled/good 与 missing/good 双向 p95 比值都 >=3
```

distance_v2 表（单位 mm；`union/回退` 全部为 `union`，`失败部件` 全部为 0）:

| 样本 | union/回退 | 部件 | v2c p50 | v2c p95 | v2c max | c2v p50 | c2v p95 | c2v max | 双向 p95 | 归一化 | 视觉bbox mm | 碰撞bbox mm |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 003_cracker_box | union | 3 | 1.303665 | 2.226463 | 5.534916 | 1.375167 | **18.902709** | 31.389330 | **18.902709** | 0.067849 | 71.80/164.04/213.44 | 74.06/166.06/215.69 |
| 024_bowl | union | 42 | 1.081255 | 2.062220 | 3.023424 | 1.091471 | 4.204247 | 6.379392 | 4.204247 | 0.017916 | 161.46/161.16/55.01 | 162.41/162.08/56.47 |
| 037_scissors | union | 19 | 1.104961 | 2.394230 | 4.228745 | 1.110475 | 2.754102 | 6.547264 | 2.754102 | 0.012306 | 96.08/201.52/**15.67** | 97.76/202.94/**17.54** |
| 025_mug | union | 42 | 0.877376 | 2.726413 | 6.015925 | 0.986204 | 4.144099 | 10.358341 | 4.144099 | 0.024348 | 116.98/93.13/81.30 | 117.95/94.00/82.42 |
| akita_promoted | union | 15 | 0.823504 | 3.907924 | 7.551524 | 1.115908 | 5.663691 | 7.732470 | 5.663691 | 0.034064 | 111.78/111.26/52.65 | 112.31/111.89/53.41 |
| akita_libero_original | union | 40 | 1.124322 | 3.643789 | 5.315355 | 1.247655 | 3.797573 | 5.903271 | 3.797573 | 0.022840 | 111.78/111.26/52.65 | 107.20/107.01/50.54 |
| good | union | 64 | 0.247372 | 1.013514 | 1.953272 | 0.238336 | 2.683556 | 3.596545 | 2.683556 | 0.014909 | 120/120/60 | 120/120/60 |
| filled | union | 1 | 0.037752 | 1.002512 | 1.019558 | 1.29e-6 | 36.011966 | 57.851591 | 36.011966 | 0.200066 | 120/120/60 | 120/120/60 |
| missing | union | 48 | 0.668574 | 30.523422 | 47.082615 | 0.244173 | 2.616265 | 3.482478 | 30.523422 | 0.169575 | 120/120/60 | 119.87/120/59.99 |
| box_split2 | union | 2 | 2.5e-15 | 7.8e-15 | 2.2e-14 | 6.7e-7 | 7.45e-7 | 7.45e-7 | 7.45e-7 | 6.0e-9 | 60/40/100 | 60/40/100 |
| box_split8 | union | 8 | 8.7e-16 | 6.9e-15 | 1.6e-14 | 6.7e-7 | 7.45e-7 | 7.45e-7 | 7.45e-7 | 6.0e-9 | 60/40/100 | 60/40/100 |

旧方法对照（H1c-1 `thin_wall_metrics.surface_distance`，c2v p95 mm）:

| 样本 | 旧 c2v p95 | 新 c2v p95 | 变化 |
|---|---:|---:|---|
| box_split2 | 10.623942 | 7.45e-7 | 修正确认（真值 0） |
| box_split8 | 19.961672 | 7.45e-7 | 修正确认（真值 0） |
| 003_cracker_box | 22.691913 | 18.902709 | 仅降 16.7%，未达 5 mm |

R1–R5 对照:

| 编号 | 实测 | 判定 | 依据 |
|---|---|---|---|
| R1 | 旧 10.6239/19.9617 ≥10；新 7.45e-7 ≤0.05 | **成立** | `out/old_distance.csv`、`out/distance_v2.csv` |
| R2 | 新 c2v p95 = 18.902709 > 5.0 | **不成立** | `out/distance_v2.csv` |
| R3 | akita_promoted v2c p50 = 0.823504 ≤2.0 | **成立** | `out/distance_v2.csv` |
| R4 | 4.204247 ≤ 1.5×5.663691 = 8.495537 | **成立** | `out/distance_v2.csv` |
| R5 | filled/good=13.42；missing/good=11.37，均 ≥3 | **成立** | `out/distance_v2.csv` |

数值合理性自检:

- 通用四项：`distance_v2.csv` 无 NaN / inf；无「恰好等于 0.05 / 1.0」等参数值残留；`box_split*` 的新距离落在机器精度（1e-14 量级），符合真值 0；`filled` 的 c2v p50 = 1.29e-6 mm，表示多数并集外表面采样点贴视觉表面，符合「充满」语义。
- **参照样本与已知状态相符性**：
  - `akita_promoted`（已采纳资产）：v2c p50 = 0.823504 mm，符合「已采纳、贴合良好」；`003_cracker_box`（7 门全过）：v2c p50 = 1.303665 mm，符合；`box_split*`：双向 p95 ≈ 7.45e-7 mm，符合真值 0；`good`（好碰撞体）：双向 p95 = 2.683556 mm，处于合理低值。
  - `akita_libero_original`（LIBERO 原始粗糙碰撞体）v2c p50 = 1.124322 mm，与采纳版同量级，符合「原始资产即可用」的既有结论。
- **包围盒差异 >10% 标红**：仅 **`037_scissors` 的 z 轴 15.671 → 17.542 mm（相对差 11.94%）**，标红并列入存疑项；其余样本三轴相对差均 <10%。

## C 复核页

- 路径: `<relay>/horizontal_review/h1c2-20260916T133438Z/index.html`
- 打开命令: `xdg-open <relay>/horizontal_review/h1c2-20260916T133438Z/index.html`
- 大小: 804K（含 6 张绿色碰撞体叠加 grid；≤3 MB 限制满足）
- 10 项标准逐项自查:

| 项 | 位置 |
|---|---|
| 1 方法说明（脚本/函数名、参数 n=20000 seed=0 τ=1e-4、公式） | 第 1 节 `<pre>` |
| 2 表头说明（单位 mm、越小越好） | 第 2 节 |
| 3 分组/分带（本卡无分带） | 第 3 节 |
| 4 样本清单（路径+sha256+部件 sha+合成真值） | 第 4 节表 + `summary.json` |
| 5 预测与判定规则（R1–R5 原文+实测+判定+依据） | 第 5 节表 |
| 6 数值合理性自检（含参照样本相符性、包围盒标红） | 第 6 节表 + 红字行 |
| 7 图（每真实样本一张绿色叠加 grid；新旧 c2v 对照表） | 第 7 节 6 张图 + 旧方法表 |
| 8 选项（a/b/c/d 给负责人裁决） | 第 8 节 `.q` |
| 9 已知局限 | 第 9 节 |
| 10 复现命令 | 第 10 节 `<pre>` |

## D 提交与同步

- git log `6154469..horizontal/h1`: 单一提交「横向：H1c-2 回传 —— 数据迁移与距离度量修正」，改动只在 `CHANGELOG.md` 与 `results/horizontal/h1c2-20260916T133438Z-6154469-distance-metric-fix/`。
- 脱敏：`leftover_rc=1`、`secret_rc=1`（提交前测得，规则同 H0c C2）。两份 sha 清单各 129,933 字节（<1 MB），完整收录未截断。
- 中继机 HEAD / LXC HEAD / LXC status 与 bundle `horizontal-h1c2.bundle`（base `6154469`）的 sha256、字节数：bundle 在本提交之后生成，不在本文件里回填，见交付包 `12-H1c2-回传/MANIFEST.md` 与 `H1c2-回传.md`。

## 同事副本 status（LXC，结束时）

- `<lxc>/ConvexWarp-MJ`: 保持 40（只读，未改动）；最终读数见交付包 `H1c2-回传.md`。

## 发现的问题 / 反常

1. **R2 不成立**：`003_cracker_box` 的碰撞→视觉 p95 从 22.69 mm 只降到 18.90 mm，仍远超 5 mm 目标。缝面去重（并集）把两个已知答案样本压到机器精度，说明缝面确实是伪影来源之一，但 `003_cracker_box` 的高分位数另有来源——很可能是个别碰撞部件整体偏离视觉表面（c2v max 31.39 mm，远超 p95 18.90 mm，说明是少量远端离群点而非普遍缝隙）。
2. **`037_scissors` 的 z 轴包围盒相对差 11.94%**，超 10% 阈值，标红存疑：视觉 z 15.671 mm vs 碰撞 z 17.542 mm，碰撞体在厚度方向偏厚。
3. `akita_promoted` 的 v2c p95 = 3.91 mm > c2v p50 = 1.12 mm，说明视觉表面存在少量远离任何碰撞部件的点（薄壁内侧），属预期但记录在案。

## 待裁决

1. **H1c 最终采用哪种度量**（复核页第 8 节）：(a) 只用自适应步长；(b) 只用双向距离并重标阈值；(c) 两者都作门禁；(d) 双向距离作门禁、自适应步长只报告。本卡 R1/R3/R4/R5 成立、R2 不成立，若选 (b)/(c)/(d)，需先在 LIBERO 群体上重新标定双向距离阈值。
2. **`003_cracker_box` 的 c2v 高位如何处置**：是否要求拆出「远端离群点占比」作为一个独立报告量，还是等下一卡专门诊断 003 的 31 mm 离群点来源？
3. **`037_scissors` z 轴包围盒 11.94% 差异**是否需要在下一卡纳入门禁或仅作报告。

---

## 附：M 节迁移前数据（负责人 10 号卡片回复，供追溯）

```text
最终选择方案 A，分区 p5 改成 ext4。重启后自动挂载。
$ findmnt /mnt/relaydata
/mnt/relaydata /dev/nvme0n1p5 ext4 rw,noatime
$ touch/rm 写测试 -> WRITE_OK
$ dd 2 GiB oflag=direct -> 3.4 GB/s
```
