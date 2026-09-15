# 回传 H1a 2026-09-15T15:10:52Z

总体状态: PARTIAL
执行模型: deepseek-v4-pro via Codex
所执行任务卡 sha256: `3ed67b55c8d03e14ce43629facd35af2fda507048203d1d4d2b3755babbb2a9c`

## A Pillow

- 红灯: INCOMPLETE。按当前 `requirements-assets.txt` 新建环境后，加载 `003_cracker_box/textured.obj` 成功：`loaded 8427`，没有报 `No module named 'PIL'`；确认环境 `PIL_spec=None`。
- 绿灯: 未执行修复；未修改 requirements。
- 提交: 无。

## B 归档

| id | 字节 | sha256 前 16 位 | 与旧副本一致 |
|---|---|---:|---|
| `003_cracker_box` | 11434893 | `0f084b0212274700` | 是 |
| `005_tomato_soup_can` | 10606298 | `264f28559475e8e5` | 旧副本 ABSENT |
| `024_bowl` | 7253020 | `ac73b566d4f17c3c` | 是 |
| `025_mug` | 7658239 | `4b640afc1baaa940` | 是 |
| `037_scissors` | 4725522 | `a70d2be8fae0d79c` | 是 |

## C CoACD

| id | 部件数 | 耗时 | params_sha 前 16 位 | 状态 |
|---|---|---:|---:|---|
| `003_cracker_box` | 3 | 21.730s | `19a39953cd3b9b2d` | PASS |
| `005_tomato_soup_can` | 41 | 73.425s | `19a39953cd3b9b2d` | PASS |
| `024_bowl` | 42 | 74.743s | `19a39953cd3b9b2d` | PASS |
| `025_mug` | 42 | 112.648s | `19a39953cd3b9b2d` | PASS |
| `037_scissors` | 11 | 20.892s | `19a39953cd3b9b2d` | PASS |

## D 门禁 1–7

矩阵：

| object | watertight | scale | frame | coacd | collision | mass | friction |
|---|---|---|---|---|---|---|---|
| `003_cracker_box` | PASS | PASS | PASS | PASS | PASS | PASS | PASS |
| `005_tomato_soup_can` | PASS | PASS | PASS | PASS | PASS | PASS | PASS |
| `024_bowl` | PASS | PASS | PASS | FAIL | PASS | PASS | PASS |
| `025_mug` | PASS | PASS | PASS | FAIL | PASS | PASS | PASS |
| `037_scissors` | PASS | PASS | PASS | FAIL | PASS | PASS | PASS |

非 PASS 格子：

- `024_bowl / coacd`：类=`不可裁决`；detail=`fidelity could not be measured: containment test agrees with known answers only 0.532 of the time (floor 0.9); outward 1.000 inward 0.064. The source is too open for a winding-number inside-test, so over-coverage cannot be separated from under-coverage on it.`
- `025_mug / coacd`：类=`不可裁决`；detail=`fidelity could not be measured: containment test agrees with known answers only 0.738 of the time (floor 0.9); outward 0.999 inward 0.476. The source is too open for a winding-number inside-test, so over-coverage cannot be separated from under-coverage on it.`
- `037_scissors / coacd`：类=`碰撞体`；detail=`normalized symmetric Hausdorff 0.02691 > 0.0265 (the worst LIBERO candidate we accepted)`

开口容器探针（D3）：

- `024_bowl`：z30/z50/z70/z90 的 `inside_parts` 均为 `0 of 42`
- `025_mug`：z30/z50/z70/z90 的 `inside_parts` 均为 `0 of 42`
- 结论：CoACD 碰撞部件没有在这些高度把开口容器内腔填实。

身份裁决（D4）：

- 每件的 OBJECT 与 COLLISION 均为 `DISTINCT`，COACD 均为 `DERIVED`；无 ERROR、无 INCOMPLETE。

## E 归档与提交

- git log --oneline `d74378d..horizontal/h1`：本文件写入时尚未提交；最终见交付文件夹中同文件更新。
- results 目录大小：约 15 KB（未含 report.md 前的体积）。
- 脱敏：`leftover_rc=1`；`secret_rc=1`；误报：无。
- bundle：生成于提交后；最终见交付文件夹。

## F 门禁 8 前置调查

- `openvla-mj313`：路径=`<lxc>/miniconda3/envs/openvla-oft-mj313`；python=3.10.20；mujoco=3.13.0；mujoco_warp=3.13.0；warp=1.17.0。
- `verify_ycb_mjwarp.py` 依赖缺口：未发现缺失；脚本 import 的 `numpy`、`mujoco`、`mujoco_warp`、`warp`、`PIL` 均存在，`mjwarp_gl_clamp`/`asset_gates` 来自仓库代码。
- 交流日志文件夹候选：
  - `<lxc>/rlinf_run/logs`
  - `<lxc>/openvla-oft/logs`
  - `<lxc>/flow_matching/logs`
  - `<lxc>/lingbot-va/logs`
  - 未发现明显的人工交流目录；以上均为程序日志，格式为训练/评估日志。
- GPU0：总显存=24576 MiB；已用=363 MiB；利用率=0%。
  - 进程：PID `440268`，348 MiB，`python <lxc>/w3_gs_service.py --socket /tmp/scale_gs.sock --asset A01 --ready-file <lxc>/scale/ready`

## 同事副本 status（结束时）

- 40

## 发现的问题 / 反常（按严重度）

1. A 节假设未复现：当前 requirements 环境下加载该 textured OBJ 不需要 Pillow，因此未改 requirements。
2. `024_bowl` 与 `025_mug` 的 coacd 门禁是 `not adjudicable`，不是质量失败。
3. `037_scissors` 的 Hausdorff 仅比阈值高 0.00041。
4. 系统 `/usr/bin/python3` 无 ensurepip，无法用 `python3 -m venv`；改用 conda base Python 创建 reqcheck 环境。

## 待裁决

1. A 节是否还需要用别的 YCB OBJ 复现 Pillow 依赖问题，还是保持 requirements 不变？
2. 开口容器的 `coacd` 门禁是否需要在 H1a-2 用门禁 8 或人工复核后单独放行？
3. `037_scissors` 是否接受为试点 FAIL 样例，还是调整 CoACD 参数重跑？
