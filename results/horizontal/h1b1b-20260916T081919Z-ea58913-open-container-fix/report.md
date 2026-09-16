# 回传 H1b-1b 2026-09-16T08:19:19Z

总体状态: PASS
执行模型: deepseek-v4-pro via Codex
所执行任务卡 sha256: `8b69a9a88ebaa610dc8b0be08c055629660433189dc0a8d0348ac751b118ae23`

## A 修复

- 红灯（A1）原文: `AssertionError: ingest_one uses undefined name: ['CSM']`；修正测试对嵌套函数参数绑定后仍只剩 `CSM`
- 修改位置: `ingest_ycb.py` 的 `ingest_one` 恢复 `import coacd_solid_metrics as CSM`；门禁字典的 `coacd` 直接使用 `chosen["gate"]`
- detail 一致性做法: `gates["coacd"]` 复用阶梯 chosen 的 GateResult，不再二次拼接 `fidelity could not be measured`
- 绿灯（A3）: `test_ingest_ycb_names.py + test_ingest_ycb_ladder.py` 共 20 passed
- 回归: 218 passed
- git diff 三文件为空: 是
- 提交: `f64b25e`

## B 重跑（每件都抄原文）

| 对象 | ingested N / M; failures: K | 阶梯（次序/threshold/status/部件数/指标） | 门禁 1–7 |
|---|---|---|---|
| 024_bowl | `ingested 1 / 1;  failures: 0` | 1/0.05/NOT_ADJUDICABLE/42/REFUSED | FAIL `coacd`，其余 PASS |
| 037_scissors | `ingested 1 / 1;  failures: 0` | 1/0.05/FAIL/11/0.026959；2/0.03/PASS/19/0.014557 | ALL PASS |
| 003_cracker_box | `ingested 1 / 1;  failures: 0` | 1/0.05/PASS/3/0.019621 | ALL PASS |

024_bowl 的 coacd detail 全文：

```text
fidelity could not be measured: containment test agrees with known answers only 0.532 of the time (floor 0.9); outward 1.000 inward 0.064. The source is too open for a winding-number inside-test, so over-coverage cannot be separated from under-coverage on it. -- this is 'not adjudicable', NOT 'the asset is bad'
```

确认无重复句子：`fidelity could not be measured` 在该字符串中只出现 1 次。

## C 复核页

- 路径: `<relay>/horizontal_review/h1b1b-20260916T081919Z/index.html`
- 打开命令: `xdg-open <relay>/horizontal_review/h1b1b-20260916T081919Z/index.html`
- 大小: 1.3M；渲染 rc: 024_bowl=0，037_scissors=0，003_cracker_box=0
- 渲染分辨率偏差: 任务卡要求 768，但默认 framebuffer 为 640×480；768 和 640 高均失败，最终用 640×480 生成
- 存疑项:
  - Q1 `024_bowl`：coacd 不可裁决；内腔探针在 30/50/70/90% 高度均无部件包住；选项 (a) 等 H1c 新度量，(b) 其他
  - Q2 `037_scissors`：0.05 FAIL（11 部件，0.026959）→ 0.03 PASS（19 部件，0.014557）；选项 (a) 接受 chosen，(b) 其他
  - Q3 `003_cracker_box`：编译质量 0.233871 kg，密度 100 kg/m³，YCB 实测质量 453 g；选项 (a) `packaged_full_uniform`，(b) `unknown_fill`，(c) 其他

## D 提交与同步

- git log `ea58913..horizontal/h1`: 最终见交付文件夹更新
- 中继机 HEAD 与 LXC HEAD 将同步；LXC status 预期 0；leftover_rc=1；secret_rc=1

## 同事副本 status（LXC，结束时）

- 40

## 发现的问题 / 反常

1. `render_coacd_asset_compare.py` 在默认 MJCF 上无法达到任务卡要求的 768；最终使用 640×480，属于渲染参数偏差。
2. `ladder.json` 的 solid_sym 汇总使用 `max(under, over)`，与日志中的 sym 字段一致。

## 待裁决

1. 复核页的三个存疑项由负责人在页面上裁决。
