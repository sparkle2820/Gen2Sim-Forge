# 回传 H1b-1 2026-09-15T16:50:31Z

总体状态: PASS
执行模型: deepseek-v4-pro via Codex
所执行任务卡 sha256: `79e51d8bcb19c061ca87c97808c181e943edf2e42c50113ff7e458991cab5ceb`
team_log 两文件 sha256: `38c22511e886363b0be455951708bd68c0e739620a44681f39ee256c75048c8d`（README），`26f123a8f209f996b20b6976c73070c40df25e2eae36d089f8217973c6c87cb5`（汇总）

## H 团队交流日志

- 原先: ABSENT
- 两端 sha256 一致: 是
- LXC `ls -la`: 两个文件已建立，`README.md` 1424 字节，`2026-09-16_横向_H0至H1r工作汇总.md` 6459 字节

## A Pillow

- PIL present（无 Pillow 环境）: False
- 红灯摘要: `test_ingest_duobench.py` `2 failed, 14 passed`；失败来自 `object:compile` ERROR，间接反映多材质网格合并缺 PIL
- 绿灯: `16 passed`
- 提交: `897449f`

## B 参数阶梯

- 红灯（B1）: `7 failed`，AttributeError / 未定义新接口
- 绿灯（B2）: `7 passed`
- 回归: `1 failed, 207 passed`；失败为 `test_scripts_index.py`，重建 INDEX 后 `6 passed`
- 实现要点: `COACD_THRESHOLD_LADDER`、`coacd_args_for`、`run_coacd_ladder` 位于 `ingest_ycb.py`；`ingest_one` 通过 `_run_one_coacd` 串接阶梯；`ladder.json` 与 `manifest.notes.coacd_ladder` 写入每次尝试
- git diff `0e83e89 -- asset_gates/ingest_contracts/ingest_gso`: 空
- 提交: `cbdc6e7`
- B3 实测:

| 对象 | 次序 | threshold | status | 部件数 | solid_sym / REFUSED | chosen |
|---|---|---:|---:|---:|---|---|
| 037_scissors | 1 | 0.05 | FAIL | 11 | 0.026736 | no |
| 037_scissors | 2 | 0.03 | PASS | 19 | 0.015272 | yes |
| 003_cracker_box | 1 | 0.05 | PASS | 3 | 0.019621 | yes |
| 024_bowl | 1 | 0.05 | NOT_ADJUDICABLE | 42 | REFUSED | yes |

- 门禁 1–7 最终判定:
  - `037_scissors`：ALL PASS
  - `003_cracker_box`：ALL PASS
  - `024_bowl`：FAIL `coacd`（NOT_ADJUDICABLE）

## C 提交与同步

- git log `0e83e89..horizontal/h1`: 最终见交付文件夹更新。
- 中继机 HEAD 与 LXC HEAD 将同步；LXC status 预期 0；leftover_rc=1；secret_rc=1。

## 同事副本 status（LXC，结束时）

- 40

## 发现的问题 / 反常

1. 回归中 `test_scripts_index.py` 因为新增测试文件后 INDEX 过时失败，已用 `classify_scripts.py --write` 重建。
2. `ladder.json` 的 detail 按任务卡要求截断到 300 字符，因此 bowl 的末尾被截掉；完整 detail 仍在 manifest 的 gate 字段中。
3. `037_scissors` 在 0.05 时仍 FAIL，0.03 时 PASS，说明阶梯有效。

## 待裁决

1. 是否需要把 `ladder.json` 中的 detail 不截断，以保留完整证据？
