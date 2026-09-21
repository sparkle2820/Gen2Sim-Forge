# release-002 相对 release-001 的进出（依据负责人裁决，卡 H1e）

- 裁决文件：`verdicts-h1b3-20260918T115524Z-2026-09-18T12-56-41-358Z.json`
- 裁决文件 sha256：`c681e650ec2862dc1fb3e58c1bc2b146647b1ec76568586d171bd81deadd5b60`
- 导出时间：`2026-09-18T12:56:41.358Z`
- 在册：39 → 44；holds：5 → 11

## 新进在册（5 件）

| id | 裁决 | note 原文 | 门禁 8 | 来源 run |
|---|---|---|---|---|
| 048_hammer | 放行 | `''` | True | h1b3-20260918T115524Z |
| 065-b_cups | 放行 | `''` | True | h1b3-20260918T115524Z |
| 065-g_cups | 放行 | `''` | True | h1b3-20260918T115524Z |
| 065-h_cups | 放行 | `''` | True | h1b3-20260918T115524Z |
| 065-j_cups | 放行 | `''` | True | h1b3-20260918T115524Z |

## 继续保留（6 件）

| id | 裁决 | note 原文 | 标记 | 原状态 |
|---|---|---|---|---|
| 005_tomato_soup_can | 继续保留 | `'这个等H4铰链那部分再放行'` | HOLD_PENDING_H4 | draft 在册 |
| 050_medium_clamp | 继续保留 | `'这个等H4铰链那部分再放行'` | ARTICULATED_CANDIDATE | draft holds |
| 059_chain | 继续保留 | `'这个等H4铰链那部分再放行'` | ARTICULATED_CANDIDATE | draft holds |
| 070-a_colored_wood_blocks | 继续保留 | `''` | HOLD_PENDING_H4 | draft 在册 |
| 072-a_toy_airplane | 继续保留 | `''` | HOLD_PENDING_H4 | draft 在册 |
| 077_rubiks_cube | 继续保留 | `''` | HOLD_PENDING_H4 | draft 在册 |

## release-001 的 holds（原样沿用，本卡裁决文件未涉及）

| id | reasons |
|---|---|
| 030_fork | FINE_STRUCTURE_FILLED |
| 037-a_scissors | AUDIT_FAIL, ARTICULATED_CANDIDATE |
| 037-b_scissors | AUDIT_FAIL, ARTICULATED_CANDIDATE |
| 037_scissors | AUDIT_FAIL, ARTICULATED_CANDIDATE |
| 038_padlock | AUDIT_FAIL, ARTICULATED_CANDIDATE |

## 对账

- 在册 44 + holds 11 = 55
- 分诊 v3 通道计数：{'ADMITTED_STANDARD': 55, 'QUARANTINE': 24, 'REJECTED': 6}
- `ADMITTED_STANDARD` = 55
- 旧戳核验：308 行，不通过 0 行；逐件全通过 44/44
