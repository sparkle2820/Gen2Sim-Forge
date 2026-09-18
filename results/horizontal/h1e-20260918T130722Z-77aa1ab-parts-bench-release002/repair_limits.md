# D1 数值凸修复被拒诊断（H1e）

只读日志与产物；**未改限值、未重跑 CoACD、未改任何产物**。
原始 JSON 由 `repair_limits.py` 从日志正则解析（不手抄）。

- 被拒次数：4
- 日志来源：/root/cwmj-horizontal/results/horizontal/h1b2-20260916T160041Z-033ec27-ycb-full-triage/logs/ingest/065-a_cups.log, /root/cwmj-horizontal/results/horizontal/h1b2-20260916T160041Z-033ec27-ycb-full-triage/logs/ingest/065-d_cups.log, /root/cwmj-horizontal/results/horizontal/h1b2-20260916T160041Z-033ec27-ycb-full-triage/logs/ingest/065-i_cups.log, /root/cwmj-horizontal/results/horizontal/h1b2-20260916T160041Z-033ec27-ycb-full-triage/logs/ingest/073-f_lego_duplo.log

## 逐次被拒（限值 0.005 下的实测值）

| 资产 | 被拒片 | scale (m) | raw_vertices | rel_volume_gap / 限 | rel_area_gap / 限 | surface_gap_over_scale / 限 | surface_gap (mm) | 违反项 |
|---|---|---:|---:|---|---|---|---:|---|
| 065-a_cups | part_007.obj | 0.028427 | 501 | 1.696e-11 / 1e-06 | 1.088e-12 / 1e-04 | 0.011072 / 0.005 | 0.3148 | surface_gap_over_scale |
| 065-d_cups | part_030.obj | 0.028257 | 222 | 1.289e-10 / 1e-06 | 1.468e-12 / 1e-04 | 0.011695 / 0.005 | 0.3305 | surface_gap_over_scale |
| 065-i_cups | part_022.obj | 0.023391 | 306 | 1.393e-10 / 1e-06 | 3.095e-13 / 1e-04 | 0.010790 / 0.005 | 0.2524 | surface_gap_over_scale |
| 073-f_lego_duplo | part_022.obj | 0.013844 | 270 | 2.136e-11 / 1e-06 | 9.071e-13 / 1e-04 | 0.015795 / 0.005 | 0.2187 | surface_gap_over_scale |

## 放宽 `surface_gap_over_scale` 的反事实（其余限值不动）

| 新限值 | 由拒转受 | 放宽后最坏 surface_gap (mm) | 件 |
|---|---:|---:|---|
| 0.005（现状） | 0 | — | — |
| 0.01 | 0 | 0.0000 | — |
| 0.02 | 4 | 0.3305 | 065-a_cups, 065-d_cups, 065-i_cups, 073-f_lego_duplo |

## 被拒片尺寸 vs 该资产全部分片尺寸（D-H2 用）

| 资产 | 被拒片 scale (m) | 该资产分片 mean (m) | median (m) | scale/mean | 分位 | 分片数 |
|---|---:|---:|---:|---:|---:|---:|
| 065-a_cups | 0.028427 | 0.027824 | 0.023245 | 1.022 | 61.9% | 42 |
| 065-d_cups | 0.028257 | 0.033683 | 0.031151 | 0.839 | 45.2% | 42 |
| 065-i_cups | 0.023391 | 0.044638 | 0.041437 | 0.524 | 4.8% | 42 |
| 073-f_lego_duplo | 0.013844 | 0.021852 | 0.017784 | 0.634 | 38.1% | 42 |

## 逐条判定

- D-H1（被拒片的 surface_gap_over_scale 全在 0.005–0.02）：成立（实测区间 0.010790 – 0.015795）
- D-H2（被拒片 scale 明显小于该资产平均片尺寸，判据 scale/mean < 0.75）：不成立（scale/mean = 1.022, 0.839, 0.524, 0.634）
  - 若改看中位数：scale/median = 1.223, 0.907, 0.564, 0.778（中位数判据 scale/median < 0.75 的结论：同样不成立）
  - 说明：4 件里被拒片的尺寸并不系统偏小（065-a_cups 的被拒片甚至高于该资产平均片尺寸），在该资产分片中的分位分别为 61.9%, 45.2%, 4.8%, 38.1%。
