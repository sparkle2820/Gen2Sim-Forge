# CoACD 已有资产成果收尾（2026-07-27）

## 1. 收尾范围与最终决定

本文件只汇总截至 `2026-07-27` 已经落盘的 CoACD 结果。所有表格和图片均由历史
JSON/CSV/log 直接聚合，没有重新运行 CoACD、补齐失败点、重新计算 Hausdorff，也没有对
散点做拟合、平滑或插值。

从本文件起，本项目自己的 CoACD 参数探索正式结束：

1. 不启动 CoACD sweep，不再为缺失资产或参数补点；
2. 不重算 Hausdorff，不再继续寻找新的 Pareto 点；
3. LIBERO 原始 collision 定义继续作为公开代码和 MJWarp/MuJoCo 共存管线的默认资产；
4. 本轮没有任何候选晋级为公开默认 collision set；
5. 后续若使用简化资产，只接收队友已经完成且带 manifest 的结果，再做独立的管线验收；
   本分支不再参与 CoACD 生成或调参。

## 2. 数据口径

| 数据组 | 覆盖 | CoACD 口径 | 后验质量口径 | 本文件用途 |
|---|---:|---|---|---|
| 完整统一扫描 | `41 × 7 = 287/287` | `real_metric=false`、cap `20`、depth `5`、nodes `40`、iterations `250`、PCA on | 双向 sampled surface Hausdorff，`5k` surface + `5k` vertex/方向 | 41 资产统一表、质量-复杂度图、阈值响应图 |
| 定向/动态实验 | 已有 `452` 条记录 | 各历史候选原参数 | 具备质量记录者为 `20k` surface + `10k` vertex/方向 | CPU `x/40`、Graph、bare 吞吐和质量联合检查 |
| 旧 cap10 扫描 | `39/41` | threshold `0.005`、`real_metric=false` | 不完整 | 只记库存状态，不进入 Hausdorff 曲线 |
| 本机旧 cap20 扫描 | `6/41` | threshold `0.005`、`real_metric=false` | 不完整 | 只记库存状态，不进入 Hausdorff 曲线 |
| 黑碗早期 103 点 | 动态记录完整 | 多参数历史探索 | 旧 `max_concavity` 不能当实际误差 | 只保留动态/吞吐证据；质量看统一扫描，二者不拼成同一 frontier |

必须区分两件事：`real_metric=false` 是生成 CoACD 候选时的参数口径；图中的 Hausdorff 是
生成后独立测得的几何误差。代码后来把默认值改成 `real_metric=true`，但没有产生一套新的
41 资产实测结果，因此本文件不能把现有 287 点改写成 `real_metric=true` 数据。

## 3. 全部 41 资产成果表

以下 41 行是最终合并表；不需要跳转到其他 Markdown 才能查看。

| 资产 | 类别 | 统一覆盖 | hull / faces | 最小实测 Hausdorff | Pareto 点 | 旧 sweep 库存 | 动态门 | 最佳 bare 吞吐 | 视觉证据 | 最终处置 |
|---|---|---:|---:|---:|---:|---|---|---:|---|---|
| `akita_black_bowl` | scanned | 7/7 | 17--20 / 2102--2472 | 5.587 mm @ t=0.1, h=20 | 2 | cap10 success; cap20 success | 103 tested; 81 eligible; max 40/40; speed point 40/40; Graph true | 258,301 (1.249x) | local collision/visual overlay archived | closed; bare gain did not survive frozen end-to-end test |
| `alphabet_soup` | HOPE | 7/7 | 18--20 / 2176--2370 | 13.309 mm @ t=0.07157, h=20 | 2 | cap10 success; cap20 not run | 11 tested; 0 eligible; max 32/40; speed point 32/40; Graph - | - | not checked | closed; dynamic candidates rejected |
| `basin_faucet_base` | scanned | 7/7 | 20--20 / 1962--2090 | 5.631 mm @ t=0.04, h=20 | 1 | cap10 success; cap20 success | not run | - | not checked | closed; static measurements only |
| `basin_faucet_movable` | scanned | 7/7 | 5--19 / 598--2038 | 4.313 mm @ t=0.04, h=19 | 3 | cap10 success; cap20 success | not run | - | not checked | closed; static measurements only |
| `basket` | scanned | 7/7 | 20--20 / 2458--2468 | 15.420 mm @ t=0.12, h=20 | 1 | cap10 success; cap20 success | 11 tested; 0 eligible; max 32/40; speed point 32/40; Graph - | - | not checked | closed; dynamic candidates rejected |
| `bbq_sauce` | HOPE | 7/7 | 1--2 / 124--248 | 3.828 mm @ t=0.07157, h=1 | 4 | cap10 success; cap20 success | not run | - | not checked | closed; static measurements only |
| `black_book` | TurboSquid | 7/7 | 1--17 / 116--1902 | 11.200 mm @ t=0.04, h=17 | 5 | cap10 success; cap20 not run | not run | - | not checked | closed; static measurements only |
| `bowl_drainer` | TurboSquid | 7/7 | 19--20 / 2120--2428 | 12.316 mm @ t=0.04, h=20 | 2 | cap10 success; cap20 not run | not run | - | not checked | closed; static measurements only |
| `butter` | HOPE | 7/7 | 1--2 / 124--246 | 3.441 mm @ t=0.05, h=1 | 6 | cap10 success; cap20 not run | not run | - | not checked | closed; static measurements only |
| `chefmate_8_frypan` | scanned | 7/7 | 10--20 / 1232--2474 | 12.202 mm @ t=0.05, h=20 | 5 | cap10 success; cap20 not run | 10 tested; 4 eligible; max 40/40; speed point 37/40; Graph true | 567,245 (0.896x) | 3 render record(s); visual identity PASS only | closed; experimental candidates archived, none promoted |
| `chocolate_pudding` | HOPE | 7/7 | 1--2 / 124--244 | 5.987 mm @ t=0.05, h=1 | 6 | cap10 success; cap20 not run | not run | - | not checked | closed; static measurements only |
| `cookies` | HOPE | 7/7 | 1--8 / 124--986 | 6.714 mm @ t=0.06, h=1 | 5 | cap10 success; cap20 not run | not run | - | not checked | closed; static measurements only |
| `cream_cheese` | HOPE | 7/7 | 1--3 / 122--372 | 3.641 mm @ t=0.06, h=1 | 5 | cap10 success; cap20 not run | not run | - | not checked | closed; static measurements only |
| `desk_caddy` | TurboSquid | 7/7 | 19--20 / 2164--2294 | 15.610 mm @ t=0.05, h=20 | 2 | cap10 success; cap20 not run | 11 tested; 0 eligible; max 34/40; speed point 34/40; Graph - | - | not checked | closed; dynamic candidates rejected |
| `dining_set_group` | TurboSquid | 7/7 | 2--10 / 248--1222 | 4.733 mm @ t=0.04, h=10 | 7 | cap10 success; cap20 not run | not run | - | not checked | closed; static measurements only |
| `glazed_rim_porcelain_ramekin` | scanned | 7/7 | 9--20 / 1110--2466 | 3.376 mm @ t=0.04, h=20 | 5 | cap10 success; cap20 not run | 11 tested; 11 eligible; max 40/40; speed point 40/40; Graph true | 248,412 (1.205x) | 4 render record(s); visual identity PASS only | closed; experimental candidates archived, none promoted |
| `ketchup` | HOPE | 7/7 | 1--2 / 124--248 | 5.227 mm @ t=0.07157, h=1 | 4 | cap10 success; cap20 not run | not run | - | not checked | closed; static measurements only |
| `macaroni_and_cheese` | HOPE | 7/7 | 1--8 / 122--990 | 11.362 mm @ t=0.06, h=1 | 5 | cap10 success; cap20 not run | not run | - | not checked | closed; static measurements only |
| `milk` | HOPE | 7/7 | 3--16 / 370--1774 | 14.093 mm @ t=0.12, h=3 | 1 | cap10 success; cap20 not run | not run | - | not checked | closed; static measurements only |
| `moka_pot` | TurboSquid | 7/7 | 7--20 / 864--2392 | 28.507 mm @ t=0.085, h=12 | 3 | cap10 success; cap20 not run | not run | - | not checked | closed; static measurements only |
| `new_salad_dressing` | HOPE | 7/7 | 1--2 / 124--248 | 6.374 mm @ t=0.1, h=1 | 2 | cap10 success; cap20 not run | not run | - | not checked | closed; static measurements only |
| `orange_juice` | HOPE | 7/7 | 2--16 / 246--1700 | 9.987 mm @ t=0.1, h=2 | 2 | cap10 success; cap20 not run | not run | - | not checked | closed; static measurements only |
| `plate` | scanned | 7/7 | 4--20 / 490--2372 | 3.939 mm @ t=0.05, h=18 | 4 | cap10 success; cap20 not run | 11 tested; 9 eligible; max 40/40; speed point 40/40; Graph true | 382,537 (1.050x) | 3 render record(s); visual identity PASS only | closed; experimental candidates archived, none promoted |
| `popcorn` | HOPE | 7/7 | 1--2 / 124--248 | 5.679 mm @ t=0.06, h=1 | 5 | cap10 success; cap20 not run | not run | - | not checked | closed; static measurements only |
| `porcelain_mug` | TurboSquid | 7/7 | 20--20 / 2476--2480 | 10.226 mm @ t=0.12, h=20 | 1 | cap10 success; cap20 not run | 3 tested; 3 eligible; max 40/40; speed point 40/40; Graph true | 493,338 (1.160x) | 3 render record(s); visual identity PASS only | closed; experimental candidates archived, none promoted |
| `red_bowl` | scanned | 7/7 | 18--20 / 2232--2476 | 5.297 mm @ t=0.12, h=18 | 1 | cap10 success; cap20 not run | not run | - | not checked | closed; static measurements only |
| `red_coffee_mug` | TurboSquid | 7/7 | 15--20 / 1848--2470 | 5.752 mm @ t=0.07157, h=20 | 3 | cap10 success; cap20 not run | not run | - | not checked | closed; static measurements only |
| `salad_dressing` | HOPE | 7/7 | 1--2 / 124--248 | 6.374 mm @ t=0.1, h=1 | 2 | cap10 success; cap20 not run | not run | - | not checked | closed; static measurements only |
| `simple_rack` | scanned | 7/7 | 3--15 / 326--1820 | 3.926 mm @ t=0.05, h=15 | 3 | cap10 success; cap20 success | not run | - | manual: low thresholds preserve shape; t>=0.10 rejected | closed; keep native primitive collision |
| `tomato_sauce` | HOPE | 7/7 | 19--20 / 2220--2444 | 31.039 mm @ t=0.07157, h=20 | 2 | cap10 not run; cap20 not run | 11 tested; 0 eligible; max 32/40; speed point 32/40; Graph - | - | not checked | closed; dynamic candidates rejected |
| `white_bowl` | scanned | 7/7 | 18--20 / 2232--2476 | 5.284 mm @ t=0.12, h=18 | 1 | cap10 success; cap20 not run | 3 tested; 3 eligible; max 40/40; speed point 40/40; Graph true | 722,086 (1.072x) | 3 render record(s); visual identity PASS only | closed; experimental candidates archived, none promoted |
| `white_storage_box` | TurboSquid | 7/7 | 4--9 / 462--1032 | 7.606 mm @ t=0.04, h=9 | 3 | cap10 success; cap20 not run | not run | - | not checked | closed; static measurements only |
| `white_yellow_mug` | TurboSquid | 7/7 | 17--20 / 2102--2478 | 7.549 mm @ t=0.05, h=20 | 2 | cap10 success; cap20 not run | 11 tested; 3 eligible; max 40/40; speed point 40/40; Graph true | 232,002 (1.116x) | 2 render record(s); visual identity PASS only | closed; experimental candidates archived, none promoted |
| `wine_bottle` | TurboSquid | 7/7 | 1--6 / 124--742 | 8.564 mm @ t=0.05, h=2 | 6 | cap10 success; cap20 not run | 11 tested; 0 eligible; max 0/40; speed point 0/40; Graph - | - | not checked | closed; dynamic candidates rejected |
| `wine_rack` | TurboSquid | 7/7 | 11--20 / 1300--2298 | 12.452 mm @ t=0.06, h=20 | 6 | cap10 success; cap20 not run | not run | - | not checked | closed; static measurements only |
| `wine_rack_stand` | TurboSquid | 7/7 | 2--9 / 238--1042 | 8.354 mm @ t=0.07157, h=3 | 4 | cap10 success; cap20 not run | not run | - | not checked | closed; static measurements only |
| `wooden_cabinet_base` | TurboSquid | 7/7 | 10--20 / 1020--2038 | 6.660 mm @ t=0.04, h=20 | 4 | cap10 success; cap20 not run | not run | - | not checked | closed; static measurements only |
| `wooden_shelf` | TurboSquid | 7/7 | 10--20 / 1062--2038 | 6.582 mm @ t=0.04, h=20 | 3 | cap10 success; cap20 not run | not run | - | not checked | closed; static measurements only |
| `wooden_tray` | TurboSquid | 7/7 | 9--20 / 1032--2284 | 8.292 mm @ t=0.05, h=20 | 6 | cap10 success; cap20 not run | not run | - | not checked | closed; static measurements only |
| `wooden_two_layer_shelf` | TurboSquid | 7/7 | 5--18 / 468--1538 | 7.004 mm @ t=0.04, h=18 | 3 | cap10 success; cap20 not run | not run | - | not checked | closed; static measurements only |
| `yellow_book` | TurboSquid | 7/7 | 1--17 / 104--1704 | 7.456 mm @ t=0.05, h=15 | 3 | cap10 not run; cap20 not run | not run | - | not checked | closed; static measurements only |

## 4. 现有实测点曲线

### 4.1 实际 hull 数—后验几何误差

![41 assets quality-complexity raw points](../results/coacd_41assets/final_aggregate/all_assets_quality_complexity_raw.png)

每个点都是统一扫描中的实际测点；红线只连接同一资产已经实测且被判为 Pareto 的点。
各子图独立缩放，没有拟合或插值。图中不规则是实测结果的一部分，主要来自固定 20-hull
cap 下的饱和、独立启发式 MCTS 和非嵌套分解，不能用人为平滑掩盖。

### 4.2 configured threshold—输出面数

![41 assets threshold response raw points](../results/coacd_41assets/final_aggregate/all_assets_threshold_response_raw.png)

该图只回答固定 cap=20 时阈值变化对应的输出面数，不是实际凹度曲线。大量黄色点表示输出
命中 20 hull cap；在这个平台上，hull 数不变但每个 hull 的顶点分配变化，面数可以上下跳动。

### 4.3 定向候选质量—同任务 bare 吞吐

![dynamic quality throughput](../results/coacd_41assets/final_aggregate/dynamic_candidates_quality_throughput.png)

每个面板使用各自任务的原始 bare MJWarp 吞吐归一化，虚线为 `1.0x`。这些点使用更高密度
的 `20k + 10k` Hausdorff 口径，不能与 287 点的 `5k + 5k` 数值合并成同一数学 frontier。

## 5. 可复核文件与命令

归档根目录：

```text
results/coacd_41assets/final_aggregate/
```

结构化结果：

```text
asset_summary.csv
asset_summary.md
existing_points.csv
existing_points.json
source_manifest.json
duplicate_manifest.csv
README.md
```

只读重建命令：

```bash
python3 \
  "results/coacd_41assets/final_aggregate/build_existing_results.py"
```

完整性复核：

```bash
ROOT="results/coacd_41assets/final_aggregate"
wc -l "$ROOT/asset_summary.csv"      # 1 header + 41 assets
awk -F, 'NR>1 {n[$1]++} END {for (k in n) print k, n[k]}' "$ROOT/existing_points.csv" | sort
jq '{source_file_count, source_bytes, methodologies}' "$ROOT/source_manifest.json"
sha256sum "$ROOT"/*.png "$ROOT"/asset_summary.csv "$ROOT"/existing_points.csv
```

聚合脚本没有 CoACD import，也没有 subprocess 调用；可用以下命令检查：

```bash
rg -n 'import coacd|subprocess|os\.system|Popen' "$ROOT/build_existing_results.py"
```

## 6. 重复文件处理

最终归档中检测到 `181` 组字节完全相同的文件、`197` 个重复路径，主要来自白碗不同历史
阶段的相同 JSON。为保留历史路径和引用，同时避免重复占用空间，这些文件只在新建的最终
归档副本内合并为硬链接，约节省 `432 KiB`；没有删除任何候选网格、失败记录、唯一测点或
原始探索目录。具体对应关系见 `duplicate_manifest.csv`。

## 7. 最终结论

现有结果足以说明 CoACD 在少数单资产 bare MJWarp 基准上可能带来收益，但收益不普遍，
而且黑碗已经证明 bare 加速不必然转化为完整 Flow+MJWarp frozen 管线加速。继续调参的边际
价值不足以覆盖交付风险，因此本分支到此冻结。后续工作回到中心目标：验证和完善 MuJoCo
负责权威语义、MJWarp 负责 GPU 并行 rollout 的共存管线，并在需要简化资产时直接采用队友
已经完成、可复现的结果做独立验收。

## 8. 管线集成记录合并内容（原 47.11）

CoACD 分支现按已有实测结果正式收尾，47.10 中继续补 sweep、重算 Hausdorff、寻找新
Pareto 点和恢复剩余 CoACD qualifier 的计划不再执行。LIBERO 原始 collision 继续作为
公开代码和 MuJoCo/MJWarp 共存管线的默认资产；本轮没有候选晋级公开默认 collision set。
后续若需要简化资产，直接接收队友已经完成且带 manifest 的结果，再独立通过共存管线门，
本分支不再生成或调参。

最终归档只读取已有 JSON/CSV/log，没有启动 CoACD、补点、拟合、平滑、插值或重新计算
Hausdorff。统一底座为 `41 x 7 = 287/287` 点，固定 `real_metric=false`、cap `20` 和
`5k surface + 5k vertex/方向` 后验双向 Hausdorff；定向动态记录使用单列的
`20k surface + 10k vertex/方向` 口径，两者没有混成同一 frontier。停在 `39/41` 的旧
cap10 与 `6/41` 的本机旧 cap20 只作为库存行保留，不进入质量曲线。

完整逐资产表、原始测点、三张最终图和来源哈希位于：

```text
docs/41个资产成果表.md
docs/CoACD_41资产成果_完整归档_20260727.zip
docs/CoACD已有资产成果收尾_20260727.md
results/coacd_41assets/final_aggregate/asset_summary.md
results/coacd_41assets/final_aggregate/asset_summary.csv
results/coacd_41assets/final_aggregate/existing_points.csv
results/coacd_41assets/final_aggregate/source_manifest.json
results/coacd_41assets/final_aggregate/all_assets_quality_complexity_raw.png
results/coacd_41assets/final_aggregate/all_assets_threshold_response_raw.png
results/coacd_41assets/final_aggregate/dynamic_candidates_quality_throughput.png
```

最终动态结论为：plate `1.050x`、ramekin `1.205x`、white-yellow mug `1.116x`、
porcelain mug `1.160x`、white bowl `1.072x` 只保留实验记录；chefmate frypan 为
`0.896x`，实际变慢；basket/alphabet soup/tomato sauce/desk caddy/wine bottle 没有通过
动态门。黑碗 bare 中位数虽为 `1.249x`，但完整 frozen 端到端只有约 `1.019x`，仍不晋级。
不同任务的吞吐绝对值不可跨行比较。

新归档内 `197` 个字节级重复路径已合并为硬链接，历史路径全部保留，约节省 `432 KiB`；
没有删除候选网格、失败记录、唯一测点或任何原始探索目录。后续工作回到中心目标：MuJoCo
负责权威语义，MJWarp 负责 GPU 并行 rollout，Flow Matching/RL 只用于验证这条可泛化共存
管线，不再把 CoACD 参数探索扩成新的主线。
