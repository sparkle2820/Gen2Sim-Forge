# GPU 侧奖励：覆盖率与保真度

在线 RL 每个 env step 都要奖励。若奖励只能由 LIBERO 的 CPU `_check_success` 给出，
CPU 判定会卡住 384 路 GPU rollout，MJWarp 的吞吐优势正好被吃掉。所以奖励必须能
完全在 MJWarp 的批量状态上算出来 —— 而且必须**算得和打分器一样**。

完整叙述见 `docs/11 §4.2`（问题）与 `§4.3`（三项实现与验收）。

| | 改之前 | 改之后 |
|---|---:|---:|
| 覆盖（40 任务） | 13/40 = 32.5% | **40/40 = 100%** |
| 与 `_check_success` 一致率（4163 帧） | 0.9832 | **1.0000** |
| 误报 FP | 58 | **0** |
| 漏报 FN | 7 | **0** |

## 文件

| 文件 | 内容 |
|---|---|
| `pred_coverage.json` | 改之前的逐任务覆盖（13/40），`libero_object` 0/10 |
| `pred_coverage_after.json` | 改之后（40/40） |
| `agreement_before_fix.{txt,json}` | 首轮混淆矩阵：`in`/`open`/`turnon` 已精确，全部分歧在 `on` |
| `agreement_after_fix.{txt,json}` | 修复后：40 个任务全部 1.0000（4163 帧演示回放） |
| `agreement_offmanifold_stress.{txt,json}` | **分布外**：8000 个扰动状态（悬空/翻倒/穿透），1.0000 |
| `agreement_offmanifold_random.{txt,json}` | 随机动作 rollout 4800 样本，1.0000 —— ⚠️ **TP=0，信息量最低** |

## 首轮抓到的两个缺陷

1. **58 个误报**：接触判定根本没做（LIBERO 的 `on` 是 `... and check_contact(...)`）。
2. **7 个漏报**：代码里有个 `dz <= 0.02` 上界，**LIBERO 没有这个条件**。
   `libero_goal` t6「把奶油奶酪放进碗里」因此 **6 次成功全部漏报（TP=0）** ——
   奶酪在碗里，中心比碗体原点高 40.2mm。

> 📌 一个谓词可以在 40/40 上"支持"、同时在其中 1 个上是**错的谓词**，
> 而任何自洽的单测都发现不了。两类错误代价不对称：误报是奖励能被刷，
> **漏报是那个任务根本学不会**。

## 复跑

```bash
python pipeline/scripts/measure_gpu_reward_coverage.py
python pipeline/scripts/check_reward_agreement.py --demos 3 --stride 5 -v
python pipeline/scripts/check_reward_agreement.py --mode backend \
       --suites libero_goal --task_id 6           # 需要 GPU
pytest pipeline/scripts/test_warp_region_predicates.py
```

## 三种状态分布

| 来源 | 样本 | 正样本 | 一致率 |
|---|---:|---:|---:|
| 官方演示回放（专家流形） | 4,163 | 有 | **1.0000** |
| 扰动到演示从不经过的位形 | 8,000 | 充足（单任务最多 77/200） | **1.0000** |
| 随机动作 rollout | 4,800 | **0** | 1.0000 |

⚠️ **随机动作那一行不要当成第三个独立证据**：随机动作从不成功，它只走到
「两边都说失败」那一角，**对漏报一无所知**。
📌 **一个只有单一结局的样本集，一致率 1.0000 是平凡的** —— 报的时候必须把正样本数一起报。
