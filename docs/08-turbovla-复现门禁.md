# 08 · TurboVLA 复现门禁

> 2026-08-07。用 TurboVLA **自己的权重、自己的评估协议**跑完 LIBERO 四套，
> 判断这个参照物是否可信 —— 它发布时只有 6 天、无任何第三方复现，
> 所以接入的第一步是先验证它本身，复现不了就不往下走。

原始产物在 `results/turbovla_gate/`（四份 json + 驱动日志）。

---

## 1. 结论：通过

**四套均值 94.75%，官方声称 97.7%，差 −2.95pp。**

| 套件 | 成功 | 成功率 | 最差任务 |
|---|---:|---:|---|
| `libero_object` | 491/500 | **98.2%** | task3 92.0% |
| `libero_goal` | 484/500 | **96.8%** | task3 92.0% |
| `libero_10` | 466/500 | **93.2%** | **task0 64.0%** |
| `libero_spatial` | 454/500 | **90.8%** | **task5 20.0%** |
| **均值** | | **94.75%** | |

object 与 goal 几乎精确落在声称水平上 —— **模型、权重、评估协议都是真的**，
2.95pp 的差距不足以否定参照物。

### 协议

严格照 `experiments/libero/README.md`，未做任何改动：

```
50 trials/task · chunk 12 · num_open_loop_steps 12 · seed 7 · precision bf16
```

四个 checkpoint 均对官方 `CHECKSUMS.sha256` 逐一校验通过。
结构验证：`strict load 672 tensors`，无缺失/多余键
——这同时证明 **DINOv3 参数全部来自 TurboVLA 的 checkpoint**，
从 Meta 仓库加载的那份只提供架构骨架，随即被完全覆盖。

---

## 2. 缺口的结构：两个塌陷任务，其余均匀

| | 异常任务 | 其余任务 |
|---|---|---|
| `libero_spatial` | task5 **20.0%** | 94–100% |
| `libero_10` | task0 **64.0%**（task6 86%） | 86–100% |
| `libero_object` / `libero_goal` | 无（最低 92%） | — |

⚠️ **「逐套去掉最差任务」得到 97.83%，与 97.7% 惊人接近 —— 但这个数不能这么用。**
删掉每组最差成员是**有偏统计**，对任何一组数字都会抬高结果。
它只说明**缺口集中在少数任务**，**不能推断官方也这么算**。

### 2.1 spatial task5 —— 机理已查实

任务：`pick up the black bowl on the ramekin and place it on the plate`

零动作静置 2 秒（40 步），5 个初始状态**完全一致**：

| | 沉降前 | 沉降后 |
|---|---|---|
| 碗相对 ramekin 的**水平**偏移 | 0.0 mm（正上方） | **37.1 mm** |
| 碗相对 ramekin 的**竖直**高度 | +110.0 mm（悬空） | +41.1 mm |
| ramekin 尺寸 | 半径 **23.0 mm** / 半高 44.4 mm | |

**水平 37.1 mm > 半径 23.0 mm ⇒ 碗已不在 ramekin 上方，滑到了桌面。**
场景里两个黑碗都在桌上，指令中的「on the ramekin」失去区分力
——**任务前提在策略动作之前就被物理沉降破坏了**。

⚫ **未证实**：这是否为我们这份 LIBERO 特有。所有 LIBERO 评估都做
`set_init_state` + 沉降，若是通用行为，官方数字也同样受影响。
**他们只公布四套均值，没有分套/逐任务数据，无法直接对照。**

### 2.2 libero_10 task0 —— 未查

任务：`put both the alphabet soup and the tomato sauce in the basket`

双物体长程任务，64% 也**可能就是真实难度**。没有做 task5 那样的隔离实验，
**不要假设它也是初始状态问题**。

---

## 3. 一个我自己的过度解读（记下来）

libero_10 跑到第 33 个 episode 时累计 20/33 = 60.6%，我据此写下
「若最终落在 60% 附近，四套均值约 86.5%，那就不是接近复现了」。

**那 33 个 episode 全部落在 task0 —— 也就是这套里唯一的异常任务。**
后续九个任务把它拉回 93.2%。

📌 与 §2 的方法学同源：**任务顺序不是随机的，前 N 个 episode 也不是随机样本。**
在逐任务边界之前做外推，等于拿一个任务的难度去代表整套。

---

## 4. 对基模选型的意义

**参照物可信 ⇒ M4 的「先验证参照物」这一关通过，后续接入工作解锁。**

但要分清三件事，混在一起会得出错误结论：

| 问题 | 状态 |
|---|---|
| TurboVLA 在 **CPU LIBERO** 上是不是真有那个水平 | ✅ 本文，94.75% |
| TurboVLA 接进**我们的批量 harness** 是否可行 | ✅ 见 `docs/07`（适配器 + 推理成本） |
| TurboVLA 在 **MJWarp 观测**下成功率如何 | ⚫ **完全未测** |

第三条尤其要小心：`docs/04 §6.3` 记录的 `50.5% vs 86%` 域差**至今未归因**，
**不能假设 CPU LIBERO 的成功率会平移到 MJWarp 观测上**。

---

## 5. 未验证 / 待办

- ⚫ **libero_10 task0 的机理未查**（§2.2）
- ⚫ **spatial task5 是否为我们这份 LIBERO 特有，无法证伪**（§2.1）——
  官方未公布分套数据
- ⚫ 单次评估，未做重复。LIBERO 评估本身有初始状态随机性，
  但本轮固定 `seed 7`，重复跑的方差未测
- ⚫ 只用了官方 release 的 checkpoint，未自己训练过

---

## 6. 复现

```bash
# 权重（含官方 CHECKSUMS 校验）与环境准备见 pipeline/scripts/ 下的驱动脚本
SUITE=libero_spatial DEV=0 bash run_gate.sh
SUITE=libero_object  DEV=0 bash run_gate.sh
SUITE=libero_goal    DEV=0 bash run_gate.sh
SUITE=libero_10      DEV=0 bash run_gate.sh
```

⚠️ **checkpoint 文件名不能从套件名推导** —— `libero_10` 对应的是
`long.pth` 而不是 `10.pth`。四个套件里三个能靠去前缀对上，
所以这个 bug 会让前三套跑通、在最后一套才炸（见 `docs/07 §5`）。
驱动脚本已改为显式 `case` 映射。
