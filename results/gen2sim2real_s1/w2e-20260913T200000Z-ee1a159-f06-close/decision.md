# F06 闭合：几何门改为「最差视角 + 跨视角均值」双层判定，在 development 集重标定，冻结为 v2，在 acceptance 集验证一次

日期：2026-09-13。代码基线：main `ee1a159`。
环境：`appearance`（标定）、`openvla-oft`（测试）。脚本：`f06_close.py`（标定与冻结）、`f06_margins.py`（余量表）。

## 结论（TL;DR）

**F06 闭合。** 阈值不再是标定内结果：在与标定划分和验收划分都不相交的 development
集上拟合，冻结成 `gates_geometry_v2.json`，随后在 acceptance 集上验证**一次**：

| 资产 | 正控（acceptance） | 六个单轴 2 mm 位移 | (1,1,1) 2 mm / 5 mm | frozen72 | 旋转 2° |
|---|---|---|---|---|---|
| A01 | **PASS** | **6/6 FAIL** | FAIL / FAIL | FAIL | rot_y FAIL，**rot_x PASS（漏）** |
| A04 | **PASS** | **6/6 FAIL** | FAIL / FAIL | FAIL | 两个都 FAIL |
| A07 | **PASS** | **6/6 FAIL** | FAIL / FAIL | FAIL（见 §5，不可靠） | 两个都 FAIL |

误拒 0/3，2 mm 漏抓 0/18。w2d 时这两个数是 3/3 和（重拟合后）8/18。

两条必须一起读的边界：A07 的 `occlusion_order_agreement_min` 正控余量只有 **+0.0004**，
frozen72 在 A07 上的 FAIL 完全靠这一个阈值；A01 绕 x 轴 2° 旋转以 +0.0031 逃过。见 §5。

## 1. 改了什么

`judge` 对每个门控指标读**两层**阈值（`TIER_KEYS`）：

- **最差视角层**（`<metric>_min` / `_max`，即原来的键）：抓「从某个方向看是错的」。
- **跨视角均值层**（`<metric>_mean_min` / `_mean_max`，新增）：抓「从每个方向看都略错」——
  这正是 w2d 诊断出的 2 mm 位移签名（22/24、23/24、16/24 个视角各退化一点点），
  而 `min` 看不见它。

状态检查（ERROR / CANDIDATE_MISSING / VACUOUS / INCOMPLETE）先于两层，且对两层共用，
因为两层都由同一批可测视角算出。**没有 `_mean_` 键的旧阈值文件判定结果与从前完全相同**
（有测试钉住）。`aggregate` 本来就输出均值，没改。

## 2. 标定规则（在看 acceptance 之前写进脚本）

- **均值层 = 2 mm 需求。** development 集上，正控均值与 (1,1,1)/√3 的 2 mm 位移均值的
  **中点**——与 v1 冻结同一条规则、同一个扰动族，只是套在带信号的统计量上。
  应用于 `silhouette_iou`、`occlusion_order_agreement`，有通孔的资产再加 `hole_alpha_p95`。
- **最差视角层 = 只做粗错检查，不对任何负控拟合。** 最差视角离满分的距离不得超过正控
  自己在 development 集上最差视角的**两倍**：IoU/order 用 `1−2(1−P_min)`，edge 用 `2·P_max`，
  hole 用 `min(1, 2·P_max)`。这是 v1 文件对 `silhouette_edge` 已经在用的约定，现在统一套用。
- `depth_edge` 仍只报告不门控（v1 备注未变）；`silhouette_edge` 无均值层（v1 已记它不分 2 mm）。

冻结的阈值：

| 资产 | IoU min | IoU mean min | order min | order mean min | hole max | hole mean max |
|---|---|---|---|---|---|---|
| A01 | 0.5098 | 0.8832 | 0.8285 | 0.9505 | ∞ | — |
| A04 | 0.7624 | 0.9386 | 0.8929 | 0.9626 | 0.9009 | 0.2723 |
| A07 | 0.7061 | 0.8828 | **0.9910** | 0.9789 | ∞ | — |

## 3. 验证：正控余量

`值 − 阈值`（低于 0 即误拒），两集并列，检验拟合是否迁移：

| 资产 | 集 | IoU min | IoU mean | order min | order mean | hole max | hole mean |
|---|---|---:|---:|---:|---:|---:|---:|
| A01 | dev | +0.245 | +0.011 | +0.086 | +0.033 | | |
| A01 | acc | +0.247 | +0.010 | +0.057 | +0.027 | | |
| A04 | dev | +0.119 | +0.009 | +0.054 | +0.031 | +0.450 | +0.045 |
| A04 | acc | +0.128 | +0.008 | +0.064 | +0.032 | +0.349 | +0.020 |
| A07 | dev | +0.147 | +0.003 | +0.0045 | +0.021 | | |
| A07 | acc | +0.146 | +0.004 | **+0.0004** | +0.021 | | |

dev 与 acc 的余量几乎逐格相同——这是「同难度包络、不同视角」这个划分设计想要看到的。
均值层的余量按构造就小（中点规则下正控与 2 mm 各占一半），A07 的 IoU 均值只有 +0.004，
因为 A07 上 2 mm 只把均值 IoU 拉低 0.0066。

## 4. 验证：每个负控被哪一层抓住

acceptance 集上 18 个单轴 2 mm 位移，各自最紧的那一层：

| 资产 | +x | −x | +y | −y | +z | −z |
|---|---|---|---|---|---|---|
| A01 | order min | order min | **IoU mean** | order min | order min | **IoU mean** |
| A04 | order min | **hole mean** | **hole mean** | **hole mean** | order min | order min |
| A07 | order min | order min | order min | order min | order min | order min |

两层都在干活：**7/18 只有均值层抓得住**（A01 +y、−z；A04 −x、+y、−y 三个位移最差视角层
全部放行）；其余 11 个由 `occlusion_order_agreement` 的**最差视角层**先抓——遮挡序在位移
下从 ~0.99 掉到 ~0.85，是三个指标里对 2 mm 最敏感的，而 w2d 只诊断了 IoU。
这也回答了 w2d 留下的 A04 通孔问题：v1 在更难视角上误拒 A04 是因为 `hole_alpha_p95`
的**最差视角**被中点规则拟到了 0.6152；v2 最差层放宽为粗检查（0.9009），
把 2 mm 的判别交给均值层（0.2723），正控余量 +0.020，三个位移靠它抓。

## 5. 边界（不写就不诚实）

- **A07 `order min` 阈值 0.9910 是「两倍距离」规则的锋利边。** A07 正控在 development 集
  的最差遮挡序是 0.9955，离满分 0.0045，两倍是 0.0090，于是阈值 0.9910；acceptance 正控
  最差 0.9914，余量 **+0.0004**。规则对接近满分的正控退化成「几乎必须满分」。
  后果两条：(a) 视角再难一点 A07 就会误拒；(b) **frozen72 在 A07 上只被这一个阈值抓住**
  （acceptance 上 0.9518，其它子门全过，均值 IoU 甚至比 dense 高：0.9047 对 0.8813），
  所以「A07 的 frozen72 几何不合格」在 v2 下**不算已确立**。v1 抓它靠的是 IoU min 0.865，
  而那个数已被 w2d 证明是噪声。修法是给「两倍距离」加一个绝对下限（如允许距离 ≥ 0.02），
  但那要在**新的**划分上重新拟合和验证，不能看完 acceptance 余量后顺手改——本轮不改。
- **A01 rot_x 2° 逃过**（IoU mean +0.0031），development 集上它被 order min 抓住，acceptance
  上没有。需求是 2 mm 刚体位移，旋转从未进入拟合；记为已知漏抓。
- 三件资产、一个扰动族、两个 24–32 视角的集。阈值是逐资产的；新资产要么重标定，
  要么先证明它落在同一分布里。
- 付费 API：0。

## 6. 产物

- `gates_geometry_v2.json`：阈值、规则文本、两集全部条件的聚合值、逐条件裁决与失败子门、
  输入的 sha256（相机计划、dense GS、frozen72 GS）、门模块 md5。**v1 文件未动**，仍在
  `s4b-*/gates_geometry.json`；远端 `/root/geom_gate/` 两份并存。
- `f06_scores_v2.json`：2 集 × 3 资产 × 12 条件的完整 `aggregate` 输出。
- `f06_margins.json` / `f06_margins.py`：§3–§4 的余量表。
- 测试：`test_appearance_geometry_gate.py` 新增 6 条（均值层抓广泛轻微退化、最差层抓单视角
  灾难、旧阈值文件行为不变、上界指标方向、均值层 NaN 为 ERROR、均值只算可测视角）。
