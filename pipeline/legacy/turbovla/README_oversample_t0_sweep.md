# t0 过采样 + 多 epoch 扫描：怎么选 epoch 数，为什么不是拍脑袋

回答用户两个问题：("epoch 数你要告诉我怎么选出来的"、"为什么不选择全量微调（还是
已经是全量？)")。跟 [`FIX_REPORT.md`](file://~/Desktop/notes/mjwarp_contact_jitter_20260828/newton_regularization/osc_matrix_damping_fix_20260828/FIX_REPORT.md)
§8.2/§9 是同一条证据链的延伸,不重复贴证据,只记这两个问题的结论和文件清单。

## 1. 已经是全量微调吗？

**是——视觉骨干和动作头都是全量微调,不是 LoRA。** 证据（`train.log` 直接读出的
优化器参数组,不是靠 docstring/参数名猜的）：

```
dinov3_decay 5e-06 (85,528,320 参数) | dinov3_no_decay 5e-06 (131,328)
head_decay   5e-06 (20,850,176)      | head_no_decay   5e-06 (80,407)
```

DINOv3 ViT-B/16 骨干（约 85.66M 参数）和动作头（约 20.93M 参数）**全部**在可训练
参数列表里，共 472 个张量。`is_lora=False`（推理配置也确认）。

**唯一冻结的是 BERT 文本编码器本体**（`freeze_text_encoder=True`，`trainer.py:118`
的**默认值**，这次训练没有特意覆盖它——这是 trainer 自己的默认行为,不是这次训练
额外做的选择）。文本编码器的输出投影层（`text_encoder.text_projection.weight/bias`）
仍然可训练。这是刻意的、合理的设计,不是偷懒:LIBERO 的任务语言是一个训练前就
完全已知的封闭小词表,这次要适配的域差是**视觉**（MJWarp 渲染 vs CPU 渲染),不是
语言理解——冻结通用语言骨干、只留投影层学怎么把这个封闭词表路由到已经在学的
动作空间,是恰当的,不需要因为 t0 这一个任务的问题就重新考虑。也和 §7 的测量
一致:策略确实按语言强烈区分 t0/t1（dx 0.057 vs 0.173），说明语言路由本身没坏,
只是 t0 那一路信号比 t1 弱——这更像是"这条路由学得不够牢"（可能来自语料不平衡),
不是"语言编码器本身冻住了、没法学习路由"。

**结论：不需要解冻文本编码器本体来解决 t0 的问题。** 如果以后有独立证据说语言
路由本身是瓶颈,再单独考虑 `--train_text_encoder`,不在这次 sweep 范围内。

## 2. epoch 数怎么选——不是拍出来的,原始选择本身也不是拍出来的（但站不住脚）

### 2.1 原始 2200 步（≈1 epoch）的依据，读到了，但它是借来的

`docs/12`（`域内后训练：TurboVLA`,和 `turbovla_step_2200.pth` 是**同一次训练**——
起点、语料、lr、步数、2×3090、36 分钟全部对得上）§2 写着：

> 步数 | 2200（≈1 epoch，global batch 128） | 「1 epoch 是峰值」由 Flow 线实测

**"1 epoch 是峰值"这个依据来自另一条线（Flow/UNet 流匹配策略）的实测,不是
TurboVLA 自己独立验证过的。** `docs/12 §1.1` 自己也写"对照流匹配线在同一位置是
CPU 四套 −23.4pp、libero_object 五个任务直接归零"——这条线本身后来判负、被放弃了
（`docs/11`）。把一个已经放弃的架构上测出的"峰值在 1 epoch"直接套到 TurboVLA 头上,
没有独立证据支持,值得重新扫。

### 2.2 但这次调查自己的证据里有一个真实的、必须先说清楚的风险

`docs/12 §6bis`（2026-08-10,同一个 2200 步 checkpoint，配对 `spatial.pth` 基线,
CPU 官方协议,50 trials/task）：**这个确切的配方已经让 `libero_10` 整体退了
−6.0pp**（452/500 → 422/500），逐任务：

```
t0 +2  t1 +3  t2 −6  t3 −9  t4 −4  t5 0  t6 +9  t7 +1  t8 −8  t9 −18
```

`t9` 单任务掉了 18 个 episode（−36pp）。`§6bis.1` 的假说（n=4,p≈0.06,**不够定案**）
是退化集中在**两个不同谓词组合**的任务（t2 `on+turnon`、t3 `close+in`、t8
`on+turnon`、t9 `close+in`），而 t0/t1（两个物体但**同一个**谓词 `in` 出现两次)
本身在这次测量里只是小幅**变好**（+2/+3pp,不是本次调查要修的那个"MJWarp 部署侧
选错物体"问题——那个问题在这次 CPU-only 配对测量里根本不出现,是 MJWarp 闭环
执行层面的,见 FIX_REPORT.md §4.9/§6/§7)。

**这意味着：单纯"练更久"不是免费的。** 这个仓库自己已经测过,同一个训练方向练
2200 步就已经让 t9/t3/t8/t2 掉了不少——盲目定一个更大的固定 epoch 数,冒着在没人
盯着的任务上重复这个模式的风险,尤其是这次还叠加了 t0 过采样（会进一步改变语料
里各任务的相对权重,方向未知)。

### 2.3 所以：epoch 数不是选出来的一个数字,是一个扫描上限 + 逐 checkpoint 验收流程

`train_turbovla_oversample_t0_sweep.sh`：
- `--max_steps 6000`（≈2.8 个「名义」corpus pass,语料 273,062 步 / global batch
  128 ≈ 2134 步/pass；这只是**扫描上限**,不是最终答案）。选 6000 而不是更大：
  低 lr（5e-6，官方峰值的 1/10）本身对过拟合有保护,原始 36 分钟单次跑的量级
  乘 2.8 也还在可接受的重跑成本内（约 100 分钟量级),留出足够 checkpoint 做验收
  而不需要一次性押注一个大数字。
- `--save_steps 1000`（沿用原始跑的 checkpoint 间隔,原始跑本身就在 step 1000/2000
  留过 checkpoint,现在多留到 6000,产出 6 个可验收点）。
- `--lr_schedule_steps` 不显式传，让它按 trainer.py 的默认跟着新的 `--max_steps`
  走完整条 cosine 曲线,而不是在 step 2200 就把 lr 降到底、后面 3800 步在一个死
  平坦的 lr 上空转——那样多训的部分就不是一个干净的对照。

`run_oversample_t0_sweep_eval.sh` 对每个 checkpoint：
1. 先只测 t0（CPU-strict, n=10,便宜、不占 GPU、不和训练/四套评测抢卡）。
2. **只有** t0 相对基线（70%,`FIX_REPORT.md` §4.3）变好、且没比上一个 checkpoint
   退步,才追加跑**整个 libero_10 十个任务**（同样 CPU-strict, n=10/task）,逐任务
   对比 `turbovla_step_2200.pth` 的真实基线（70/100/80/80/90/100/100/100/50/50%,
   直接读自 `/root/rlinf_run/cpu_eval_libero_10.json`），标出跌幅 >15pp 的任务。

**最终 epoch 数 = 满足"t0 提升 且 libero_10 没有任何任务明显退步"的最小 step 数**
（최小是因为没有理由多训超过验收通过的那一步——每多留一个 checkpoint 都要花
CPU-strict 时间验收,而 `docs/12 §6bis` 已经证明"继续往后训"本身带风险,不是
越多越好）。如果扫到 6000 步都没有任何 checkpoint 同时满足两条,这本身就是一个
结论（"单靠过采样+同一个训练方向解决不了 t0",需要回去看 §8.2 标注的"未做"项——
抽查这 33 个 t0 episode 本身的画面质量,或采集新 demo),不是把上限当成默认答案
硬吞下去。

## 3. 文件清单

| 文件 | 作用 |
|---|---|
| `pipeline/scripts/turbovla_task_oversample.py` | t0 过采样补丁（运行时 monkeypatch，不改动 vendored `/root/TurboVLA`,理由见模块 docstring，和 `pipeline/scripts/rlinf_metric_fix.py` 同一惯例） |
| `pipeline/scripts/test_turbovla_task_oversample.py` | 13 项测试,已在远端真实环境（`turbovla`+`tensorflow_datasets` 都装了）跑过,全过 |
| `pipeline/rlinf_run/train_turbovla_oversample_t0_sweep.py` | torchrun 入口,装好补丁再转手给原始 `train_mixed.main()` |
| `pipeline/rlinf_run/train_turbovla_oversample_t0_sweep.sh` | 完整训练命令行,逐参数照抄 `turbovla_mjwarp_ft_20260809/train.log` 的原始配方,只改 §2.3 说的那两处 |
| `pipeline/rlinf_run/run_oversample_t0_sweep_eval.sh` | 逐 checkpoint CPU-strict 验收,门槛逻辑见 §2.3 |

## 4. ⚠️ 必读：`--pretrained_init_ckpt` 不加载主干权重，微调必须靠 `ckpt/turbovla_step_0.pth`

2026-08-30 第一次 sweep **整个作废**，因为它根本不是微调——是**从随机初始化
从零训练**，而且全程零报错、零警告、loss 曲线看起来完全正常。

**机制**：`trainer.py` 恢复权重只走
`get_latest_checkpoint(args.checkpoint_dir, args.checkpoint_prefix)`——**只在
`checkpoint_dir` 里面找**。`--pretrained_init_ckpt` 仅用于 feature-enhancer /
text-projection 这三个 preload，而本配方按 `docs/12 §2`（"三个 preload 开关全关"）
把它们全关了，于是这个参数实际上什么都没做。`checkpoint_dir` 为空时，训练器打印

```
no checkpoint resumed, train from current initialization
```

然后若无其事地从零开始训。原始 20260809 那次之所以是对的，是因为它事先把
`spatial.pth` 复制成了 `ckpt/turbovla_step_0.pth`（已核实两个文件 sha256 完全
相同），日志里 `resume from .../turbovla_step_0.pth with mode=model` 就是这么来的
——**这一步从来没写进任何文档，是纯操作员知识**。

**怎么识别**（任一条命中就说明训练无效）：

| 信号 | 从零训练（错） | 正确微调 |
|---|---|---|
| 日志 resume 行 | `no checkpoint resumed` | `resume from ...step_0.pth` + `missing keys: 0` |
| loss 起点 | **0.361** | **0.0709**（原始基线 0.0725） |
| t0 CPU-strict | 0/0/0/10/0/40 %（六个 checkpoint） | 基线 70 % |

**已修**（`train_turbovla_oversample_t0_sweep.sh` 两道防线）：启动前自动
`cp spatial.pth ckpt/turbovla_step_0.pth`，缺失则 `exit 2`；跑完 grep 日志里的
`no checkpoint resumed`，命中则写 `TRAIN_INVALID` 并 `exit 3`，绝不让从零训练的
checkpoint 冒充微调结果去和基线比。

**判据教训**：这次是靠三条独立证据同向才定的性——loss 起点异常、日志 resume 行、
以及**把基线 checkpoint 塞回完全相同的评测命令跑出 7/10=70.0%** 的对照。只看
"六个 checkpoint 成绩都很差"会得出"过采样有害"这个错误结论；只看代码也看不出来，
因为 `--pretrained_init_ckpt` 这个参数名本身就在误导。对应 CLAUDE.md 的
"assert that the effective value equals the requested one" 和"用不含同一个 bug
的工具去验证"。

## 5. 还没做的

**v2（修正后）sweep 已启动**，resume 行与 loss 起点均已核实正确。结果出来后
更新本节与 `FIX_REPORT.md`。
