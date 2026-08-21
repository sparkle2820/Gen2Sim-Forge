# RLinf 训练台（在线 RL 后训练）

RLinf 的 checkout **保持原样不改**，我们的东西全在这个目录里，随时可整目录删掉。
上游只被两处运行时猴补丁碰到，都在 `sitecustomize.py` 里、都随进程消亡。

| 文件 | 作用 |
|---|---|
| `train_turbovla.py` | 薄入口：先注册 TurboVLA，再走 RLinf 自己的 `main`，只换 hydra 的 config 目录 |
| `sitecustomize.py` | **在每个 Python 进程里**注册模型和环境 —— 包括 Ray 起的 worker |
| `run_mjwarp.sh` | tiny/GRPO 的启动脚本，带硬检查 |
| `run_residual.sh` | 残差 PPO 的启动脚本；另外**显式裁决 COMPLETED / STOPPED_EARLY** |
| `kl_probe.py` | 可选诊断，`RLINF_KL_PROBE=1` 开、默认关 |
| （`scripts/rlinf_metric_fix.py`） | **默认开**：修正 `approx_kl`/`clip_fraction` 的归一化 |
| `config/*_tiny.yaml` | GRPO 冒烟配置，只为把循环转起来，**不是为了出成绩** |
| `config/*_residual.yaml` | 路线 §4 第一步：冻结 VLA + 残差 actor + twin critic + GAE PPO |

## 为什么注册必须走 `sitecustomize`

`register_model` 写的是**进程内**的 `_MODEL_REGISTRY`。在 driver 里注册，Ray 的
worker 是独立进程、各自重新 import rlinf，注册表是空的 —— `get_model` 返回 `None`，
报出来是 `AttributeError: 'NoneType' object has no attribute 'eval'`，离真正的原因
隔着好几层。RLinf 没有暴露 ray 的 `worker_process_setup_hook`，而 `sitecustomize`
是 CPython 启动时自动导入的，只要在 `PYTHONPATH` 上就对所有子进程生效。

环境同理，但多一条：RLinf **没有**环境注册表，`SupportedEnvType` 是硬编码的 Enum。
所以我们复用 `env_type: libero`、只换解析出来的类。新造一个 env_type 会在
`action_utils.prepare_actions` 里 `SupportedEnvType(env_type)` 直接抛异常，
而且会跳过 `prepare_actions_for_libero` 的逐模型夹爪约定。

## 为什么启动要用脚本而不是命令行

三条失败**都是静默的**，脚本把它们变成非零退出码：

| 退出码 | 条件 | 不检查的话 |
|---|---|---|
| 5 | `sitecustomize` 注册失败 | 报成 `'NoneType' has no attribute 'eval'` |
| 6 | 日志里出现 `OffScreenRenderEnv`/`SubprocVectorEnv` | **回落到 RLinf 自带的 CPU LIBERO**，跑得完、结果全对，只是量的不是我们的东西 |
| 7 | 日志里没有 `mujoco_warp` | 同上 |

📌 还有一条更贵的理由：**只活在 shell history 里的调用没法和下一次做 diff**。
种子本底那次实验白跑 7 小时，就是因为从 `domain_ft.sh` 抄 torchrun 命令时漏了
`cp -n spatial.pth $OUT/ckpt/turbovla_step_0.pth` 这一行 —— 于是从随机初始化开训，
loss 照样从 0.346 降到 0.121、checkpoint 完全有效，**7 小时后 0/500 才暴露**。

## 指标：卡 `actor/approx_kl_norm`，不是 `actor/approx_kl`

⚠️ `_norm` **不是**「逐元素」。它修的是归一化不匹配，改不了 RLinf 上游
已经做掉的聚合：`logprob_type: chunk_level` 下 log-prob 到手就是每序列一个
标量，已对 `num_chunks × action_dim`（这里 84）求和。要逐元素请除以
`actor/metric_width`。键最初就叫 `_elem`，那个名字本身是个谎。

上游把「广播后张量的求和」除以「未广播的 mask 计数」，在
`logprob_type` 与 `reward_type` **不对齐**时放大 84 倍（12 chunk × 7 动作维）。

⚠️ **残差配置里这个放大不发生**，实测证实：`turbovla_ppo_libero_residual.yaml`
两者都是 `chunk_level` → mask 与 ratio 形状一致 → 无广播。
真实跑的 tfevents 里 `actor/metric_inflation = 1`、`actor/metric_width = 84`，
`approx_kl` 与 `approx_kl_norm` 数值相同。
**这不是修正没生效，是这个配置下没有需要修正的东西**（配置注释早写着，见 #1471）。
tiny 配置用 `logprob_type: token_level`，那里才会放大。

`rlinf_metric_fix.py` 默认加载，**保留**上游原值、另发一组正确尺度的：

| 键 | 含义 |
|---|---|
| `actor/approx_kl` | 上游原值，未改 —— 留着好和上游日志对得上 |
| **`actor/approx_kl_norm`** | 已修正归一化不匹配 ← **判据卡这个** |
| `actor/metric_width` | log-prob 已被求和过的元素数（chunk_level 下 = 84） |
| `actor/clip_fraction_norm` | 真实比例，在 [0,1] 内 |
| `actor/metric_inflation` | 因子本身，每跑都记进日志 |

⚠️ 即使在正确尺度上，`approx_kl` 也是 **k1 估计量 `-mean(log_ratio)`，有符号**，
会在 0 附近正负抖动。**单步的值没有意义**，这是估计量的性质不是 bug。

## 路径

里面的 `/root/...` 是运行机器上的绝对路径，**不可移植**。换机器要改
`RLINF_RUN_DIR` / `EMBODIED_PATH` / `PYTHONPATH` 和 config 里的权重路径。

## 当前状态（2026-08-15）

**残差 PPO 基线跑满**：`COMPLETED steps=40/40`，32 env × cap 528，四个 libero_10
任务 [2,3,8,9]。确定性成功率 **15/16**，与已验证的批策略一致。

**未观察到可测量的学习**：

```
n=40 步 × 32 env = 1280 episode      全程均值 0.514
前半 0.495   后半 0.533   差 +0.038 ≈ 1.36σ      不显著
逐元素 KL ≈ 0.010（approx_kl_norm 0.8~1.0 ÷ metric_width 84）
```

这个 null **是可解读的**，之前那个不是：四个任务都可完成、基线约 51% 有真实空间、
KL 在健康量程、1280 条 episode。

📌 **但那四个"有空间"的任务，恰恰就是 MJWarp 渲染坏掉的四个**（见
`scripts/diagnose_render_gap.py`：含 `mjLIGHT_DIRECTIONAL` 的场景 MAE 45–50，
其余 5–7）。**它们有空间正是因为渲染坏了**，而有界的动作残差补不了感知。
→ 先修视觉域，再做 RL；顺序反了。

## 两条曾经让我误判的教训

- **`max_steps` 才是训练步预算**，`max_epochs` 在它之下不起作用。tiny 里的
  `max_steps: 2` 被原样继承，跑 2 步 `rc=0` 正常退出 —— 和「崩了」外在完全一样。
  `run_residual.sh` 现在会显式裁决 `COMPLETED` / `STOPPED_EARLY`。
- **判活不要用 `pgrep -f`**，它会匹配到发出该命令的 shell 自己。看日志增长 + GPU。
