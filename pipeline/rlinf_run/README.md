# RLinf 训练台（在线 RL 后训练）

RLinf 的 checkout **保持原样不改**，我们的东西全在这个目录里，随时可整目录删掉。
上游只被两处运行时猴补丁碰到，都在 `sitecustomize.py` 里、都随进程消亡。

| 文件 | 作用 |
|---|---|
| `train_turbovla.py` | 薄入口：先注册 TurboVLA，再走 RLinf 自己的 `main`，只换 hydra 的 config 目录 |
| `sitecustomize.py` | **在每个 Python 进程里**注册模型和环境 —— 包括 Ray 起的 worker |
| `run_mjwarp.sh` | 带硬检查的启动脚本 |
| `kl_probe.py` | 可选诊断，`RLINF_KL_PROBE=1` 开、默认关 |
| `config/` | tiny 配置，只为把训练循环转起来，**不是为了出成绩** |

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

## 路径

里面的 `/root/...` 是运行机器上的绝对路径，**不可移植**。换机器要改
`RLINF_RUN_DIR` / `EMBODIED_PATH` / `PYTHONPATH` 和 config 里的权重路径。

## 当前状态

训练循环跑通：`rc=0`、`num_trajectories=4`、`episode_len=24.0`。

⚠️ **但没有在学任何东西**，而且是可测的、不是猜的：

```
advantages_min = advantages_mean = advantages_max = 0.0000
actor/grad_norm = 0.0000        actor/policy_loss = 0.0000
```

链条：`max_episode_steps: 24`（我们自己的契约里 LIBERO 上限是 220 步，24 步 @20Hz
只有 1.2 秒）→ success 从不触发 → reward 处处为 0 → GRPO 组内回报相同 →
`(0−0)/(0+1e-6) = 0` → 梯度为零。

📌 第 3 步不只是 tiny 配置的问题：**GRPO 的优势是组内比较，组内奖励相同时优势恒为 0，
哪怕奖励不是零**。SFT 策略在 libero_spatial 上约 90%，零梯度组占比 `p^g+(1−p)^g`：
`group_size=2` 时 **82%**、8 时 43%、16 时 19%。**要真训，group_size 得往上抬。**
