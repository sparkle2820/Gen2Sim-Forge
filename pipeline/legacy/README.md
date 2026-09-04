# legacy/ — 已停用的线路，保留是为了证据链

这里的代码**不再是主线，也不再维护**。保留而不删除，是因为 `docs/` 下大量结论
带着指向这些文件的 file-precise 链接；删掉它们会让那些结论变成无法核查的断言，
而 `CLAUDE.md` 对撤回结论的要求是「就地划掉并说明，不是删除」。

同样的道理适用于代码：一条被放弃的路线，它**为什么**被放弃本身就是结论。

## turbovla/

TurboVLA 策略线路（DINOv3 + BERT + L1 动作头）。2026-09-04 停用，转回 OpenVLA-OFT。

判据是同一条管线上的直接对照，`libero_10/t0`，n=20，`warp/warp/*`：

| checkpoint | t0 |
|---|---:|
| TurboVLA 官方 `long.pth` | 0/10 |
| TurboVLA 域内微调 `step_2200` | 3/20 |
| TurboVLA + t0 过采样 `v2/step_2000` | 7/20 |
| **OpenVLA-OFT 官方** | **13/20** |

同一个环境、同一批初始状态，架构完全不同的 OpenVLA-OFT 高出一个量级。
过采样那条线（`turbovla_task_oversample.py` 及其 sweep）确实把 t0 的
`cpu/cpu/cpu` 成绩从 70% 抬到 80–100%，但抬不动 warp 侧的部署差距。

主线接替者：`pipeline/policies/openvla_oft_policy.py`。

### turbovla/probes/

三个把 `turbovla_step_2200.pth` 写死的探针。它们放在这里而不是
`experiments/preflight/`，是因为 preflight 意味着「跑之前先过一遍」，而它们已经
不可能对主线策略跑起来。**但它们产出的结论仍然有效并被主线引用**：

| 探针 | 产出 |
|---|---|
| `jitter_probe.py` | 抓取瞬间的抖动 → `env/mjwarp_newton_pivot_floor.py`（主线） |
| `swap_render_probe.py` | robosuite `_get_observations()` 返回缓存 → `env/test_cpu_observations_are_not_stale.py`（主线） |
| `render_ab.py` | 逐任务 render MAE 与成功数 r=+0.923，推翻了 `docs/09` 的域差方向 |

换成 OpenVLA-OFT 只需改三行（`build_from_cfg` 那一处），技术本身没有过时。

## rlinf/

RLinf 在线 RL 集成，以及**由 RLinf 驱动的套件评测链路**
（`rlinf_suite_frozen_eval.py`、`run_suite_eval.sh`、`build_four_suite_table.py`
及其配置）。在线 RL 的暂停见 `docs/11`；评测链路移出主线的理由不同——
按 `CONTEXT.md` 现行规则，**benchmark 的分数由它自己的原生引擎产出**
（LIBERO → `cpu/cpu/cpu`），RLinf 驱动的 warp 侧套件成绩是基础设施诊断，
不是 benchmark 分数，因此不该占据主线评测入口的位置。

⚠️ 这里产出的历史数字（四套表等）**仍然有效可引用**，但必须标明它们是
`warp/warp/warp` 口径。

`mjwarp_libero_env.py` 本体**没有**移到这里——它是 MJWarp LIBERO 环境，对 RLinf
的依赖只是文件末尾一个可选的注册函数。它留在 `pipeline/env/`。

## flow/

流匹配（Flow / UNet 速度场）策略线路，以及围绕它的 co-adaptation 扫描与
UNet surgery 工具。`docs/09 §6.6` 记录其结局：MJWarp 侧 +44pp、CPU 四套 −23.4pp、
`libero_object` 五个任务直接归零，**判负**。

注意两个**名字里带 flow 但不属于这条线路**的模块，它们在主线：
- `pipeline/env/warp_flow_observation.py` —— MJWarp 观测/渲染核心（着色顺序修复所在）
- `pipeline/eval/flow_mjwarp_frozen_eval.py` —— 被主线 8 处引用的评测器

## 这里的路径是冻结的

`legacy/` 下的脚本仍然写着 `/root/openvla-oft/scripts`、`/root/rlinf_run` 这些
**退役当时的远端布局**，共 24 个文件。没有跟着 2026-09-04 的重命名一起改，是
故意的：它们不会再跑，而字面量记录的是这些成绩当初实际从哪个目录产出的。改成
今天的路径会让它们看起来还能跑，且让「这个数字是在什么布局下测的」变得不可考。

主线入口（`experiments/`）不同——那 5 个文件已改为经 `_modpath.setup_remote()`
解析 `$PIPELINE_ROOT`，重命名只需改一处。
