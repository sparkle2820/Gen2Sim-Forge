# Embodied Sim Pipeline

A MuJoCo-authoritative, MJWarp-parallel pipeline for LIBERO manipulation: assets are
physicalised and gated, rollouts run batched on GPU, and MuJoCo remains the judge.

Every term below is here because using it loosely already cost time. Where a word
covers several distinct things, the distinct things get distinct names and the bare
word goes under `_Avoid_`.

## Language

### Domains and the gap between them

**视觉域 (visual domain)**:
Which renderer produced an image — MJWarp's raycaster or MuJoCo's rasterizer. The
only axis on which MJWarp-domain training data differs from the official data.
_Avoid_: 域, domain (unqualified) — the bare word has been read as "physics domain"
and led to a retracted claim that MJWarp physics was in the training corpus.

**域内后训练 (in-domain post-training)**:
Imitation learning on the official expert demonstrations with **only the images
replaced** by MJWarp renders. Actions come from the demo HDF5 and proprio from CPU
MuJoCo, both unchanged.
_Avoid_: 域内训练, MJWarp 训练 — both suggest the physics differs too. It does not.

**归因梯子 (attribution ladder)**:
The L0–L4 sequence that swaps one component at a time between the official CPU
evaluation and the MJWarp one, so a success-rate drop can be charged to a specific
component rather than to "the domain".
_Avoid_: 消融, ablation — those name the technique, not this specific ladder.

**渲染差 (render gap)**:
Mean absolute error between the MJWarp and CPU MuJoCo renders of the **same state**.
Per task, not per suite: it is bimodal across LIBERO, not a uniform offset.
_Avoid_: 域差 — that word has been used for the render gap, for the success-rate
drop it causes, and for the two combined.

### Success rates — three different measurements

Never write 成功率 bare. The three are not commensurable and have been compared to
each other by mistake.

**CPU-strict 成功率**:
Success under the official CPU LIBERO evaluation. The judge: a claim about policy
capability means this number and no other.

**MJWarp 贪心成功率**:
Success of the greedy (non-sampling) policy inside the MJWarp environment. A harness
health check, not a capability claim.

**训练期 success_once**:
The per-rollout success fraction RLinf reports while training. Sampling noise on a
few dozen episodes; a single value carries almost no information.

### Steps — four different units

**控制步 (control step)**: one 20 Hz policy action interval.
**物理子步 (physics substep)**: one 0.002 s MuJoCo/MJWarp integration step; 25 per control step.
**训练步 (training step)**: one optimizer update over a rollout — the unit `max_steps` counts.
**rollout 轮 (rollout epoch)**: the unit `max_epochs` counts, and it does not bound a run when `max_steps` is smaller.
_Avoid_: 步, step (unqualified) — a run once stopped after 2 training steps because
`max_steps` was assumed to mean rollout epochs.

### The action contract

**参考动作 a_ref**:
The frozen policy's action, in normalized action space, bounded to (-1, 1).

**pre-squash u_ref**:
The value that produces `a_ref` under tanh. **Obtained by asking the policy for it,
not by inverting `a_ref`.** For TurboVLA it is the action head's projection output.
_Avoid_: 参考, reference (unqualified) — feeding `u_ref` where `a_ref` was expected
produced a policy that scored 0/16 while looking healthy.

**atanh 回退 (atanh fallback)**:
`u_ref = atanh(clamp(a_ref))`, used **only** when a policy does not expose its
pre-squash value, and **only on dimensions that are not saturated**.
It is a fallback, never the primary path, and its applicability is per-dimension
rather than per-policy — measured on our corpus:

| 维 | \|a\| 最大 | 饱和 | atanh |
|---|---|---|---|
| 0–5 运动 | 0.9375 | 0.00% | 可用 |
| **6 夹爪** | **1.0 恰好** | **100%** | **无定义** |

⚠️ A saturated dimension must be **refused, not clamped**. Clamping lands it in
tanh's flat region where the residual gets no gradient: the dimension trains to
nothing while the loss stays clean — the most expensive defect shape in this
repo. `reference_to_pre_squash` raises for exactly this reason.
_Avoid_: 「动作合同 = atanh(clamp(a_ref))」as a bare statement — it is true for
the motion dims and undefined for the gripper, and the bare form invites the
next policy adapter to apply it uniformly.

**环境动作 (env action)**:
What the simulator consumes: the arm dims affinely de-normalized onto
[ACTION_MIN, ACTION_MAX], the gripper thresholded to ±1.
_Avoid_: 动作, action (unqualified) — normalized and env-space actions differ by an
affine map and are silently interchangeable in code.

### Data artifacts — four things, all called 数据

**演示 (demonstration)**: LIBERO's official expert HDF5. The origin of every action.
**语料 (corpus)**: our parquet build — official actions and proprio, MJWarp images.
**数据集 (dataset)**: the RLDS/TFDS wrapper the trainer reads, built from the corpus.
**上游参照 (upstream reference)**: the HuggingFace `physical-intelligence/libero`
no_noops release, used to hash-match episodes and to supply official images.
_Avoid_: 数据 — the four have different frame indexing; comparing frame *k* of one
against frame *k* of another has produced wrong numbers more than once.

### Gates

**验收门槛 (acceptance threshold)**: a documented number an asset or result must meet.
**门禁 (gate)**: a check that *refuses* — it raises or exits non-zero. A check that
prints a number and continues is not one, whatever it is called.
_Avoid_: 检查, check — the render-parity measurement existed and printed for a year
without gating anything, which is how a corpus was built on broken images.

**本底 (noise floor)**:
The spread of a criterion between two runs that differ in nothing but scheduling.
An effect smaller than its own criterion's floor is not a finding.

### 资产采集与去重

这一组词决定「这个东西我们已经有了吗」。用错就会把同一份几何收好几遍，或者把真正
新的几何当成重复丢掉。

**资产族 (asset family)**:
共享同一份原始几何的所有资产。**benchmark 名字不是资产族** —— 两个 benchmark 可以
是同一族，一个 benchmark 也可以横跨多族。
_Avoid_: 数据源, benchmark（当作采集单位时）。

**geometry_hash**:
视觉网格的内容哈希。命中即同一物体，无论它叫什么、出自哪个 benchmark。

**collision_hash**:
碰撞体的内容哈希。与 `geometry_hash` 分开，因为同一视觉网格可以有多套碰撞方案
（不同 CoACD 参数），而它们在物理上不是同一个东西。

**scene_key**:
房间布局的标识。相同布局配不同物体摆放，是同一个 scene_key。

**robot_key**:
机器人 + 夹爪 + 腕部相机的组合。三者任一不同就是不同的 key —— 腕部相机位姿会进
观测，换了它策略就不通用。

**variant**:
同一 mesh 的不同纹理、尺度、姿态或灯光。**不是新物体**，不建立新 lineage。

**overlay**:
同一场景的不同语言、任务、reward、随机种子或相机设置。**不是新场景**。
_Avoid_: 新任务 —— 一个"新任务"通常只是 overlay。

**derived_from**:
派生资产必须记录的来源指针。CoACD 分解、watertight 修复、网格简化、后端编译产物
**都是派生资产**，它们不开启新的 lineage。
_Avoid_: 来源, source —— 那两个词也被用来指 benchmark 或数据集。

**上游 lineage (upstream lineage)**:
资产在被本项目接触之前的出处链。像 ManiSkill、BEHAVIOR、OmniGibson 这类**再打包**
了别人几何的项目，必须记到最初的那一层（AI2-THOR、ReplicaCAD 等），否则会按打包方
去重而不是按几何去重。

**身份候选 (identity candidate)**:
已完成 SAME_FAMILY / DISTINCT / DERIVED / VARIANT / OVERLAY 等身份裁决、但尚未通过八项
门禁的记录。`DISTINCT` 只表示没有命中已有身份，绝不表示资产已经接入。
_Avoid_: 新资产、已接入资产（在八项门禁通过前）。

**身份裁决 (identity verdict)**:
对一条候选记录作出的 `SAME_FAMILY / DERIVED / VARIANT / OVERLAY / DISTINCT / REFUSED /
INCOMPLETE / ERROR` 之一。缺字段是 `INCOMPLETE`，解析或执行故障是 `ERROR`；两者都不
得折成 `DISTINCT`。
_Avoid_: 去重成功、检查通过 —— 两者都会掩盖裁决到底是哪一种。

**canonical object id**:
上游对象族稳定命名空间里的对象编号，必须与 `geometry_hash` 成对使用。同一 id 对应
不同 hash 是冲突；来源局部名字只作为 alias 保留，不能凭名字合并。
_Avoid_: object name、文件名（作为跨来源身份时）。

**碰撞族 (collision family)**:
共享一个 `collision_hash` 的碰撞方案。它可以服务一个或多个视觉资产族，但不会因此与
这些视觉资产族合成一个身份；二者必须保留不同命名空间。
碰撞方案以**编译后的、可接触 geom 全集**为单位；散落的 `*_col.obj` 只是候选部件，
在证明被某个 MJCF 引用并完成组合前不得单独计作碰撞族。
_Avoid_: 物体族（指碰撞方案时）。

**真实采集记录 (real capture record)**:
真实 DATA 中的地点、视频或 episode。它默认不是可复用模拟场景；只有同时存在明确的
3D 重建和覆盖资产的许可时，才成为 scene 身份候选，且仍须走正常门禁。
_Avoid_: 真实场景资产（没有重建和资产许可时）。

**资产来源 (asset source)**:
外部项目提供的、可能进入我们资产库的几何 —— LIBERO、YCB、RoboCasa 等。
⚠️ 它**不是**上面「数据artifacts」里的任何一个：那四个词专指本项目自己的产物。
别人的演示就是**别人的演示**，不要叫它语料。
_Avoid_: 数据源 —— 它同时被用来指资产来源和轨迹数据集，而两者的许可与用途完全不同。

**许可分裂 (split licensing)**:
一个项目的**代码许可**与**资产许可**不同。这是常态而非例外：调研的七个一级来源里
**五个**两者不同（`docs/13`）。写「X 是 MIT」而不说是哪一个，等于没说。

**声明缺失 vs 许可未知**:
「上游从未声明资产许可」和「我们还没去查」是两回事，处置也不同 —— 后者调研能放行，
前者只能靠取得声明或**换源重建**。LIBERO 属于前者（论文 checklist 填 `[N/A]`）。
_Avoid_: 许可存疑 —— 这个说法把两种情况糊在一起，会让人以为再查一次就能清。

### 模块角色

这三个词回答「这个模块承重吗」。`INDEX.md` 按**证据**给每个模块标一个，
`classify_scripts.py` 生成、`test_scripts_index.py` 保持同步。

**库 (library)**:
有东西 import 它。

**工具 (tool)**:
可运行，且有文档或 runner 脚本指向它。

**一次性分析 (one-off)**:
可运行，但没有任何东西指向它 —— 跑过一次、结论已被别处引用的分析。
⚠️ **不是删除清单。** 它们只是不承重；删一个的代价是失去重跑那个测量的能力。
_Avoid_: 死代码 —— 那是「既不可 import 也不可运行」，目前为 0 个，两者不可混用。

📌 判据是**证据不是意图**：一个模块是工具因为有东西指向它，那个指向消失时
分类自己就变。命名前缀不编码这个区别（实测 `diagnose_`/`audit_`/`measure_`/
`probe_`/`run_` 每一个都横跨工具与一次性分析）。

### 训练通道 (training lane)

**参考通道 (reference lane)**:
复用官方 recipe、算法、调度与 checkpoint 语义，跑 RLinf 自带的 CPU LIBERO。
它的数字用途是**与上游可比**，仅此而已。

**规模通道 (scale lane)**:
MJWarp GPU 环境 + Torch adapter + device-resident chunk data。
**只有这条通道的数字能支撑关于扩展的结论。**

⚠️ **通道从日志读，不由声明得来。** 一次本意是 scale、实际回落到 CPU LIBERO 的跑
照样完成、照样报出漂亮曲线，而声明会说 `scale`——因为那是启动方的本意。
日志显示的是实际加载了什么。日志无法分类时**拒绝**，不默认为任一通道。

_Avoid_: 「跑了一次」「结果是」——不带通道的数字在这个项目里没有意义，
**两条通道发的指标键完全相同**（`actor/approx_kl_norm`、`success_once`…），
所以混进一张表之后没有任何东西看得出来。
