# W7：主线从 MuJoCo 3.9 / MJWarp 3.10.0.2 切到 MuJoCo 3.13 / MJWarp 3.13 / Warp 1.17

日期：2026-09-15。
代码基线：main `0c3b985`。
本轮分两段：上午做 spike（§1–§7 的测量），下午按用户裁决把主线切过去（§9）。
仓库改动六处：`warp_libero_reward.py`（枚举成员判定 int 化）、`mjwarp_newton_pivot_floor.py` 与其测试（移植到 3.13）、`test_warp_torque_osc.py`（`qM`）、新增 `mjwarp_ccd_kernel_cache_guard.py`、`mjwarp_libero_env.py`（安装该守卫）。
环境：`openvla-oft-mj313` = `conda create --clone openvla-oft` 后 `pip install mujoco==3.13.0 mujoco-warp==3.13.0 warp-lang==1.17.0`。
原环境 `openvla-oft` 未动：升级后复核 `pip list` 仍是 mujoco 3.9.0 / mujoco-warp 3.10.0.2 / warp-lang 1.14.0（`logs/chain.log` "original env untouched?" 段）。
授权：`GEN2SIM2REAL_落地计划_2026-09-14.md` D2，用户 2026-09-14 允许升级并用现有权重测试。
脚本：`logs/mj313_chain.sh`（克隆→装包→冒烟→全套→W3 冒烟）、`logs/mj313_chain2.sh`（补丁后重跑）、`logs/run_env_suite.sh`、`logs/run_w3_loop_env.sh`（策略侧 conda 环境参数化）、`logs/diff_suites.py`（两份 junit 逐用例对齐）。

## 结论（TL;DR）

**主线已切到 3.13，全套与老栈逐用例齐平。**
在**全新** Warp 缓存上跑 `pipeline/env` 全套：251 passed / 5 failed / 2 skipped，与 3.10.0.2 基线的计数完全相同，`diff_suites.py` 报 `NEW bad on mj313 only: 0`，那 5 个失败是基线里就有的同一批（`suites/suite_guarded.xml`）。
这条覆盖了 CPU oracle 逐步 parity、质量 parity、有序 reset 扫描与区域谓词，所以它不是「跑完了」，是仓库自己的门全过。

**现有 OpenVLA-OFT 权重不用动。**
W3 native 臂 5 局 × 288 步：cpu 5/5、warp 5/5、`ONSETS=0`（`runs/native5_mj313.json`）。
N=20 两臂：native 20/20、20/20，墙钟 641.2 s；gsplat 20/20、20/20，墙钟 899.9 s；两臂 `ONSETS=0`（`runs/native20_mj313.json`、`runs/gsplat20_mj313.json`）。

**三处不兼容，根因只有两个，都在 MuJoCo 3.13 的 Python 绑定。**
根因 A：pybind 枚举的 `__eq__` 对 numpy 整数返回 False 而不是 NotImplemented，于是 `np.int32(3) == mjJNT_HINGE` 为 True 而 `np.int32(3) in (mjJNT_HINGE, mjJNT_SLIDE)` 为 False（3.9 下两者都为 True，`logs/chain2.log` 之前的复现见 §2）。
根因 B：`mjData.qM` 被移除，惯性矩阵只存 CSR 的 `mjData.M`，`mj_fullM` 签名从 `(m, dst, M)` 变为 `(m, d, dst)`（MuJoCo changelog 3.10 条目 10）。
命中：robosuite 1.4.1 `utils/binding_utils.py:521,546`（A）、`controllers/base_controller.py:156`（B）、本仓库 `warp_libero_reward.py:477`（A）。
前两处只在克隆环境内打补丁（`patches/*.patch`），第三处改进仓库，且 int 化在 3.9 上行为不变（同一测试在原环境 21/21）。

**NEWTON pivot floor 已移植到 3.13 并重新鉴定通过。**
3.13 把 blocked 路径搬进 `block_cholesky`，两个公开包装（普通与 `_newton_`）都经由同一个私有工厂 `_create_blocked_cholesky_augmented_factorize_solve_func(block_size, matrix_size_static, with_newton_decrement, vector_size_static)`——拦截这一个即可覆盖两者，这是移植能做小的关键。
分解循环本身**逐行未变**，两条路径仍是裸的 `wp.tile_cholesky_inplace`，没有 pivot 检查；变的只有尾部（Newton 变体把解取负写入 `search` 并返回 `wp.vec2(search_dot, newton_decrement)`）与小 nv kernel 的参数个数（5→7，并加了 `grid_stride=False`）。
尾部直接复用上游自己的 `_create_newton_decrement_func`，不重写，所以不触发修复的世界与 stock 逐位相同。
`test_mjwarp_newton_pivot_floor.py` 9 项全过，含 nv=57 blocked 与 nv=22/24 小路径的真实 CUDA RED/GREEN 探针：健康 SPD 用例与 stock 逐位相同，负 pivot 用例 stock 非有限而 guard 有限。
spike 段（§4 表里 `_mj313` 那几行）是在 pivot floor 关闭下跑的，切换后不再需要。

**速度是升级最大的实测收益。**
native 5 局：墙钟 286.2 → 180.8 s，`chunk_step` 227.2 → 104.7 s，MJWarp 渲染 110.7 → 4.6 s，策略推理 34.6 → 32.3 s 不变。
⚠️ 渲染的 24 倍是计时器读数，机制未验：Warp 启动是异步的，若 3.13 去掉了渲染内部的同步点，时间会搬到别处；墙钟总降 105 s 与渲染降 106 s 一致，说明大头是真的，但确切归因要等一次带 `wp.synchronize()` 的探针。

**上游内置 splat 渲染是世界系静态的，不能直接替换被抓物体的渲染面。**
`types.py:2605` 写明 "Splat centers in world coordinates"，渲染核直接读 `splat_position[index]`，没有像 geom 那样经 `geom_xpos_in[worldid, gi]` 变换，也没有 body 绑定字段。
能替换的是静态背景；被操作物体要么继续走 socket 服务，要么每步把 splat 位置/旋转按 body 位姿变换后 `refit` BVH。

**ccd 碰撞 kernel 的名字会与编译出的符号错位，已加守卫。**
症状是 `KeyError: 'ccd_kernel_builder…_smem_bytes'`（`warp/_src/context.py:3636 get_kernel_hooks`，`Module.meta` 里没有该 kernel 的 `_smem_bytes` 条目），每次哈希都不同（`b848fb7d`、`942e1f22`、`86b78355`）。
四组观测把机制钉住：两臂并行首启双双崩；错峰 6 分钟 gsplat 崩、native 20/20；gsplat 单独跑、默认缓存（已被测试套件填满）、GPU 1 与 GPU 0 各 1 局都正常；gsplat 单独跑、**全新空缓存目录**在第一次 reset 就崩。
并发只是让缓存条目被当作缺失，从而落回本进程编译这条会崩的路径；判别实验 已做：native 臂 + 全新空缓存目录，第一次 reset 就以同一哈希 `86b78355` 崩（`runs/native1_mj313_freshcache.launch.log`），与 gsplat 臂 + 空缓存的哈希一致，说明失败与臂无关、哈希在空缓存下是确定的。
上游怀疑点：`_ccd_grid_size` 在模块加载前调 `wp.get_suggested_block_size(kernel, device)`，而 Warp 1.17 允许 kernel 在注册后重新哈希（`context.py:2856` "Generic kernel hash changed"），本进程编译出的模块元数据里记的是旧名字。
⚠️ 「预先填满缓存」这条**经复核不成立**，spike 段当时记错了：同一份已填满的缓存上，stock 进程仍会在它没见过的变体上崩（`reset/` 的 warm2 腿就崩了，warm3 才过），而且 §3 的全套本来就是在已填满的缓存上跑的，照样崩了 33 个用例。
真正的对策是 `mjwarp_ccd_kernel_cache_guard.py`：捕获 `KeyError` 后清掉 `kernel._mangled_name` 并 `kernel.module.mark_modified()`，让名字与符号重新一起算出来，再查一次；第二次仍失败就原样抛出。
它只改 CCD 启动网格的**宽度**计算，且只在本来要抛异常的那条路上生效，不碰接触、求解器、几何、控制增益、奖励或成功谓词。

**两条被否决的替代方案，理由都是实测。**
回落到 `naconmax`（上游自己的 CPU 答案）能让异常消失，但陈旧名字还在，Warp 会在每次启动时继续打印 `named symbol not found` —— 把响亮的崩溃换成安静的崩溃，正是本仓库反复付过学费的那种失败。
模块的 `strip_hash` 选项实测仍崩。
⚠️ 另一条要写下来的更正：最初怀疑 `naconmax` 回落会让凸体窄相位**完全不跑**，实测证伪——三种条件下每 chunk 的活跃接触数都在 30–45 的正常区间。
判别不能靠「有没有崩」也不能靠 `qpos` 有限性（回落腿这两项都正常），只能靠仓库自己的门，见 §9。

## 1. 步骤与证据

| 步 | 做法 | 证据 |
|---|---|---|
| 1 | 克隆环境 | `logs/chain.log` `CLONE_RC=0`，5.7 GB |
| 2 | 基线：原环境跑 `pipeline/env` 全套 | `suites/suite_baseline.{log,xml}`：251 passed / 5 failed / 2 skipped，272.8 s |
| 3 | 装三件包 | `patches/mj313_pip_versions.txt` vs `patches/baseline_pip_versions.txt`；torch 2.2.0+cu121、numpy 1.26.4、robosuite 1.4.1 未动 |
| 4 | 导入冒烟 | `logs/chain.log`：Warp 1.17.0 初始化，CUDA Toolkit 12.9 / Driver 13.3，`ray_splat` 在 `_src/render.py` |
| 5 | 全套第一遍 | `suites/suite_mj313.xml`：195 passed / 24 failed / 38 errors，37 个 setup error 同一根因 A |
| 6 | robosuite 补丁 A（两行） | `patches/robosuite_binding_utils.patch` |
| 7 | 全套第二遍 | `suites/suite_mj313b.xml`：根因 A 的 37 个变成根因 B 的 37 个（`'MjData' object has no attribute 'qM'`） |
| 8 | robosuite 补丁 B（一处，带版本分支） | `patches/robosuite_base_controller.patch` |
| 9 | 全套第三遍 | `suites/suite_mj313c.xml`：203 passed / 19 failed / 35 errors；新增失败 48 = 34+9 pivot floor 安装 + 2 pivot kernel 签名 + 3 谓词 |
| 10 | 仓库修复根因 A 的第三处 | `warp_libero_reward.py:477`；三个谓词测试 + `test_warp_region_predicates` 在原环境 21/21，新栈 20/21（剩 1 是 pivot floor） |
| 11 | W3 native 5 局，pivot floor 关 | `runs/native5_mj313.json`、`logs/w3_native5_mj313.log` |
| 12 | N=20 两臂，错峰 | `runs/native20_mj313.json`（与 gsplat 臂错峰并行时跑完）、`runs/gsplat20_mj313.json`（并行两次都崩，独占盒子后跑完，见 TL;DR 末条） |

## 2. 不兼容清单

| 位置 | 症状 | 根因 | 处理 | 3.9 下影响 |
|---|---|---|---|---|
| robosuite `utils/binding_utils.py:521` `get_joint_qpos_addr` | 每个 hinge 关节 `AssertionError` | A | 克隆环境内 `int()` 化两侧 | 无 |
| robosuite `utils/binding_utils.py:546` `get_joint_qvel_addr` | 同上 | A | 同上 | 无 |
| robosuite `controllers/base_controller.py:156` OSC 质量矩阵 | `'MjData' object has no attribute 'qM'` | B | `hasattr(qM)` 分支：旧路径不变，新路径 `mj_fullM(m, d._data, dst)` | 无 |
| 仓库 `warp_libero_reward.py:477` `_articulation_spec` | `close`/`turnon` 谓词被标 `unsupported`（t3、t8） | A | `int()` 化，已改进仓库 | 无（原环境 21/21） |
| 仓库 `mjwarp_newton_pivot_floor.py` | `AttributeError: create_blocked_cholesky_augmented_factorize_solve_func`；小 nv kernel 5 参 vs 7 参 | 3.13 重构 | 未移植，运行时关闭 | — |
| 仓库 `test_warp_torque_osc.py:42` | 用 `data.qM` | B | 未改（探针脚本，不在 pytest 收集范围） | — |

根因 A 的复现（`logs/chain2.log` 之前的独立探针）：

```
mujoco 3.13: jnt_type 3 <numpy.int32> | ==HINGE True | in (HINGE,SLIDE) False
mujoco 3.9 : jnt_type 3 <numpy.int32> | ==HINGE True | in (HINGE,SLIDE) True
```

全仓库只有这一处多行写法的枚举成员判定（`re` 多行扫描，`legacy/` 除外）；robosuite 里只有那两行。

## 3. 测试对齐

基线与新栈按用例对齐（`logs/diff_suites.py`）：

| 类别 | 数量 | 说明 |
|---|---|---|
| 两边都坏 | 5 | `test_contracts` 手写图像变换、`freeze_worlds` 兄弟世界扰动 5.6e-4、`no_xml_roundtrip` 两处未分类、`scene_settled` 两条；与升级无关 |
| 升级修好 | 0 | — |
| 新栈新增 | 48 → 46 | 43 + 2 = pivot floor；3 谓词中 2 由仓库修复消除，剩 1 仍是 pivot floor |
| 关键 parity 测试 | 全过 | `test_libero_model_masses` 4/4、`test_warp_region_predicates` 18/18、`test_physics_acceptance` 29/29、`test_ordered_reset_sweep` 25/25、`test_cpu_oracle` 9/9、`test_predicate_progress` 5/5、`test_osc_mass_solve` 7/7 |

⚠️ `pipeline/env` 下 28 个 `test_*.py` 里有 10 个是带 `argparse` 的探针脚本，pytest 不收集（基线同样如此），其中含 `test_mjwarp_compatibility.py` 与 `test_warp_torque_osc*.py`；它们没有被本轮验证。

## 4. 闭环结果

| 运行 | 栈 | pivot floor | 局数 | cpu | warp | ONSETS | 墙钟 | MJWarp 渲染 |
|---|---|---|---|---|---|---|---|---|
| native5 | 3.9 / 3.10.0.2 | 开 | 5 | 5/5 | 5/5 | 0 | 286.2 s | 110.7 s |
| native5_mj313 | 3.13 / 3.13 | 关 | 5 | 5/5 | 5/5 | 0 | 180.8 s | 4.6 s |
| native20 | 3.9 / 3.10.0.2 | 开 | 20 | 20/20 | 20/20 | 0 | 1147.8 s | 448.4 s |
| gsplat20 | 3.9 / 3.10.0.2 | 开 | 20 | 20/20 | 20/20 | 0 | 1292.0 s | 356.2 s |
| native20_mj313 | 3.13 / 3.13 | 关 | 20 | 20/20 | 20/20 | 0 | 641.2 s | 9.35 s |
| gsplat1_mj313_gpu1 / gpu0 | 3.13 / 3.13 | 关 | 1+1 | 1/1, 1/1 | 1/1, 1/1 | 0 | 60.7 / 47.5 s | 0.54 s |
| gsplat20_mj313 | 3.13 / 3.13 | 关 | 20 | 20/20 | 20/20 | 0 | 899.9 s | 9.94 s |
| native1_mj313_freshcache | 3.13 / 3.13 | 关 | 1 | 崩 | 崩 | — | — | — |

gsplat 臂其余计时：策略 127.9 s、`chunk_step` 685.1 s、gsplat 服务往返 193.4 s、合成 37.6 s；老栈对应 130.5 / 1070.9 / 200.2 / 38.2 s，即服务与合成不变，省下的全在 MJWarp 侧。

**跨栈初态一致。**
`check_pairing.py` 把 3.9 栈的 `native20.json` 与 3.13 栈的 `native20_mj313.json` 逐 episode 对齐：20 个 episode 的最近邻全部落在对角线上，对角线最大 0.03726 L2（同栈两次运行的 0.053 之内），非对角最小 0.07054，两边各 20/20 个不同 sha。
即升级后的 reset 仍取同一批 bank 条目，settle 后的扰动没有变大。
**3.13 栈上两臂 settle 后几乎逐位相同。**
`check_pairing.py` 对 `native20_mj313` 与 `gsplat20_mj313`：对角线最大 **0.00038** L2、均值 0.00022，非对角最小 0.07011，裕度 185 倍；老栈同一比较是 0.053 / 0.070、裕度 1.34 倍（W3 §3）。
即 W3 记的「settle 跨进程不可复现」在这套栈上缩小了两个量级，而且两臂还在不同的卡上。
归因探针（`reset/settle_attrib.log`，`w3_probe_reset.py` 关 pivot floor，两进程各 5 个 episode）：老栈关 pivot floor 对角线最大 0.052323，开着（W3 探针）0.041412；3.13 栈关 pivot floor 0.000283。
所以跨进程 settle 不可复现是 3.10.0.2 / Warp 1.14 这套栈的性质，不是 pivot floor 补丁造成的；3.13 / Warp 1.17 上它缩小到 3e-4 量级。
对 W4 的直接后果：「两臂共用一份 settle 后 qpos」这一项在 3.13 栈上不需要，在老栈上仍需要。

同一任务同一 checkpoint 在两套栈上都在天花板，所以这张表证明的仍只是「没有可测退化」，不是等价。

## 5. 内置 splat 的边界（W7 第二步的前提）

`create_render_context(..., splat_position, splat_rotation, splat_scale, splat_rgba, splat_adr, splat_group_id)` 直接吃四个激活后的数组，与 `gsplat_npz_v1` 的字段一一对应，不必经 PLY（`render_util.py:335-340`）。
但 splat 是按 world 选组、按世界系放置的静态场，被抓的奶酪盒动了它不动。
两条路：静态背景用内置 splat、动物体继续走 socket 服务；或每步对目标 splat 组做刚体变换并 `refit` BVH，这是一个小 kernel，尚未写。

## 6. pivot floor 移植的实际范围

实际改动比 spike 段估计的小，因为拦截点选对了：3.13 的两个公开包装都只是薄壳，转调同一个私有工厂 `block_cholesky._create_blocked_cholesky_augmented_factorize_solve_func(block_size, matrix_size_static, with_newton_decrement, vector_size_static)`，替换它一处即可同时覆盖普通与 Newton 两条。
包装体在调用时才从模块全局解析这个名字，所以 `solver` 在 import 期绑定的公开包装不需要动。

逐项：blocked 工厂加两个参数、尾部换成 3.13 的条件分支（复用上游 `_create_newton_decrement_func`）；小 nv kernel 签名 5→7 参并加 `grid_stride=False`，尾部补上 `solve_search_sums` 归约与取负写入；源码锚点全部改到 3.13 文本，并改为按空白折叠比较，免得上游换行方式变化就误报漂移；3.13 专有符号改为 try 导入，缺失时由鉴定关卡具名拒绝而不是在 import 期抛错。
测试侧同步：guarded 工厂调用补两个参数、身份断言改看私有工厂、小 nv 探针改为三个输出（`search` 是取负后的解，取负在 IEEE 下精确，所以逐位相同与有限性的判据原样成立）。

spike 段估计「一个工作日」，实际在同一轮内完成。

## 7. 切主线的四个条件，逐条结清

| 条件（spike 段提出） | 状态 | 证据 |
|---|---|---|
| pivot floor 移植或证明不需要 | **已移植并重新鉴定** | `test_mjwarp_newton_pivot_floor.py` 9/9，含 nv=57 与 nv=22/24 的真实 CUDA RED/GREEN |
| `test_warp_torque_osc.py:42` 的 `qM` | **已改** | 按 `hasattr(data, "qM")` 分版本，老栈行为不变 |
| robosuite 两处补丁进环境说明 | **已写** | `pipeline/meta/README_warp.md` 新增两条，diff 在 `patches/` |
| `CLAUDE.md` 的 pin 与 Known traps 更新 | **已更新** | README 徽章与依赖表、`NOTICE.md`、`README_warp.md` 改为 3.13.0；CLAUDE.md 与 AGENTS.md 各加两条绑定陷阱 |

## 8. 仍未决

- 渲染几十倍提速的机制未验：Warp 启动异步，同步点是否被 3.13 搬走没测，需要一次带 `wp.synchronize()` 的探针。
- 关闭 pivot floor 的代价仍未测到上限：新栈全部闭环 `ONSETS=0`，但它当初是为长时训练里的 NaN 设的，45 局不足以说它不需要；切换后它已装回，这条转为「移植版在长跑里是否仍然只在该动时才动」。
- CPU 判据本身换了 MuJoCo 大版本：`libero_10/t1` 上两栈同为天花板，看不出差别；有区分度的任务上要再比一次（W4）。
- 归档的 3.10.0.2 基线现在需要 `newton_pivot_floor: False`，或把 `mjwarp_newton_pivot_floor.py` 检出到 2026-09-15 移植之前——该模块只面向 3.13，在老栈上由鉴定关卡具名拒绝（不是 ImportError，那一版已修）。
- 与共享缓存的并发未再测：守卫修的是「本进程现编译」这条路径，两个进程同时写同一缓存目录是否还有别的竞争，本轮没有实验。

## 9. 切换后的验收

**全套，全新缓存，逐用例对齐。**

| | 3.10.0.2 基线 | 3.13 + 守卫 |
|---|---|---|
| passed | 251 | 251 |
| failed | 5 | 5 |
| skipped | 2 | 2 |
| `NEW bad on mj313 only` | — | **0** |
| `named symbol not found` | 0 | **0** |
| 墙钟 | 272.8 s | 384.9 s |

失败的 5 项两边同名同因，与本次升级无关（§3）。
⚠️ 墙钟比基线慢 112 s，未归因：守卫会触发重建，`grid_stride=False` 也改了启动形状；这是套件耗时，不是闭环耗时（闭环仍是 641.2 s vs 1147.8 s）。

**中途被证伪的两条，按原样记下来。**
其一，「回落到 `naconmax` 会让凸体窄相位完全不跑」——证伪，三种条件下每 chunk 活跃接触数都在 30–45。
其二，「预先填满缓存即可绕开」——证伪，已填满的缓存上 stock 仍会在没见过的变体上崩。
两条都曾被当作结论写进过 spike 段，现已在 §TL;DR 就地更正。

**判别方法的教训。**
`qpos` 有限、`chunk_step` 不抛异常、接触数正常，这三项在**被否决的**回落方案下同样成立；逐 chunk 的接触数在 stock 自己两次运行之间就摆动 29–46，所以物理量在这个分辨率上分辨不出好坏。
真正把三个候选分开的是仓库自己的门（CPU oracle parity、质量 parity、有序 reset、区域谓词）跑成什么样。

## 10. 复现



```bash
ssh lxc 'bash /root/run_env_suite.sh openvla-oft-mj313 mj313c 1'                     # 全套，新栈
ssh lxc 'W3SCRIPT=/root/w3_closed_loop_mj313.py bash /root/run_w3_loop_env.sh native 5 288 native5_mj313 1 openvla-oft-mj313'
ssh lxc 'bash /root/run_w3_both20_mj313_staggered.sh'                                # 两臂 N=20，错峰
```
