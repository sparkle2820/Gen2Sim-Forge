# W3 收口：策略在实际 gsplat 渲染上闭环，两臂初态配对核验到 bank 层逐位一致

日期：2026-09-14。
代码基线：main `e267c9f`。
远端 `lxc` 的 `/root/ConvexWarp-MJ` 停在 `ef89037`，但本轮用到的四个模块与本地 HEAD 逐字节相同，见 §8。
环境：`openvla-oft`（策略、LIBERO、MJWarp）与 `appearance`（gsplat）。
两个环境不共存，闭环因此走进程边界，见 §8。
脚本：`w3_closed_loop.py`（闭环）、`w3_gs_service.py`（渲染服务）、`w3_probe_reset.py`（初态配对）、`w3_probe_scene.py`、`w3_probe_align.py`、`w3_probe_depth.py`、`w3_probe_cammat.py`、`w3_repro.py`、`w3_frame_diff.py`。

## 结论（TL;DR）

**策略第一次在实际 gsplat 后端渲染的图像上闭环。**
`libero_10/t1` 的目标物体 `cream_cheese_1` 与资产 A01 同源，A01 的 3DGS 面顶掉它在原生通路里的视觉网格，双相机 RGB 交给官方 checkpoint `openvla-7b-oft-finetuned-libero-10`，由 CPU LIBERO 的 `_check_success` 判定。
两臂共用同一套代码、同一次 MJWarp 渲染、同一个判据，只有交给策略的图像不同。

| 臂 | 通道串 | episode | 控制步 | cpu 判据 | warp 判据 |
|---|---|---|---|---|---|
| native | `warp/native/cpu` | 20 | 288 | 20/20 | 20/20 |
| gsplat | `warp/gsplat/cpu` | 20 | 288 | 20/20 | 20/20 |

**两臂都打在天花板上，这既是结果也是这次测量的分辨率上限。**
20/20 对 20/20 支持的结论是「换上 3DGS 渲染面没有造成可测的退化」，其 Wilson 下界约 0.83，即能排除掉到 83% 以下的退化。
它不支持任何更细的比较：两臂之间小于该幅度的差别，这次测量看不见。
上一轮每臂 5 局低于 `CLAUDE.md` 记的噪声底（每任务 20 局里的 3 到 7 局），本轮 20 局解决的是样本量，没有解决区分度——`libero_10/t1` 对这个 checkpoint 太容易，要有区分度得换更难的任务或更短的步数预算。

**两臂的初态配对成立在 bank 层，不成立在 settle 层。**
这是本轮新测的一条，也是 W3 阶段验收此前缺的那一条。
`reset` 写入的 bank 初态在两个进程、两张卡之间**逐位相同**，五个 episode 的 qpos sha256 完全一致且 qvel 恒为零；但 `settle()` 之后的 qpos 不同，任意两次运行之间最大 0.053 L2，而不同 bank 初态之间的最小间隔是 0.091 L2。
结论是 episode i 的两臂取的是同一个 bank 条目（最近邻在六组两两比较里全部落在对角线上），但策略真正看到的起点带着一个 settle 扰动，量级与已知的渲染器不可复现地板同级。
因此「同初态配对」可以说，「逐位相同的初始条件」不可以说。
见 §3。

**成本是 +12.6%。**
N=20 下 gsplat 臂墙钟 1292.0 s，native 臂 1147.8 s，多 144.2 s；11560 次 gsplat 渲染合计 193.5 s、线上往返 199.0 s，即传输开销约 5.4 s。
N=5 测到的是 +13%，两者一致。
见 §7。

## 1. 通路：一个开关，两条臂

`w3_closed_loop.py --images {native|gsplat}` 是唯一的开关，它落在观测构建器里，不在策略预处理之前。
合成后的帧走与 native 臂完全相同的 `predict_action_batch` → `resize_image_for_policy` → 动作反归一化路径，因为一个对图像特判的桥可以在真桥失败时照样通过。
两臂都执行每次观测恰好一次 MJWarp 渲染，差别只在交出去的是什么。

物体从原生渲染中被精确剥离，这一步是必要的：把渲染面合成到同一物体的图片上测不出任何东西。
`cream_cheese_1_main` 是 body 22，视觉网格是 geom 104（`group=1`、`contype/conaffinity=0/0`、`type=7` 网格），碰撞盒是 geom 105（`group=0`、`1/1`、`type=6` 盒）。
把 geom 104 移到 group 7 之后，native 臂启用 `[1, 7]`、gsplat 臂启用 `[1]`。
`geom_group` 是纯可视化属性，不进入物理。
剥离的效果直接测过：agentview 少 627 px（0.957%），腕相机少 1235 px（1.884%），证据在 `probe/w3_probe_scene.json` 的 `drop_check`。

## 2. 身份贯通：摘要逐帧回带并核验

客户端从 `package.json` 独立算出 artifact 的 sha256，与服务握手时的 hello 比对；服务在**每一帧**的响应里回带该摘要，客户端逐帧校验。
N=20 的 gsplat 臂 11560 次渲染、5780 次逐帧核验中，`distinct_artifact_sha256` 只有一个值 `ba66368dda14…`，`distinct_backends` 只有 `gsplat_cuda`；N=5 的 2890 次渲染同此。
这条把「策略看到的像素来自这个 artifact、由 gsplat CUDA 后端产生」变成了运行期性质，而不是启动期声明。

## 3. 初态配对核验

`CLAUDE.md` 的「一个没人读的配置键比缺一个更糟」记着：`use_fixed_reset_state_ids` / `use_ordered_reset_state_ids` 曾被写进每份 env 配置而无人读取，评测于是抽随机初态而 manifest 声称固定有序扫描。
该条同时写明，**grep 这个键、或把游标读回来，两者都会通过而运行期仍在重叠**，唯一可采信的方法是对每次 reset 的 qpos 做指纹、统计不同初态数、并断言生效值等于请求值。
`w3_probe_reset.py` 做的就是这件事，它不加载 7B 策略，因此可以当作两个独立进程跑两遍再比对——而两条臂本来就是两个进程。

读码先给出静态结论：键确实有人读了，`mjwarp_libero_env.py:741` 的 `resolve_reset_randomize` 在 `randomize=None` 时从配置解析；闭环在 `w3_closed_loop.py:469` 传的是显式 `randomize=False`，显式参数优先。
闭环里另一处 `env.reset()` 属于 CPU LIBERO 判据环境，与 MJWarp 的扫描游标无关，且两臂都无条件执行。
但静态结论按上面那条不可采信，所以下面全部是实测。

**生效值等于请求值。**
四次运行（两张卡 × 显式/配置解析两种模式）都报 `effective_equals_requested=True`、`distinct=5/5`、`sweep_offset=0`、`sweep_stride=1`、`reset_cursor_after=5`。
配置解析模式与显式模式逐 episode 取到同一个初态，即声明的协议就是执行的协议。

**bank 初态逐位相同。**
`--mode presettle` 只写入 bank 初态就停下，跳过 `controller.reset()` 与 `settle()`。
GPU 0 与 GPU 1 上两个进程的五个 qpos sha256 完全一致（`9295d3a81a50`、`e64cc84586ed`、`2863b9bd4c3c`、`68e4a42f7ee7`、`d41a0d2d55b8`），qvel 恒为 0。
扫描本身是精确的。

**settle 之后不再逐位相同。**
六组两两比较（A/B/C/D 四次运行）的结果一致：

| 比较 | 对角线最大 L2 | 非对角最小 L2 | 每行最近邻 |
|---|---|---|---|
| A(GPU0,显式) vs B(GPU1,显式) | 0.04141 | 0.09827 | 全部对角线 |
| A(GPU0,显式) vs C(GPU0,显式) | 0.05257 | 0.09109 | 全部对角线 |
| A(GPU0,显式) vs D(GPU0,配置) | 0.04164 | 0.09268 | 全部对角线 |
| B vs C | 0.05264 | 0.09268 | 全部对角线 |
| B vs D | 0.03866 | 0.09115 | 全部对角线 |
| C vs D | 0.04151 | 0.09109 | 全部对角线 |

同一张卡、同一模式的两次运行（A vs C）分歧最大，所以这不是两张卡之间的不对称，也不是扫描错位，而是 `settle()` 这段物理在进程之间不可复现。
识别裕度约 2 倍：最差对角线 0.053 对最好非对角 0.091。

**这条对 W3 的读法。**
「两臂在同一批初态上配对」成立，指的是同一个 bank 条目。
「两臂从逐位相同的初始条件出发」不成立，两臂每个 episode 的起点相差最多 0.053 L2（单坐标最大 0.029）。
288 步接触密集操作是混沌的，这个量级的初始差异足以翻转单个 episode 的结果，所以逐 episode 的成败配对比较不可采信，只有分布层面的比较可采信。
**同一结论在真实运行的产物上复核过一次。**
上面全部来自 `w3_probe_reset.py`，它复刻闭环的 cfg 而不是就是闭环，所以 N=20 的两臂逐 episode 存了 `reset.settled_qpos_sha256` 与 `settled_qpos`，由 `check_pairing.py` 直接读产物复核：
20 个 episode 的最近邻全部落在对角线上，对角线最大 0.05264、均值 0.01116，非对角最小 0.07040，两臂各自 20/20 个不同的 sha。
配对性因此是产出那些成功率数字的产物自身的性质，不再依赖旁证探针。

⚠️ 识别裕度随 N 变窄。
N=5 时是 0.091/0.053 ≈ 1.7 倍，N=20 时是 0.070/0.053 ≈ 1.34 倍，因为 bank 里取的状态越多、彼此挨得越近，而 settle 扰动不随 N 缩小。
外推下去，某个 N 之后最近邻不再唯一，配对断言会从「成立」变成「无法判定」。
要在更大的 N 上保住这条，得让两臂共用一份 settle 之后的 qpos，而不是各自 settle。

## 4. 渲染面在真实任务里的落位

`w3_probe_align.py` 把 A01 的 3DGS 面放到 `cream_cheese_1_main` 的世界位姿上，与原生轮廓比对：

| 相机 | 轮廓 IoU | 质心差 | 深度中位差 | GS / 原生像素 |
|---|---|---|---|---|
| agentview | 0.7799 | 0.512 px | −3.25 mm | 804 / 627 |
| robot0_eye_in_hand | 0.8379 | 0.882 px | −0.83 mm | 1474 / 1235 |

GS 轮廓比原生大，交集恰等于原生像素数（627、1235），即原生轮廓完全落在 GS 轮廓内部，多出来的是 alpha 阈值处的高斯模糊晕。
这与几何门在正控上的表现一致。

**相机位姿必须用 CPU 双精度重算。**
MJWarp 的 `d.cam_xmat` 是 float32，`robot0_eye_in_hand` 的正交残差 2.4e-7，超过 `appearance_transforms.as_rigid_transform` 的 1e-7 容差。
布局本身正确（与 CPU 值差 1.2e-7，与其转置差 2.0）。
闭环改为对 MJWarp 的 qpos 跑 `mj_kinematics` + `mj_camlight` 取位姿。
残差随控制步增长到旋转 6.9e-5、位置 1.95e-4 m，说明 warp 的 `cam_xpos`/`cam_xmat` 相对其 qpos 有滞后，逐帧记录在运行 JSON 的 `warp_vs_cpu_pose_residual`。

## 5. 深度语义已测定，不是假设

`w3_probe_depth.py` 用垂直于视轴的已知距离墙面测出：MJWarp 的深度缓冲是 camera-z 而非射线距离（off-axis 与中心逐位相同），且 `buffer = (z − znear) / depth_scale`，在 1.0 处饱和。
场景探针独立佐证了饱和：agentview 的 `depth_max` 正好是 1.0。
`znear = 0.001`。
闭环取 `DEPTH_SCALE = 4.0`，记在运行 JSON 的 `depth_scale_m`。

## 6. 归因地板：渲染器自身不可复现

同一臂、同一 seed、同一 reset 跑两次，MJWarp 渲染器的输出并不逐位相同：

| 对照 | agentview 差 >8/255 | 最大差 | 均值差 | 腕相机差 >8/255 | 最大差 | 均值差 |
|---|---|---|---|---|---|---|
| native vs native | 195 px | 117 | 0.063 | 493 px | 90 | 0.193 |
| native vs gsplat | 958 px | 123 | 0.602 | 1895 px | 159 | 1.897 |

这给出归因地板：小于 195/493 px 或 0.063/0.193 均值的图像差异不能归给渲染面替换。
两臂的实际差异高出该地板 4.9 倍与 3.8 倍（像素数）、9.5 倍与 9.8 倍（均值），落在物体轮廓所在的包围盒内，且与物体轮廓像素数之比为 1.53（agentview）与 1.53（腕相机）。

⚠️ S4b 已确立 step 循环中调 `render()` 会让 MJWarp 物理不可复现，这条与上面的 settle 分歧是同一族现象，也与计划 §5 第 4 步（渲染耦合核验）直接相关。

## 7. 墙钟成本

N=5、288 控制步、1445 帧观测：

| 项 | native 臂 | gsplat 臂 |
|---|---|---|
| 墙钟 | 286.2 s | 323.9 s |
| 策略推理 | 34.6 s | 32.6 s |
| `chunk_step` | 227.2 s | 267.1 s |
| MJWarp 渲染 | 110.7 s | 88.1 s |
| gsplat 服务往返 | — | 49.8 s |
| 合成 | — | 9.7 s |

gsplat 臂多 37.7 s，约 +13%。
渲染与合成发生在 `chunk_step` 内部，所以这几行有重叠计入。

N=20、288 控制步、5780 帧观测：

| 项 | native 臂 | gsplat 臂 |
|---|---|---|
| 墙钟 | 1147.8 s | 1292.0 s |
| 策略推理 | 140.4 s | 130.5 s |
| `chunk_step` | 914.9 s | 1070.9 s |
| MJWarp 渲染 | 448.4 s | 356.2 s |
| gsplat 服务往返 | — | 200.2 s |
| 合成 | — | 38.2 s |

gsplat 臂多 144.2 s，约 +12.6%，与 N=5 的 +13% 一致。
11560 次 gsplat 渲染合计 193.5 s，线上往返 199.0 s，即传输开销约 5.4 s。
native 臂的 MJWarp 渲染比 gsplat 臂多 92.2 s，因为 native 臂要多光栅一组 geom（group 7 里的目标视觉网格）。

## 8. 环境与接口边界

**两个 conda 环境是分裂的，这是 W3 走双进程的原因。**
`openvla-oft` 有 torch 2.2.0+cu121、LIBERO、robosuite 1.4.1、mujoco_warp 3.10.0.2、transformers 4.40.1，没有 gsplat。
`appearance` 有 gsplat 1.5.3、torch 2.5.1+cu121、mujoco 3.9.0，没有 LIBERO、mujoco_warp、transformers。
缓存的 gsplat 扩展在 torch 2.2 下加载失败（`undefined symbol: _ZN3c104cuda14ExchangeDeviceEa`），盒上除 `trellis2` 外没有 nvcc，且那份是 CUDA 12.4 而 torch 是 cu121。
把 gsplat 装进 `openvla-oft` 等于拿产出过全部策略数字的环境去赌一次交叉编译，因此改为进程边界：`w3_gs_service.py` 在 `appearance` 里监听 Unix socket，`w3_closed_loop.py` 在 `openvla-oft` 里做客户端，协议是 4 字节小端长度 + UTF-8 JSON 头 + 裸图像平面。

**远端与本地的模块一致性。**
`/root/ConvexWarp-MJ` HEAD 是 `ef89037` 且有本地改动，但本轮依赖的四个模块与本地 HEAD `e267c9f` 的 md5 完全一致：`eval_warp_warp_cpu.py` `23cc0d47…`、`openvla_oft_policy.py` `26face6c…`、`mjwarp_libero_env.py` `afd53962…`、`_modpath.py` `461283a1…`。

**GPU 与渲染后端。**
LIBERO/MJWarp 侧用 `MUJOCO_GL=osmesa`；CPU MuJoCo 场景渲染用 `MUJOCO_GL=egl` 且需 `PYOPENGL_PLATFORM=egl`。
7B 策略约占 17.7 GB 显存，两张 3090 可并行跑两臂。

**控制步数下限。**
`mjwarp_libero_env.py:535` 有硬门禁：`libero_10/t1` 的专家演示中位 255 控制步、p90 288，低于该值谓词结构性不可能触发，会直接抛错。
本轮全部运行取 288。

## 9. 边界与未决

**原生基线的通道串是 `warp/warp/cpu`，不是 `warp/native/cpu`。**
`eval_warp_warp_cpu.py` 产出的 `runs/native_baseline_t1.json` 记的是 `warp/warp/cpu`（MJWarp 物理 + MJWarp 渲染 + CPU 判据），5 episode × 528 控制步，cpu 5/5、warp 5/5。
闭环两臂记的是 `warp/native/cpu` 与 `warp/gsplat/cpu`。
三者是三个不同的脚本写的三个不同的串，不要互相代入。
⚠️ 这三个数都不是 CPU-strict 成功率，不能与能力口径的数字并列，见 `CONTEXT.md` 的三种成功率。

**计划 §5 的第 4、5 步未做。**
第 4 步是渲染耦合核验：分别记录 `render()` 前后的持久状态与后续短轨迹，分叉时按 body 位移、旋转角、接触与谓词计量。
第 5 步是扩到 N=8/32、每 world 不同姿态与实例组合，测整场景、状态采集、变换、光栅、合成、传输、推理、步进的墙钟与峰值显存。

**帧保存按 episode 内步号命名，因此只留下最后一个 episode。**
`frames/` 下每臂 12 张（6 个控制步 × 2 相机）覆盖的是第 20 个 episode。
要逐 episode 留证需要把 episode 号编进文件名。

**脚本路径仍是硬编码的。**
`w3_gs_service.py` 与 `w3_closed_loop.py` 写死了 `/root/ConvexWarp-MJ/pipeline` 与 `/root/asset_packages`。
作为 `results/*/` 下的证据脚本这与既有惯例一致；若要提升进 `pipeline/experiments/`，`CLAUDE.md` 的 Code style 一节要求改用 `_modpath.setup_remote()` 解析 `$PIPELINE_ROOT`。

## 10. 复现

```bash
ssh lxc 'bash /root/run_w3_both20.sh'                      # 两臂 N=20，各占一张卡
ssh lxc 'bash /root/run_w3_loop.sh gsplat 5 288 gsplat5 1' # 单臂，参数是 臂 episode数 控制步数 标签 GPU序号
ssh lxc 'bash /root/run_w3_baseline.sh'                    # 原生基线
ssh lxc 'bash /root/run_w3_reset.sh explicit procA_gpu0 0 5'   # 初态配对，显式
ssh lxc 'bash /root/run_w3_reset.sh presettle preA_gpu0 0 5'   # 初态配对，settle 之前
```

⚠️ 初态探针要建渲染上下文（约 0.87 GiB/模型），不要与正在跑的评测抢同一张卡。
