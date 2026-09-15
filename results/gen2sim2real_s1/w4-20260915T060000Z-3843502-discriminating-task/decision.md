# W4：给两臂对比找一个有区分度的任务，并在它上面跑满一个初态 bank

日期：2026-09-15。
代码基线：main `3843502`（主线已在 MuJoCo 3.13 / MJWarp 3.13 / Warp 1.17，见 `w7-20260915T040000Z-0c3b985-mj313-switch/decision.md`）。
环境：`openvla-oft-mj313`（策略、LIBERO、MJWarp）与 `appearance`（gsplat），跨进程。
脚本：`screen/w4_screen313.sh`（任务筛选）、`run_w4.sh`（单臂闭环）、`w4_analyze.py`（区间与配对）、`screen/task_p90.py`（每任务合法步数上限）。

## 结论（TL;DR）

**W3 的天花板是任务选错了，不是通路的问题。**
同一 checkpoint 在 `libero_10` 十个任务上的成绩从 0.30 铺到 1.00，W3 用的 t1 恰好是 1.00 的那两个之一。
换成 t7 后成绩 0.70，落在可分辨区间内。

| 臂 | 通道串 | 局数 | cpu 判据 | Wilson 95% | warp 判据 |
|---|---|---|---|---|---|
| native | `warp/native/cpu` | 50 | **44/50 = 0.880** | [0.762, 0.944] | 44/50 |
| gsplat | `warp/gsplat/cpu` | 50 | **42/50 = 0.840** | [0.715, 0.917] | 42/50 |

**差 +0.040，这个样本量分辨不了。**
两比例 z=+0.58、p=0.564，区间大幅重叠；50 局/臂在 ~80% 功效下能分辨的最小差是 **0.182**，实测差只有它的四分之一。
所以 C-A1 在 t7 上的结论是「没有测到退化」，**不是**「两者相等」，也**不是**「差 4 个百分点」。

**t7 是唯一同时满足两个条件的任务。**
条件一是离天花板够远；条件二是**被抓取的目标物体有渲染面**。
后者容易被忽略：t0 成绩 0.60 更居中，但它的操作对象是 alphabet soup 与 tomato sauce，`cream_cheese_1` 只是同场景里的干扰物，换它的渲染面测的是「策略能否容忍干扰物变样」，比换掉真正要抓的物体弱一档。
t7 的任务本身就是「把 alphabet soup 和 cream cheese box 放进篮子」，`cream_cheese_1` 是必须抓起来的两个目标之一，A01 的渲染面正好覆盖它。

## 1. 任务筛选

每个任务 10 局，`eval_warp_warp_cpu.py`，通道 `warp/warp/cpu`，步数取该任务**自己**的专家演示 p90 向上取到 8 步动作块的倍数。
步数逐任务给，不是统一值：`mjwarp_libero_env.py:535` 的硬门禁按每个任务的演示长度分布判定，统一用 288 会让 t8（p90=468）结构性不可能完成。

| 任务 | 步数上限 | p90 | cpu | warp | 目标物体有渲染面？ |
|---|---|---|---|---|---|
| t0 put both the alphabet soup and the tomato sauce in the basket | 352 | 345 | 0.60 | 0.60 | 否（`cream_cheese_1` 仅作干扰物在场） |
| t1 put both the cream cheese box and the butter in the basket | 288 | 288 | 1.00 | 1.00 | 是（A01）—— W3 用的就是它 |
| t2 turn on the stove and put the moka pot on it | 312 | 307 | 0.90 | 0.90 | 否 |
| t3 put the black bowl in the bottom drawer of the cabinet and close it | 288 | 287 | 0.80 | 0.80 | 是（A07） |
| t4 put the white mug on the left plate and ... right plate | 296 | 289 | 0.90 | 0.90 | 否 |
| t5 pick up the book and place it in the back compartment of the caddy | 224 | 223 | 1.00 | 1.00 | 否 |
| t6 put the white mug on the plate and put the chocolate pudding ... | 304 | 301 | 0.80 | 0.80 | 是（A04 `porcelain_mug_1`） |
| **t7 put both the alphabet soup and the cream cheese box in the basket** | **312** | **305** | **0.70** | **0.70** | **是（A01 `cream_cheese_1`，且是抓取目标）** |
| t8 put both moka pots on the stove | 472 | 468 | 0.30 | **0.20** | 否 |
| t9 put the yellow and white mug in the microwave and close it | 376 | 373 | 0.90 | 0.90 | 否 |

t1 的 1.00 与 W3 的 20/20 一致，互为佐证。

⚠️ 每格都是 n=10，Wilson 95% 区间半宽约 0.3，**不能用来给任务排序**。
它只回答一个粗问题：哪些任务明显不在天花板上。
t8 是唯一 cpu 与 warp 不一致的（0.30 vs 0.20，即 10 局里差 1 局），在这个 n 下没有信息量，记录但不引用。

## 2. 为什么不是 t0

t0 的成绩更居中，第一眼像更好的选择。
但 LIVING_ROOM_SCENE2 的布局里一共有 7 个物体（alphabet soup、cream cheese、tomato sauce、ketchup、orange juice、milk、butter）加一个篮子，t0 与 t1 共用这个布局，只是目标谓词不同。
所以 `cream_cheese_1` 在 t0 里在场但不被操作。
把它换成 3DGS 渲染面，测到的是策略对一个它不需要抓的物体的外观有多敏感——这不是 C-A1 想问的。

t7 用的是 LIVING_ROOM_SCENE1 布局（5 个物体），`cream_cheese_1` 是两个目标之一。

## 3. 两臂对比

两臂各 50 局，正好把 50 个初态 bank 条目各跑一次，不重采样。
任务 t7，步数 312，通道只差交给策略的图像。

| | native | gsplat |
|---|---|---|
| cpu 判据 | 44/50 = 0.880 | 42/50 = 0.840 |
| warp 判据 | 44/50 | 42/50 |
| Wilson 95%（cpu） | [0.762, 0.944] | [0.715, 0.917] |
| 墙钟 | 1847.8 s | 2445.0 s |
| `chunk_step` | 1193.6 s | 1857.8 s |
| MJWarp 渲染 | 34.1 s | 32.3 s |
| gsplat 服务往返 | — | 569.9 s |
| 合成 | — | 105.6 s |
| `ONSETS` | 0 | 0 |

成本 +32.3%，高于 W3 在 t1 上测到的 +12.6%：t7 每局步数多（312 vs 288）、局数多（50 vs 20），31300 次 gsplat 渲染合计 548.9 s、线上往返 566.8 s，传输开销约 17.9 s。

**身份贯通。**
15650 次逐帧核验，`distinct_artifact_sha256` 单值 `ba66368dda14…`，`distinct_backends` 只有 `gsplat_cuda`。

**初态配对比 W3 干净两个量级。**
50 个 episode 的最近邻全部落在对角线上，对角线最大 **0.00170** L2、均值 0.00027，非对角最小 0.05022，裕度 **29.6 倍**；两臂各 50/50 个不同的 settled sha。
W3 在老栈上同一比较是 0.053 / 0.070、裕度 1.34 倍，当时还担心「N 再大最近邻就不唯一」——切到 3.13 之后这条不再是约束（W7 归因探针已证明那是老栈的性质）。

**逐 episode 一致 46/50。**
四个不一致的是 ep12（native 失败、gsplat 成功）、ep13、ep19、ep44（均为 native 成功、gsplat 失败）。
⚠️ 这不是配对检验：两臂共享 bank 条目但不共享 settle 之后的状态，逐 episode 的成败只作观察量记录。

## 4. 边界

**一个任务、一件资产、一个 checkpoint。**
被替换的是 `cream_cheese_1`，A01 的渲染面；场景里另一个抓取目标 `alphabet_soup_1` 仍是原生网格。
所以这测的是「把两个目标之一换成渲染面」，不是整场景替换。

**50 局/臂只能排除大于约 18 个百分点的退化。**
按 S4 的样本量表，要分辨 10 个百分点需要每臂约 390 局，1 个百分点需要更多。
本轮不做更大的 N：先确认通路与配对在有区分度的任务上成立，规模留给需要它的主张（C-A2 的后训练对比）。

**筛选的 n=10 与主跑的 n=50 不一致，这是预期内的。**
t7 在筛选里是 0.70，在 50 局里是 0.88；n=10 的 Wilson 区间是 [0.397, 0.892]，两者相容。
筛选只用来分「明显不在天花板上」与「在天花板上」，不用来给任务排序或引用具体数值。

**t8 的 cpu 与 warp 不一致（0.30 vs 0.20）没有跟进。**
n=10 下差一局没有信息量；若要追，应先在 t8 上跑够局数再看两个判据是否系统性分歧。

**并发只在「每进程一份 Warp 缓存」下验证过。**
两臂并行跑通了 50 局，但两个进程共享同一个缓存目录仍未测。

## 5. 复现

```bash
ssh lxc 'bash /root/w4_screen313.sh 0 A 0:352 2:312 3:288 4:296 5:224'   # 筛选，前半
ssh lxc 'bash /root/w4_screen313.sh 1 B 6:304 7:312 8:472 9:376'         # 筛选，后半
ssh lxc 'bash /root/run_w4.sh native 50 312 w4_native_t7 0 7 openvla-oft-mj313'
ssh lxc 'bash /root/run_w4.sh gsplat 50 312 w4_gsplat_t7 1 7 openvla-oft-mj313'
ssh lxc 'conda run -n openvla-oft python /root/w4_analyze.py /root/w4_run/w4_native_t7.json /root/w4_run/w4_gsplat_t7.json'
```

⚠️ 每个进程一份 `WARP_CACHE_PATH`：W7 的 CCD 守卫修的是「本进程现编译」这条路径，两个进程同时写同一个缓存目录是另一回事，没有实验。
